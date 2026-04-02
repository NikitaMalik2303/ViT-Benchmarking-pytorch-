from __future__ import annotations

import json
import logging
import math
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


_logger = logging.getLogger("benchmark_utils")


@contextmanager
def sdpa_flash_context(allow_flash: bool) -> Iterator[None]:
    if not torch.cuda.is_available():
        yield
        return

    if allow_flash:
        with nullcontext():
            yield
        return

    sdpa_kernel = None
    SDPBackend = None
    try:
        from torch.nn.attention import SDPBackend as _SDPBackend, sdpa_kernel as _sdpa_kernel
        SDPBackend = _SDPBackend
        sdpa_kernel = _sdpa_kernel
    except Exception:
        sdpa_kernel = None

    if sdpa_kernel is not None and SDPBackend is not None:
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            yield
        return

    if hasattr(torch.backends.cuda, "sdp_kernel"):
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True,
        ):
            yield
        return

    _logger.warning("Could not force Flash SDPA off; results may still use fused kernels.")
    yield


def ensure_out_parent(path: Optional[Path]) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)


def round6(value: float) -> float:
    return round(float(value), 6)


def bytes_to_mb(value: float) -> float:
    return round6(float(value) / (1024.0 * 1024.0))


def current_memory_bytes(use_cuda: bool) -> int:
    if use_cuda:
        return int(torch.cuda.memory_allocated())
    return 0


def maybe_reset_peak_memory(use_cuda: bool) -> None:
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()


def maybe_export_chrome_trace(prof, out_path: Path) -> bool:
    try:
        kineto_results = getattr(getattr(prof, "profiler", None), "kineto_results", None)
        if kineto_results is None:
            _logger.warning("Profiler did not produce Kineto results; skipping chrome trace export to %s", out_path)
            return False
        ensure_out_parent(out_path)
        prof.export_chrome_trace(str(out_path))
        return True
    except Exception as exc:
        _logger.warning("Failed to export chrome trace to %s: %s", out_path, exc)
        return False


def save_dual_bar_plot(rows: Sequence[Dict[str, float]], forward_key: str, backward_key: str, title: str, ylabel: str, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        _logger.warning('Could not import matplotlib; skipping plot %s (%s).', out_path, exc)
        return

    ensure_out_parent(out_path)
    labels = [row['name'] for row in rows]
    if not labels:
        labels = ['none']
        rows = [{'name': 'none', forward_key: 0.0, backward_key: 0.0}]
    x = list(range(len(labels)))
    width = 0.4
    fig_width = max(10.0, min(0.45 * len(labels) + 4.0, 30.0))
    fig_height = 6.0 + max(0.0, min(len(labels) * 0.03, 4.0))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.bar([i - width / 2 for i in x], [row.get(forward_key, 0.0) for row in rows], width=width, label='forward')
    ax.bar([i + width / 2 for i in x], [row.get(backward_key, 0.0) for row in rows], width=width, label='backward')
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


@dataclass
class _PhaseState:
    start_time: Optional[float] = None
    start_event: Optional[torch.cuda.Event] = None
    start_memory: int = 0
    scope: Optional[object] = None


class LayerTimer:
    def __init__(self, use_cuda: bool, enable_profiler_scopes: bool = False):
        self.use_cuda = use_cuda
        self.enable_profiler_scopes = enable_profiler_scopes
        self._stats: Dict[str, Dict[str, float]] = {}
        self._pending: List[Tuple[str, str, torch.cuda.Event, torch.cuda.Event, int, int]] = []
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._fw_state: Dict[str, List[_PhaseState]] = {}
        self._bw_state: Dict[str, List[_PhaseState]] = {}

    def _entry(self, name: str) -> Dict[str, float]:
        return self._stats.setdefault(
            name,
            {
                'forward_total_ms': 0.0,
                'backward_total_ms': 0.0,
                'forward_calls': 0.0,
                'backward_calls': 0.0,
                'forward_memory_total_mb': 0.0,
                'backward_memory_total_mb': 0.0,
                'forward_memory_peak_mb': 0.0,
                'backward_memory_peak_mb': 0.0,
            },
        )

    def _make_state(self, phase: str, name: str) -> _PhaseState:
        state = _PhaseState()
        if self.enable_profiler_scopes:
            scope = torch.autograd.profiler.record_function(f'{phase}:{name}')
            scope.__enter__()
            state.scope = scope
        state.start_memory = current_memory_bytes(self.use_cuda)
        if self.use_cuda:
            state.start_event = torch.cuda.Event(enable_timing=True)
            state.start_event.record()
        else:
            state.start_time = time.perf_counter()
        return state

    def _close_state(self, phase: str, name: str, state: _PhaseState) -> None:
        end_memory = current_memory_bytes(self.use_cuda)
        delta_mb = bytes_to_mb(max(0, end_memory - state.start_memory))
        peak_mb = delta_mb
        if self.use_cuda:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            self._pending.append((name, phase, state.start_event, end_event, state.start_memory, end_memory))
        else:
            elapsed_ms = (time.perf_counter() - state.start_time) * 1000.0
            entry = self._entry(name)
            key_total = 'forward_total_ms' if phase == 'forward' else 'backward_total_ms'
            key_calls = 'forward_calls' if phase == 'forward' else 'backward_calls'
            mem_total = 'forward_memory_total_mb' if phase == 'forward' else 'backward_memory_total_mb'
            mem_peak = 'forward_memory_peak_mb' if phase == 'forward' else 'backward_memory_peak_mb'
            entry[key_total] += elapsed_ms
            entry[key_calls] += 1
            entry[mem_total] += delta_mb
            entry[mem_peak] = max(entry[mem_peak], peak_mb)
        if state.scope is not None:
            state.scope.__exit__(None, None, None)

    def _forward_pre_hook(self, name: str):
        def hook(_module: nn.Module, _args):
            self._fw_state.setdefault(name, []).append(self._make_state('forward', name))
        return hook

    def _forward_hook(self, name: str):
        def hook(_module: nn.Module, _args, _output):
            state = self._fw_state[name].pop()
            self._close_state('forward', name, state)
        return hook

    def _backward_pre_hook(self, name: str):
        def hook(_module: nn.Module, _grad_output):
            self._bw_state.setdefault(name, []).append(self._make_state('backward', name))
        return hook

    def _backward_hook(self, name: str):
        def hook(_module: nn.Module, _grad_input, _grad_output):
            state = self._bw_state[name].pop()
            self._close_state('backward', name, state)
        return hook

    def attach(self, named_modules: Sequence[Tuple[str, nn.Module]]) -> None:
        for name, module in named_modules:
            self._handles.append(module.register_forward_pre_hook(self._forward_pre_hook(name)))
            self._handles.append(module.register_forward_hook(self._forward_hook(name)))
            if hasattr(module, 'register_full_backward_pre_hook'):
                self._handles.append(module.register_full_backward_pre_hook(self._backward_pre_hook(name)))
                self._handles.append(module.register_full_backward_hook(self._backward_hook(name)))

    def finalize_step(self) -> None:
        if not self.use_cuda or not self._pending:
            return
        torch.cuda.synchronize()
        for name, phase, start_event, end_event, start_memory, end_memory in self._pending:
            elapsed_ms = start_event.elapsed_time(end_event)
            delta_mb = bytes_to_mb(max(0, end_memory - start_memory))
            entry = self._entry(name)
            key_total = 'forward_total_ms' if phase == 'forward' else 'backward_total_ms'
            key_calls = 'forward_calls' if phase == 'forward' else 'backward_calls'
            mem_total = 'forward_memory_total_mb' if phase == 'forward' else 'backward_memory_total_mb'
            mem_peak = 'forward_memory_peak_mb' if phase == 'forward' else 'backward_memory_peak_mb'
            entry[key_total] += elapsed_ms
            entry[key_calls] += 1
            entry[mem_total] += delta_mb
            entry[mem_peak] = max(entry[mem_peak], delta_mb)
        self._pending.clear()

    def summary_rows(self) -> List[Dict[str, float]]:
        rows: List[Dict[str, float]] = []
        for name, values in self._stats.items():
            fw_calls = int(values['forward_calls'])
            bw_calls = int(values['backward_calls'])
            fw_total = values['forward_total_ms']
            bw_total = values['backward_total_ms']
            fw_mem_total = values['forward_memory_total_mb']
            bw_mem_total = values['backward_memory_total_mb']
            rows.append(
                {
                    'name': name,
                    'forward_total_ms': round6(fw_total),
                    'forward_avg_ms': round6(fw_total / fw_calls) if fw_calls else 0.0,
                    'forward_calls': fw_calls,
                    'backward_total_ms': round6(bw_total),
                    'backward_avg_ms': round6(bw_total / bw_calls) if bw_calls else 0.0,
                    'backward_calls': bw_calls,
                    'forward_memory_total_mb': round6(fw_mem_total),
                    'forward_memory_avg_mb': round6(fw_mem_total / fw_calls) if fw_calls else 0.0,
                    'forward_memory_peak_mb': round6(values['forward_memory_peak_mb']),
                    'backward_memory_total_mb': round6(bw_mem_total),
                    'backward_memory_avg_mb': round6(bw_mem_total / bw_calls) if bw_calls else 0.0,
                    'backward_memory_peak_mb': round6(values['backward_memory_peak_mb']),
                    'total_ms': round6(fw_total + bw_total),
                }
            )
        rows.sort(key=lambda row: row['total_ms'], reverse=True)
        return rows

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class PhaseTimer:
    def __init__(self, use_cuda: bool, name: str):
        self.use_cuda = use_cuda
        self.name = name
        self.forward_total_ms = 0.0
        self.backward_total_ms = 0.0
        self.forward_calls = 0
        self.backward_calls = 0
        self.forward_memory_total_mb = 0.0
        self.backward_memory_total_mb = 0.0
        self.forward_memory_peak_mb = 0.0
        self.backward_memory_peak_mb = 0.0

    def start(self, phase: str):
        return _PhaseState(
            start_time=None if self.use_cuda else time.perf_counter(),
            start_event=torch.cuda.Event(enable_timing=True) if self.use_cuda else None,
            start_memory=current_memory_bytes(self.use_cuda),
        )

    def record_start(self, state: _PhaseState) -> None:
        if self.use_cuda:
            state.start_event.record()

    def stop(self, phase: str, state: _PhaseState) -> None:
        end_memory = current_memory_bytes(self.use_cuda)
        delta_mb = bytes_to_mb(max(0, end_memory - state.start_memory))
        if self.use_cuda:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            torch.cuda.synchronize()
            elapsed_ms = state.start_event.elapsed_time(end_event)
        else:
            elapsed_ms = (time.perf_counter() - state.start_time) * 1000.0
        if phase == 'forward':
            self.forward_total_ms += elapsed_ms
            self.forward_calls += 1
            self.forward_memory_total_mb += delta_mb
            self.forward_memory_peak_mb = max(self.forward_memory_peak_mb, delta_mb)
        else:
            self.backward_total_ms += elapsed_ms
            self.backward_calls += 1
            self.backward_memory_total_mb += delta_mb
            self.backward_memory_peak_mb = max(self.backward_memory_peak_mb, delta_mb)

    def summary_row(self) -> Dict[str, float]:
        return {
            'name': self.name,
            'forward_total_ms': round6(self.forward_total_ms),
            'forward_avg_ms': round6(self.forward_total_ms / self.forward_calls) if self.forward_calls else 0.0,
            'forward_calls': self.forward_calls,
            'backward_total_ms': round6(self.backward_total_ms),
            'backward_avg_ms': round6(self.backward_total_ms / self.backward_calls) if self.backward_calls else 0.0,
            'backward_calls': self.backward_calls,
            'forward_memory_total_mb': round6(self.forward_memory_total_mb),
            'forward_memory_avg_mb': round6(self.forward_memory_total_mb / self.forward_calls) if self.forward_calls else 0.0,
            'forward_memory_peak_mb': round6(self.forward_memory_peak_mb),
            'backward_memory_total_mb': round6(self.backward_memory_total_mb),
            'backward_memory_avg_mb': round6(self.backward_memory_total_mb / self.backward_calls) if self.backward_calls else 0.0,
            'backward_memory_peak_mb': round6(self.backward_memory_peak_mb),
            'total_ms': round6(self.forward_total_ms + self.backward_total_ms),
        }


def format_rows_table(rows: Sequence[Dict[str, float]], limit: Optional[int] = None) -> str:
    header = (
        f"{'module':36s} {'fw_ms':>10s} {'bw_ms':>10s} {'fw_mem_mb':>11s} {'bw_mem_mb':>11s} {'calls':>9s}"
    )
    lines = [header, '-' * len(header)]
    shown = rows if limit is None else rows[:limit]
    for row in shown:
        calls = f"{row['forward_calls']}/{row['backward_calls']}"
        lines.append(
            f"{row['name'][:36]:36s} "
            f"{row['forward_avg_ms']:10.4f} "
            f"{row['backward_avg_ms']:10.4f} "
            f"{row['forward_memory_avg_mb']:11.4f} "
            f"{row['backward_memory_avg_mb']:11.4f} "
            f"{calls:>9s}"
        )
    return "\n".join(lines)


def write_json(path: Path, payload: Dict) -> None:
    ensure_out_parent(path)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def write_text(path: Path, text: str) -> None:
    ensure_out_parent(path)
    path.write_text(text, encoding='utf-8')
