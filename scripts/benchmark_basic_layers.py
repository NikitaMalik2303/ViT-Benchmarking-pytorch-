#!/usr/bin/env python3
"""Benchmark primitive layers with ImageNet batches, time/memory, and plots."""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from _benchmark_profiler_utils import (
    LayerTimer,
    PhaseTimer,
    format_rows_table,
    maybe_reset_peak_memory,
    maybe_export_chrome_trace,
    save_dual_bar_plot,
    sdpa_flash_context,
    write_json,
    write_text,
)


_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from timm.data import create_dataset
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms_factory import create_transform
from timm.layers import Attention, set_fused_attn
import os

_logger = logging.getLogger('benchmark_basic_layers')


class LossWrapper(nn.Module):
    def __init__(self, layer: nn.Module, objective: Callable[[torch.Tensor], torch.Tensor]):
        super().__init__()
        self.layer = layer
        self.objective = objective

    def forward(self, *args):
        return self.objective(self.layer(*args))


def _configure_torch() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False


def _build_sampled_loader(
    data_dir: str,
    sample_size: Optional[int],
    batch_size: int,
    image_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    base = create_dataset('', root=data_dir, split='train', is_training=True, search_split=True)
    if len(base) == 0:
        raise RuntimeError(f'No samples found under {data_dir!r}.')
    base.transform = create_transform(
        (3, image_size, image_size),
        is_training=True,
        use_prefetcher=False,
        normalize=True,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    )
    if sample_size is not None and sample_size < len(base):
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(base), generator=generator).tolist()[:sample_size]
        dataset: Dataset = Subset(base, indices)
    else:
        dataset = base
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )


class LoaderBatches:
    def __init__(self, loader: DataLoader, device: torch.device):
        self.loader = loader
        self.device = device
        self.iterator: Optional[Iterator] = None

    def next(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.iterator is None:
            self.iterator = iter(self.loader)
        try:
            inputs, targets = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            inputs, targets = next(self.iterator)
        inputs = inputs.to(self.device, non_blocking=self.device.type == 'cuda')
        targets = targets.to(self.device, non_blocking=self.device.type == 'cuda')
        return inputs, targets


def _default_objective(output: torch.Tensor) -> torch.Tensor:
    return output.square().mean()


def _prepare_case_inputs(
    images: torch.Tensor,
    targets: torch.Tensor,
    vocab_size: int,
    patch_size: int,
    embed_dim: int,
    max_seq_len: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pooled = torch.nn.functional.avg_pool2d(images, kernel_size=patch_size, stride=patch_size)
    batch_size, channels, height, width = pooled.shape
    seq_len = height * width
    tokens = pooled.permute(0, 2, 3, 1).reshape(batch_size, seq_len, channels).contiguous()
    if max_seq_len > 0 and tokens.shape[1] > max_seq_len:
        tokens = tokens[:, :max_seq_len, :]
    if channels < embed_dim:
        features = torch.nn.functional.pad(tokens, (0, embed_dim - channels))
    else:
        features = tokens[:, :, :embed_dim]
    ids = ((pooled[:, 0] + 3.0) * 1000.0).long().reshape(batch_size, seq_len).remainder(vocab_size)
    ids = ids[:, :features.shape[1]].contiguous()
    return features.contiguous(), ids, targets


def _make_cases(features: torch.Tensor, ids: torch.Tensor, device: torch.device, dtype: torch.dtype, vocab_size: int) -> List[Tuple[str, nn.Module, Tuple[torch.Tensor, ...]]]:
    set_fused_attn(True)
    embed_dim = features.shape[-1]
    hidden_dim = embed_dim * 4
    num_heads = 8 if embed_dim % 8 == 0 else 4

    linear = nn.Linear(embed_dim, hidden_dim, device=device, dtype=dtype)
    layernorm = nn.LayerNorm(embed_dim, device=device, dtype=dtype)
    dropout = nn.Dropout(p=0.1).to(device)
    embedding = nn.Embedding(vocab_size, embed_dim, device=device, dtype=dtype)
    attention = Attention(
        dim=embed_dim,
        num_heads=num_heads,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        device=device,
        dtype=dtype,
    )

    return [
        ('linear', LossWrapper(linear, _default_objective), (features.clone(),)),
        ('embedding', LossWrapper(embedding, _default_objective), (ids.clone(),)),
        ('layernorm', LossWrapper(layernorm, _default_objective), (features.clone(),)),
        ('dropout', LossWrapper(dropout, _default_objective), (features.clone(),)),
        ('attention', LossWrapper(attention, _default_objective), (features.clone(),)),
    ]


def _run_case(
    name: str,
    wrapped: nn.Module,
    inputs: Tuple[torch.Tensor, ...],
    device: torch.device,
    steps: int,
    warmup_steps: int,
    flash: bool,
    profile: bool,
    profile_dir: Path,
) -> Dict:
    wrapped.train()
    layer_timer = LayerTimer(use_cuda=device.type == 'cuda', enable_profiler_scopes=profile)
    layer_timer.attach([('layer', wrapped.layer)])
    phase_timer = PhaseTimer(use_cuda=device.type == 'cuda', name=name)

    params = [p for p in wrapped.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=1e-3) if params else None
    prepared_inputs = []
    for tensor in inputs:
        if torch.is_tensor(tensor) and tensor.is_floating_point() and optimizer is None:
            prepared_inputs.append(tensor.detach().clone().requires_grad_(True))
        else:
            prepared_inputs.append(tensor)
    prepared_inputs = tuple(prepared_inputs)

    def step() -> float:
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            for tensor in prepared_inputs:
                if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.requires_grad:
                    tensor.grad = None

        fwd_state = phase_timer.start('forward')
        phase_timer.record_start(fwd_state)
        loss = wrapped(*prepared_inputs)
        phase_timer.stop('forward', fwd_state)

        bwd_state = phase_timer.start('backward')
        phase_timer.record_start(bwd_state)
        loss.backward()
        if optimizer is not None:
            optimizer.step()
        phase_timer.stop('backward', bwd_state)

        layer_timer.finalize_step()
        return float(loss.item())

    for _ in range(warmup_steps):
        with sdpa_flash_context(flash):
            step()

    if device.type == 'cuda':
        torch.cuda.synchronize()
        maybe_reset_peak_memory(True)

    total_loss = 0.0
    started = time.perf_counter()
    chrome_trace = profile_dir / f'{name}_flash{int(flash)}.json'
    profiler_table = profile_dir / f'{name}_flash{int(flash)}_ops.txt'

    with sdpa_flash_context(flash):
        if profile:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == 'cuda':
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            ) as prof:
                for _ in range(steps):
                    total_loss += step()
                    prof.step()
                maybe_export_chrome_trace(prof, chrome_trace)
                sort_key = 'self_cuda_time_total' if device.type == 'cuda' else 'self_cpu_time_total'
                write_text(profiler_table, prof.key_averages().table(sort_by=sort_key, row_limit=80))
        else:
            for _ in range(steps):
                total_loss += step()

    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    layer_rows = layer_timer.summary_rows()
    model_row = phase_timer.summary_row()
    layer_timer.close()

    result: Dict = {
        'name': name,
        'mean_loss': total_loss / max(steps, 1),
        'elapsed_sec': round(elapsed, 6),
        'ms_per_step': round(1000.0 * elapsed / max(steps, 1), 6),
        'model_summary': model_row,
        'layer_summaries': layer_rows,
    }
    if profile:
        result['chrome_trace'] = str(chrome_trace)
        result['profiler_table'] = str(profiler_table)
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=str, help='ImageNet-upsampled train root.')
    parser.add_argument('--device', type=str, default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--dtype', type=str, default='float32', choices=('float32',))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--warmup-steps', type=int, default=10)
    parser.add_argument('--flash', type=str, default='on', choices=('on', 'off'))
    parser.add_argument('--sample-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--vocab-size', type=int, default=32768)
    parser.add_argument('--patch-size', type=int, default=16, help='Patch size used to reduce image tokens before primitive layer benchmarks.')
    parser.add_argument('--embed-dim', type=int, default=768, help='Feature width used for primitive layer inputs.')
    parser.add_argument('--max-seq-len', type=int, default=512, help='Maximum token sequence length for primitive layer inputs.')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--profile-dir', type=str, default='profiler_basic_layers')
    parser.add_argument('--json-out', type=str, default='')
    parser.add_argument('--table-out', type=str, default='')
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    _configure_torch()

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but not available.')
    if args.profile and not hasattr(torch, 'profiler'):
        _logger.warning('torch.profiler is not available; continuing with hook-based timers only.')
        args.profile = False

    device = torch.device(args.device)
    dtype = torch.float32
    allow_flash = args.flash == 'on'
    loader = _build_sampled_loader(
        data_dir=args.data_dir,
        sample_size=args.sample_size,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=device.type == 'cuda',
    )
    batch_source = LoaderBatches(loader, device)
    images, targets = batch_source.next()
    features, ids, _targets = _prepare_case_inputs(
        images,
        targets,
        args.vocab_size,
        args.patch_size,
        args.embed_dim,
        args.max_seq_len,
    )
    cases = _make_cases(features, ids, device, dtype, args.vocab_size)

    profile_dir = Path(args.profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)

    all_results: List[Dict] = []
    plot_rows: List[Dict[str, float]] = []
    table_sections: List[str] = []
    for name, wrapped, inputs in cases:
        result = _run_case(
            name=name,
            wrapped=wrapped,
            inputs=inputs,
            device=device,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            flash=allow_flash if name == 'attention' else True,
            profile=args.profile,
            profile_dir=profile_dir,
        )
        all_results.append(result)
        plot_rows.append(result['model_summary'])
        table_sections.append(f'[{name}]')
        table_sections.append(format_rows_table([result['model_summary']] + result['layer_summaries']))
        table_sections.append('')

    time_plot = profile_dir / f'basic_layers_img{args.image_size}_flash{int(allow_flash)}_time.png'
    memory_plot = profile_dir / f'basic_layers_img{args.image_size}_flash{int(allow_flash)}_memory.png'
    save_dual_bar_plot(plot_rows, 'forward_avg_ms', 'backward_avg_ms', 'Basic layer forward/backward time', 'Average time (ms)', time_plot)
    save_dual_bar_plot(plot_rows, 'forward_memory_avg_mb', 'backward_memory_avg_mb', 'Basic layer forward/backward memory', 'Average memory delta (MB)', memory_plot)

    table_text = "\n".join(table_sections).rstrip()
    print(table_text)

    payload = {
        'meta': {
            'device': str(device),
            'dtype': args.dtype,
            'batch_size': args.batch_size,
            'image_size': args.image_size,
            'steps': args.steps,
            'warmup_steps': args.warmup_steps,
            'flash_attention_for_attention_layer': allow_flash,
            'patch_size': args.patch_size,
            'embed_dim': args.embed_dim,
            'max_seq_len': args.max_seq_len,
            'data_dir': os.path.abspath(args.data_dir),
            'pytorch': torch.__version__,
            'cuda_version': getattr(torch.version, 'cuda', None),
            'time_plot': str(time_plot),
            'memory_plot': str(memory_plot),
        },
        'results': all_results,
    }
    json_out = Path(args.json_out) if args.json_out else profile_dir / f'basic_layers_img{args.image_size}_flash{int(allow_flash)}_summary.json'
    write_json(json_out, payload)
    if args.table_out:
        write_text(Path(args.table_out), table_text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
