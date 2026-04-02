#!/usr/bin/env python3
"""Benchmark ViT training and log per-layer/model forward/backward time and memory."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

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
from timm.layers import set_fused_attn
from timm.models import create_model
from timm.optim import create_optimizer_v2


_logger = logging.getLogger('benchmark_vit_layers')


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


def _infer_num_classes(dataset: Dataset) -> int:
    base = dataset.dataset if isinstance(dataset, Subset) else dataset
    if hasattr(base, 'reader') and hasattr(base.reader, 'class_to_idx'):
        return len(base.reader.class_to_idx)
    if hasattr(base, 'classes'):
        return len(base.classes)
    if hasattr(base, 'targets'):
        return int(max(base.targets)) + 1
    return 1000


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


def _named_vit_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    names: List[Tuple[str, nn.Module]] = []
    modules = dict(model.named_modules())

    def add(name: str) -> None:
        module = modules.get(name)
        if module is not None and not isinstance(module, nn.Identity):
            names.append((name, module))

    for name in ('patch_embed', 'pos_drop', 'patch_drop', 'norm_pre', 'norm', 'fc_norm', 'head'):
        add(name)
    blocks = getattr(model, 'blocks', None)
    if blocks is not None:
        for idx, _block in enumerate(blocks):
            prefix = f'blocks.{idx}'
            add(prefix)
            for suffix in ('norm1', 'attn', 'norm2', 'mlp'):
                add(f'{prefix}.{suffix}')
    unique: List[Tuple[str, nn.Module]] = []
    seen = set()
    for name, module in names:
        if name not in seen:
            unique.append((name, module))
            seen.add(name)
    return unique


def _timed_train_step(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    phase_timer: PhaseTimer,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)

    fwd_state = phase_timer.start('forward')
    phase_timer.record_start(fwd_state)
    outputs = model(inputs)
    if isinstance(outputs, (tuple, list)):
        outputs = outputs[0]
    loss = criterion(outputs, targets)
    phase_timer.stop('forward', fwd_state)

    bwd_state = phase_timer.start('backward')
    phase_timer.record_start(bwd_state)
    loss.backward()
    optimizer.step()
    phase_timer.stop('backward', bwd_state)
    return loss.detach()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=str, help='ImageNet-upsampled train root.')
    parser.add_argument('--model', type=str, default='vit_base_patch16_224')
    parser.add_argument('--device', type=str, default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--warmup-steps', type=int, default=5)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--flash', type=str, default='on', choices=('on', 'off'))
    parser.add_argument('--opt', type=str, default='adamw')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sample-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--profile-dir', type=str, default='profiler_vit_layers')
    parser.add_argument('--json-out', type=str, default='')
    parser.add_argument('--table-out', type=str, default='')
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    _configure_torch()
    torch.manual_seed(args.seed)

    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but not available.')
    if args.profile and not hasattr(torch, 'profiler'):
        _logger.warning('torch.profiler is not available; continuing with hook-based timers only.')
        args.profile = False

    device = torch.device(args.device)
    allow_flash = args.flash == 'on'

    set_fused_attn(True)
    model = create_model(args.model, pretrained=False, img_size=args.image_size).to(device=device, dtype=torch.float32)
    model.train()

    loader = _build_sampled_loader(
        data_dir=args.data_dir,
        sample_size=args.sample_size,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=device.type == 'cuda',
    )
    num_classes = _infer_num_classes(loader.dataset)
    batch_source = LoaderBatches(loader, device)

    if getattr(model, 'num_classes', num_classes) != num_classes or getattr(model, 'num_classes', 0) == 0:
        model.reset_classifier(num_classes)
        model = model.to(device=device, dtype=torch.float32)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = create_optimizer_v2(model, opt=args.opt, lr=args.lr)
    tracked_modules = _named_vit_modules(model)
    layer_timer = LayerTimer(use_cuda=device.type == 'cuda', enable_profiler_scopes=args.profile)
    layer_timer.attach(tracked_modules)
    model_phase_timer = PhaseTimer(use_cuda=device.type == 'cuda', name='model')

    for _ in range(args.warmup_steps):
        with sdpa_flash_context(allow_flash):
            inputs, targets = batch_source.next()
            _timed_train_step(model, criterion, optimizer, inputs, targets, model_phase_timer)
        layer_timer.finalize_step()

    if device.type == 'cuda':
        torch.cuda.synchronize()
        maybe_reset_peak_memory(True)

    profile_dir = Path(args.profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    chrome_trace = profile_dir / f'{args.model}_img{args.image_size}_flash{int(allow_flash)}.json'
    profiler_table = profile_dir / f'{args.model}_img{args.image_size}_flash{int(allow_flash)}_ops.txt'
    time_plot = profile_dir / f'{args.model}_img{args.image_size}_flash{int(allow_flash)}_time.png'
    memory_plot = profile_dir / f'{args.model}_img{args.image_size}_flash{int(allow_flash)}_memory.png'

    step_start = time.perf_counter()
    total_loss = 0.0

    with sdpa_flash_context(allow_flash):
        if args.profile:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == 'cuda':
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities,
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            ) as prof:
                for _ in range(args.steps):
                    inputs, targets = batch_source.next()
                    loss = _timed_train_step(model, criterion, optimizer, inputs, targets, model_phase_timer)
                    total_loss += float(loss.item())
                    layer_timer.finalize_step()
                    prof.step()
                maybe_export_chrome_trace(prof, chrome_trace)
                sort_key = 'self_cuda_time_total' if device.type == 'cuda' else 'self_cpu_time_total'
                write_text(profiler_table, prof.key_averages().table(sort_by=sort_key, row_limit=120))
        else:
            for _ in range(args.steps):
                inputs, targets = batch_source.next()
                loss = _timed_train_step(model, criterion, optimizer, inputs, targets, model_phase_timer)
                total_loss += float(loss.item())
                layer_timer.finalize_step()

    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - step_start

    layer_rows = layer_timer.summary_rows()
    model_row = model_phase_timer.summary_row()
    plot_rows = [model_row] + layer_rows
    table_text = format_rows_table(plot_rows)
    print(table_text)

    save_dual_bar_plot(plot_rows, 'forward_avg_ms', 'backward_avg_ms', f'{args.model} forward/backward time', 'Average time (ms)', time_plot)
    save_dual_bar_plot(plot_rows, 'forward_memory_avg_mb', 'backward_memory_avg_mb', f'{args.model} forward/backward memory', 'Average memory delta (MB)', memory_plot)

    payload: Dict = {
        'meta': {
            'model': args.model,
            'device': str(device),
            'dtype': 'float32',
            'batch_size': args.batch_size,
            'image_size': args.image_size,
            'steps': args.steps,
            'warmup_steps': args.warmup_steps,
            'flash_attention': allow_flash,
            'data_dir': os.path.abspath(args.data_dir),
            'pytorch': torch.__version__,
            'cuda_version': getattr(torch.version, 'cuda', None),
            'mean_loss': total_loss / max(args.steps, 1),
            'elapsed_sec': round(elapsed, 6),
            'ms_per_step': round(1000.0 * elapsed / max(args.steps, 1), 6),
            'time_plot': str(time_plot),
            'memory_plot': str(memory_plot),
        },
        'model_summary': model_row,
        'layer_summaries': layer_rows,
    }
    if args.profile:
        payload['meta']['chrome_trace'] = str(chrome_trace)
        payload['meta']['profiler_table'] = str(profiler_table)

    json_out = Path(args.json_out) if args.json_out else profile_dir / f'{args.model}_img{args.image_size}_flash{int(allow_flash)}_summary.json'
    write_json(json_out, payload)
    if args.table_out:
        write_text(Path(args.table_out), table_text)

    layer_timer.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
