#!/usr/bin/env python3
"""Benchmark ViT training on a (sampled) ImageNet-style folder dataset in fp32, single device.

- Uses timm ViT variants, real dataloader + cross-entropy + optimizer step (no AMP, no DDP).
- Compares attention backends: SDPA with Flash allowed vs Flash disabled (math-only SDPA when off).
- Optional PyTorch profiler (Chrome trace + summary table).

Example::

    python scripts/benchmark_vit_training.py /path/to/imagenet/train \\
        --sample-size 4096 --models vit_small_patch16_224 vit_base_patch16_224 \\
        --batch-size 32 --bench-steps 50 --warmup-steps 10 \\
        --flash both --results-json vit_bench.json

    python scripts/benchmark_vit_training.py /path/to/imagenet/train \\
        --flash off --profile --profile-dir ./profiler_out --profile-wait 1 --profile-warmup 1 --profile-active 3
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

# Repo root on path for `timm` imports when run as scripts/benchmark_vit_training.py
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from timm.data import create_dataset, resolve_data_config
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms_factory import create_transform
from timm.layers import set_fused_attn
from timm.models import create_model
from timm.optim import create_optimizer_v2

_logger = logging.getLogger("vit_bench")


DEFAULT_VIT_MODELS = (
    "vit_tiny_patch16_224",
    "vit_small_patch16_224",
    "vit_base_patch16_224",
    "vit_large_patch16_224",
)


def _configure_conservative_torch():
    """Disable common throughput shortcuts (no AMP/DDP requested; keep fp32 honest)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@contextmanager
def sdpa_flash_context(allow_flash: bool) -> Iterator[None]:
    """Restrict SDPA backends so Flash is allowed or not (CUDA only)."""
    if not torch.cuda.is_available():
        yield
        return

    if allow_flash:
        with nullcontext():
            yield
        return

    # Prefer torch.nn.attention (PyTorch 2.4+)
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # Math-only avoids FlashAttention; works across versions that expose SDPBackend.MATH
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            yield
        return
    except Exception:
        pass

    # Older: torch.backends.cuda.sdp_kernel (deprecated in newer PyTorch but still present)
    if hasattr(torch.backends.cuda, "sdp_kernel"):
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_mem_efficient=False,
            enable_math=True,
        ):
            yield
        return

    _logger.warning("Could not disable Flash SDPA via API; results may still use Flash kernels.")
    yield


def _parse_models_arg(s: str) -> Tuple[str, ...]:
    parts = [p.strip() for p in s.replace(",", " ").split() if p.strip()]
    return tuple(parts)


def _build_sampled_loader(
    data_dir: str,
    sample_size: Optional[int],
    batch_size: int,
    input_size: Tuple[int, int, int],
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    """Build a DataLoader on a (possibly subset) ImageDataset.

    We set transforms on the *base* ImageDataset, then optionally wrap with ``Subset``,
    because ``timm``'s ``create_loader`` assigns ``dataset.transform`` on the outer
    object, which does not work with ``Subset``.
    """
    base = create_dataset(
        "",
        "hfds/imagenet-1k",
        split="train",
        is_training=True,
        search_split=True,
    )
    n = len(base)
    if n == 0:
        raise RuntimeError(f"No samples found under {data_dir!r} (expected ImageFolder-style train split).")

    base.transform = create_transform(
        input_size,
        is_training=True,
        use_prefetcher=False,
        normalize=True,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    )

    if sample_size is not None and sample_size < n:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g).tolist()
        indices = perm[:sample_size]
        dataset: Dataset = Subset(base, indices)
        _logger.info("Using random subset: %d / %d samples (seed=%d).", sample_size, n, seed)
    else:
        dataset = base
        _logger.info("Using full dataset: %d samples.", n)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    return loader


def _infer_num_classes(loader: DataLoader) -> int:
    ds = loader.dataset
    base = ds.dataset if isinstance(ds, Subset) else ds
    if hasattr(base, "reader") and hasattr(base.reader, "class_to_idx"):
        return len(base.reader.class_to_idx)
    # ImageFolder / fallback
    if hasattr(base, "classes"):
        return len(base.classes)
    if hasattr(base, "targets"):
        return int(max(base.targets)) + 1
    return 1000


def _train_step(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    outputs = model(inputs)
    if isinstance(outputs, (tuple, list)):
        outputs = outputs[0]
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()


def run_benchmark(
    *,
    data_dir: str,
    model_name: str,
    batch_size: int,
    sample_size: Optional[int],
    warmup_steps: int,
    bench_steps: int,
    num_workers: int,
    seed: int,
    allow_flash: bool,
    device: torch.device,
    opt: str,
    lr: float,
    profile: bool,
    profile_dir: Optional[Path],
    profile_wait: int,
    profile_warmup: int,
    profile_active: int,
) -> Dict:
    # set_fused_attn(True)
    model = create_model(model_name, pretrained=False)
    data_config = resolve_data_config(model=model, verbose=False)
    img_size = int(data_config["input_size"][-1])
    input_size = (3, img_size, img_size)

    loader = _build_sampled_loader(
        data_dir=data_dir,
        sample_size=sample_size,
        batch_size=batch_size,
        input_size=input_size,
        num_workers=num_workers,
        seed=seed,
        pin_memory=device.type == "cuda",
    )
    num_classes = _infer_num_classes(loader)
    m_nc = getattr(model, "num_classes", num_classes)
    if m_nc != num_classes or m_nc == 0:
        model.reset_classifier(num_classes)
    model = model.to(device=device, dtype=torch.float32)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = create_optimizer_v2(model, opt=opt, lr=lr)

    it = iter(loader)

    def _next_batch():
        nonlocal it
        try:
            inp, target = next(it)
        except StopIteration:
            it = iter(loader)
            inp, target = next(it)
        inp = inp.to(device, non_blocking=device.type == "cuda")
        target = target.to(device, non_blocking=device.type == "cuda")
        return inp, target

    # Warmup (untimed)
    with sdpa_flash_context(allow_flash):
        for _ in range(warmup_steps):
            inp, target = _next_batch()
            _train_step(model, criterion, optimizer, inp, target)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed benchmark
    with sdpa_flash_context(allow_flash):
        t0 = time.perf_counter()
        total_samples = 0
        for _ in range(bench_steps):
            inp, target = _next_batch()
            _train_step(model, criterion, optimizer, inp, target)
            total_samples += inp.shape[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    results = {
        "model": model_name,
        "flash_attention_allowed": allow_flash,
        "batch_size": batch_size,
        "img_size": img_size,
        "warmup_steps": warmup_steps,
        "bench_steps": bench_steps,
        "total_samples": total_samples,
        "elapsed_sec": round(elapsed, 6),
        "samples_per_sec": round(total_samples / elapsed, 3) if elapsed > 0 else 0.0,
        "ms_per_step": round(1000.0 * elapsed / bench_steps, 4) if bench_steps else 0.0,
        "device": str(device),
        "dtype": "float32",
    }

    if profile and device.type == "cuda" and profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
        it = iter(loader)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        schedule = torch.profiler.schedule(wait=profile_wait, warmup=profile_warmup, active=profile_active, repeat=1)

        def on_trace_ready(p):
            trace_path = profile_dir / f"chrome_trace_{model_name}_flash{int(allow_flash)}.json"
            p.export_chrome_trace(str(trace_path))
            _logger.info("Wrote Chrome trace to %s", trace_path)

        with sdpa_flash_context(allow_flash):
            with torch.profiler.profile(
                activities=activities,
                schedule=schedule,
                on_trace_ready=on_trace_ready,
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            ) as prof:
                for _ in range(profile_wait + profile_warmup + profile_active):
                    inp, target = _next_batch()
                    with torch.autograd.profiler.record_function("train_step"):
                        _train_step(model, criterion, optimizer, inp, target)
                    prof.step()
            key_averages = prof.key_averages().table(sort_by="cuda_time_total", row_limit=30)
            table_path = profile_dir / f"profiler_table_{model_name}_flash{int(allow_flash)}.txt"
            table_path.write_text(key_averages, encoding="utf-8")
            _logger.info("Wrote profiler table to %s", table_path)

    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=str, help="ImageNet-style train root (folder of class folders).")
    p.add_argument("--models", type=str, default=" ".join(DEFAULT_VIT_MODELS), help="Space-separated timm model names.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--sample-size", type=int, default=None, help="Random subset size; default = use all samples.")
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--bench-steps", type=int, default=40)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--opt", type=str, default="sgd")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--flash",
        type=str,
        default="both",
        choices=("on", "off", "both"),
        help="on = allow Flash SDPA; off = math SDPA only; both = run both and report.",
    )
    p.add_argument("--results-json", type=str, default="", help="Write all results as JSON to this path.")
    p.add_argument("--profile", action="store_true", help="Run PyTorch profiler after the timed benchmark.")
    p.add_argument("--profile-dir", type=str, default="profiler_vit")
    p.add_argument("--profile-wait", type=int, default=1)
    p.add_argument("--profile-warmup", type=int, default=1)
    p.add_argument("--profile-active", type=int, default=3)

    args = p.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    _configure_conservative_torch()

    if args.device == "cuda" and not torch.cuda.is_available():
        _logger.error("CUDA requested but not available.")
        return 1

    device = torch.device(args.device)
    models = _parse_models_arg(args.models)
    flash_modes: List[bool]
    if args.flash == "on":
        flash_modes = [True]
    elif args.flash == "off":
        flash_modes = [False]
    else:
        flash_modes = [True, False]

    all_results: List[Dict] = []
    profile_dir = Path(args.profile_dir) if args.profile else None

    for mname in models:
        for allow_flash in flash_modes:
            _logger.info(
                "=== %s | flash=%s ===",
                mname,
                "on" if allow_flash else "off",
            )
            row = run_benchmark(
                data_dir=args.data_dir,
                model_name=mname,
                batch_size=args.batch_size,
                sample_size=args.sample_size,
                warmup_steps=args.warmup_steps,
                bench_steps=args.bench_steps,
                num_workers=args.num_workers,
                seed=args.seed,
                allow_flash=allow_flash,
                device=device,
                opt=args.opt,
                lr=args.lr,
                profile=args.profile,
                profile_dir=profile_dir,
                profile_wait=args.profile_wait,
                profile_warmup=args.profile_warmup,
                profile_active=args.profile_active,
            )
            all_results.append(row)
            _logger.info(
                "samples/s=%.2f  ms/step=%.3f  (%.1f samples in %.3fs)",
                row["samples_per_sec"],
                row["ms_per_step"],
                row["total_samples"],
                row["elapsed_sec"],
            )

    if args.results_json:
        out = Path(args.results_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "pytorch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": getattr(torch.version, "cuda", None),
            "data_dir": os.path.abspath(args.data_dir),
            "flash_mode_arg": args.flash,
        }
        out.write_text(json.dumps({"meta": meta, "runs": all_results}, indent=2), encoding="utf-8")
        _logger.info("Wrote %s", out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
