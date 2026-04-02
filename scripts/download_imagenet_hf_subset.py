#!/usr/bin/env python3
"""Download an ImageNet subset from Hugging Face and organize it as ImageFolder.

Example:
    python3 scripts/download_imagenet_hf_subset.py \
        --count 1000 \
        --split train \
        --output-dir ./data/imagenet_hf_1k
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


DEFAULT_DATASET_CANDIDATES = (
    "benjamin-paine/imagenet-1k-256x256",
    "evanarlian/imagenet_1k_resized_256",
    "gaohongfa/imagenet-1k-256x256",
)


_logger = logging.getLogger("download_imagenet_hf_subset")


def _sanitize_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "class"


def _iter_candidates(dataset_arg: str) -> Iterable[str]:
    if dataset_arg == "auto":
        return DEFAULT_DATASET_CANDIDATES
    return (dataset_arg,)


def _load_dataset(dataset_name: str, split: str, count: int):
    from datasets import load_dataset

    split_expr = f"{split}[:{count}]" if count > 0 else split
    return load_dataset(dataset_name, split=split_expr)


def _label_names(ds) -> Optional[List[str]]:
    features = getattr(ds, "features", None)
    if not features or "label" not in features:
        return None
    label_feature = features["label"]
    return getattr(label_feature, "names", None)


def _export_dataset(ds, output_dir: Path, split: str, dataset_name: str, count: int, force: bool) -> Path:
    split_dir = output_dir / split
    if split_dir.exists() and force:
        for path in sorted(split_dir.rglob("*"), reverse=True):
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
    split_dir.mkdir(parents=True, exist_ok=True)

    label_names = _label_names(ds)
    written = 0
    class_counts = {}

    for idx, row in enumerate(ds):
        image = row["image"]
        label = int(row["label"])
        class_name = label_names[label] if label_names and label < len(label_names) else f"class_{label:04d}"
        class_name = _sanitize_name(class_name)
        class_dir = split_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        image_path = class_dir / f"{idx:06d}.jpg"
        image.convert("RGB").save(image_path, format="JPEG", quality=95)
        written += 1
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    meta = {
        "dataset_name": dataset_name,
        "split": split,
        "count_requested": count,
        "count_written": written,
        "output_dir": str(output_dir.resolve()),
        "class_count": len(class_counts),
        "classes": class_counts,
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_dir


def download_subset(
    dataset_arg: str,
    split: str,
    count: int,
    output_dir: Path,
    force: bool,
) -> Path:
    errors = []
    for dataset_name in _iter_candidates(dataset_arg):
        try:
            _logger.info("Trying dataset %s (%s[:%d])", dataset_name, split, count)
            ds = _load_dataset(dataset_name, split=split, count=count)
            out = _export_dataset(ds, output_dir=output_dir, split=split, dataset_name=dataset_name, count=count, force=force)
            _logger.info("Wrote ImageFolder dataset to %s", out)
            return out
        except Exception as exc:
            errors.append(f"{dataset_name}: {exc}")
            _logger.warning("Failed dataset %s: %s", dataset_name, exc)
    joined = "; ".join(errors)
    raise RuntimeError(f"Unable to download ImageNet subset from Hugging Face. Tried: {joined}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default="auto", help="HF dataset name, or 'auto' to try known public ImageNet variants.")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--count", type=int, default=1000, help="Number of examples to download.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write ImageFolder data into.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing split contents if present.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        from datasets import load_dataset  # noqa: F401
    except Exception as exc:
        raise SystemExit("This script requires the `datasets` package. Install it in your environment first.") from exc

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    download_subset(
        dataset_arg=args.dataset,
        split=args.split,
        count=args.count,
        output_dir=output_dir,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



