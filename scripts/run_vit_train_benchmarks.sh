#!/usr/bin/env bash
# Run ViT training benchmarks: default timm ViTs × flash on/off, fp32, single process.
#
# Usage:
#   export IMAGENET_TRAIN=/path/to/imagenet/train   # class folders
#   ./scripts/run_vit_train_benchmarks.sh
#
# Optional env:
#   SAMPLE_SIZE=8192 STEPS=60 RESULTS_JSON=./vit_bench.json

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${IMAGENET_TRAIN:?Set IMAGENET_TRAIN to your ImageNet train directory}"

SAMPLE_SIZE="${SAMPLE_SIZE:-8192}"
BATCH="${BATCH:-32}"
WARMUP="${WARMUP:-10}"
STEPS="${STEPS:-50}"
WORKERS="${WORKERS:-4}"
RESULTS_JSON="${RESULTS_JSON:-$ROOT/results/vit_train_benchmark.json}"
PROFILE_DIR="${PROFILE_DIR:-$ROOT/results/profiler_vit}"

# No AMP / no DDP: enforced by benchmark_vit_training.py (fp32 only).
python scripts/benchmark_vit_training.py "$IMAGENET_TRAIN" \
  --sample-size "$SAMPLE_SIZE" \
  --batch-size "$BATCH" \
  --warmup-steps "$WARMUP" \
  --bench-steps "$STEPS" \
  --num-workers "$WORKERS" \
  --flash both \
  --results-json "$RESULTS_JSON"

echo "Wrote $RESULTS_JSON"

# Uncomment to capture a short profiler trace (adds time; inspect chrome_trace_*.json in chrome://tracing)
# python scripts/benchmark_vit_training.py "$IMAGENET_TRAIN" \
#   --models vit_base_patch16_224 \
#   --sample-size 2048 --batch-size 16 --flash off \
#   --profile --profile-dir "$PROFILE_DIR" --profile-wait 1 --profile-warmup 1 --profile-active 3


python3 scripts/benchmark_vit_layers.py \
  data \
  --model vit_base_patch16_224 \
  --image-size 1024 \
  --batch-size 32 \
  --flash off \
  --profile

python3 scripts/benchmark_basic_layers.py \
  data \
  --image-size 1024 \
  --batch-size 32 \
  --flash off \
  --profile


# 1024, 2048, 512, 256