#!/bin/bash
#SBATCH -N 1
#SBATCH -A cis260028p
#SBATCH -p GPU-shared
#SBATCH -t 24:00:00
#SBATCH --gpus=v100-32:1
#SBATCH -J vit_bench
#SBATCH -o o_vit_bench_flash0%j.log
#SBATCH -e e_vit_bench_flash0%j.log

module load anaconda3/2024.10-1

# Activate environment
conda activate /ocean/projects/cis260028p/nmalik1/env/llm_sys
module load cuda/12.6.1

nvidia-smi
cd /ocean/projects/cis260009p/nmalik1/llmsys_project/pytorch-image-models

python3 scripts/benchmark_vit_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 1024 \
  --batch-size 2 \
  --flash off \
  --profile

python3 scripts/benchmark_basic_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 1024 \
  --batch-size 2 \
  --flash off \
  --profile


python3 scripts/benchmark_vit_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 2048 \
  --batch-size 2 \
  --flash off \
  --profile

#  not running
python3 scripts/benchmark_basic_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 2048 \
  --batch-size 2 \
  --flash off \
  --profile

python3 scripts/benchmark_vit_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 512 \
  --batch-size 2 \
  --flash off \
  --profile

python3 scripts/benchmark_basic_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 512 \
  --batch-size 2 \
  --flash off \
  --profile


python3 scripts/benchmark_vit_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 256 \
  --batch-size 2 \
  --flash off \
  --profile

python3 scripts/benchmark_basic_layers.py \
  data \
  --model vit_small_patch16_224 \
  --image-size 256 \
  --batch-size 2 \
  --flash off \
  --profile