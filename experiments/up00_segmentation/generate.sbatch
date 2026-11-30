#!/bin/bash
#SBATCH --job-name=up000-masks-generate
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40:1
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/up00_segmentation/generate-%j.out
set -euo pipefail
cd /n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps
feature=3743
out="experiments/up00_segmentation/sweeps/feature_$feature"
if [[ -f "$out/settings.json" ]]; then exit 0; fi
el8403/conda-envs/goose/bin/python -u layers/mid0_stability/generate_sweep.py \
  --block unet.up_blocks.0.attentions.0 --checkpoint up000_sae/training/sae \
  --feature "$feature" --seeds 30 35 39 --alphas -7 0 1 7 --output "$out"
