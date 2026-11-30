#!/bin/bash
#SBATCH --job-name=down21-masks-generate
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:l40:1
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/down21_segmentation/generate-%A_%a.out
set -euo pipefail
cd /n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps
features=(138 452 527 1759 2527)
feature=${features[SLURM_ARRAY_TASK_ID]}
out="experiments/down21_segmentation/sweeps/feature_$feature"
if [[ -f "$out/settings.json" ]]; then exit 0; fi
el8403/conda-envs/goose/bin/python -u layers/mid0_stability/generate_sweep.py \
  --block unet.down_blocks.2.attentions.1 --checkpoint sae-training/runs/face_sae_020/sae \
  --feature "$feature" --seeds 30 35 39 --alphas -7 0 1 7 --output "$out"
