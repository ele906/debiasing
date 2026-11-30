#!/bin/bash
#SBATCH --job-name=mid0-category-masks
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/mid0_sae_selectivity/category-masks-%A_%a.out
set -euo pipefail
cd /n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/n/fs/goose/experiments/mid0_sae_selectivity/deps
exec el8403/conda-envs/goose/bin/python -u experiments/mid0_sae_selectivity/headwear_hair_4338_1650_2023/render_category_seeds.py "$SLURM_ARRAY_TASK_ID"
