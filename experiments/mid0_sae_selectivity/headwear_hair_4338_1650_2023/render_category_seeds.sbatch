#!/bin/bash
#SBATCH --job-name=mid0-509-categories
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/mid0_sae_selectivity/category-509-%A_%a.out
set -euo pipefail
cd /n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps
run=experiments/mid0_sae_selectivity/headwear_hair_4338_1650_2023
seed=$SLURM_ARRAY_TASK_ID
out="$run/category_source_509_$seed"
if [[ -f "$out/settings.json" ]]; then exit 0; fi
el8403/conda-envs/goose/bin/python -u layers/mid0_stability/generate_sweep.py \
    --feature 509 --seed-start "$seed" --samples-per-group 1 --alphas -7 0 1 7 \
    --checkpoint layers/runs/mid0_sae_face_001/sae --output "$out"
