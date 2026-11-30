#!/bin/bash
#SBATCH --job-name=mid0-peak-masks
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l40:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/mid0_sae_selectivity/peak-gallery-%j.out
set -euo pipefail
cd /n/fs/goose
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=el8403/conda-envs/goose/bin/python
run=experiments/mid0_sae_selectivity/headwear_hair_4338_1650_2023
if [[ ! -f "$run/peak_source_509/settings.json" ]]; then
    PYTHONPATH=/n/fs/goose/layers/mid0_stability/generation_deps "$py" -u layers/mid0_stability/generate_sweep.py \
        --feature 509 --groups white_man --seed-start 30 --samples-per-group 10 \
        --alphas -7 0 1 7 --checkpoint layers/runs/mid0_sae_face_001/sae --output "$run/peak_source_509"
fi
PYTHONPATH=/n/fs/goose/experiments/mid0_sae_selectivity/deps "$py" -u "$run/render_peak_categories.py"
