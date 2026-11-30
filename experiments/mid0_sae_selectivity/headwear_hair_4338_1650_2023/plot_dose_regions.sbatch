#!/bin/bash
#SBATCH --job-name=mid0-dose-plots
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/n/fs/goose/experiments/mid0_sae_selectivity/dose-plots-%j.out
set -euo pipefail
cd /n/fs/goose
export MPLBACKEND=Agg OMP_NUM_THREADS=2
exec /usr/local/anaconda3/2024.02/bin/python -u experiments/mid0_sae_selectivity/headwear_hair_4338_1650_2023/plot_dose_regions.py
