#!/bin/bash
#SBATCH --job-name=up00-region-plots
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/n/fs/goose/experiments/up00_segmentation/plots-%j.out
set -euo pipefail
cd /n/fs/goose
export MPLBACKEND=Agg OMP_NUM_THREADS=2
exec /usr/local/anaconda3/2024.02/bin/python -u experiments/up00_segmentation/plot.py
