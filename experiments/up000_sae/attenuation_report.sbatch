#!/bin/bash
#SBATCH --job-name=up000-ten-seed-report
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/n/fs/goose/experiments/up000_sae/attenuation-report-%j.out
set -euo pipefail
cd /n/fs/goose
export MPLBACKEND=Agg OMP_NUM_THREADS=2
exec /usr/local/anaconda3/2024.02/bin/python -u experiments/up000_sae/attenuation_report.py
