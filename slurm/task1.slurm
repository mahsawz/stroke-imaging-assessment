#!/bin/bash
# Task 1 runs on CPU only (no training), so it goes to a CPU partition.
#SBATCH --job-name=stroke-task1
#SBATCH --partition=cpu2023
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/stroke-ra/venv/bin/activate
python scripts/task1_explore.py
