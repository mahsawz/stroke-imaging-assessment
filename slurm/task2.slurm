#!/bin/bash
# Task 2: U-Net training needs one GPU. Pass extra arguments through, e.g.
#   sbatch slurm/task2.slurm --quick
#SBATCH --job-name=stroke-task2
#SBATCH --partition=gpu-a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/stroke-ra/venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/task2_segmentation.py "$@"
