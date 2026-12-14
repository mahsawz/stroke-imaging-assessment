#!/bin/bash
# Task 3: ResNet-18 classifier training needs one GPU. Pass extra arguments through, e.g.
#   sbatch slurm/task3.slurm --multilabel
#SBATCH --job-name=stroke-task3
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
python scripts/task3_classification.py "$@"
