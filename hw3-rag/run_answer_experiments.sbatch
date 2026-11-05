#!/bin/bash -l
#SBATCH --job-name=hw3-answer-quality
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/answer-experiments-v1/slurm-%j.out
#SBATCH --error=results/answer-experiments-v1/slurm-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"
export PYTHONUNBUFFERED=1
hostname
nvidia-smi
python -c 'import torch; x = torch.zeros(1, device="cuda"); print("CUDA preflight passed:", torch.cuda.get_device_name(0), flush=True)'
bash run_answer_experiments.sh "${1:-results/answer-experiments-v1}"
