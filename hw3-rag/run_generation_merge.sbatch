#!/bin/bash -l
#SBATCH --job-name=hw3-gen-merge
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=results/generation-merge/slurm-%j.out
#SBATCH --error=results/generation-merge/slurm-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"
export PYTHONUNBUFFERED=1
hostname
nvidia-smi
python -c 'import torch, sentence_transformers; x = torch.zeros(1, device="cuda"); print("CUDA preflight passed:", torch.cuda.get_device_name(0), flush=True)'
bash run_generation_merge.sh "${1:-dev}" "results/generation-merge/job-${SLURM_JOB_ID}" "${2:-10}"
