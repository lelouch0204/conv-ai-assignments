#!/bin/bash -l
#SBATCH --job-name=hw3-expanded
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=results/expanded/slurm-%j.out
#SBATCH --error=results/expanded/slurm-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"
export PYTHONUNBUFFERED=1

# Cache/offline exports are set by run_expanded_evaluation.sh.
hostname
nvidia-smi
python -c 'import torch, sentence_transformers; x = torch.zeros(1, device="cuda"); print("CUDA preflight passed:", torch.cuda.get_device_name(0), flush=True)'

# Optional evaluator arguments, e.g. --config PATH, are forwarded unchanged.
bash run_expanded_evaluation.sh "results/expanded/job-${SLURM_JOB_ID}/selected-config.json" "$@"
