#!/bin/bash -l
#SBATCH --job-name=hw3-memory
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-2
#SBATCH --output=results/memory-experiments/slurm-%A_%a.out
#SBATCH --error=results/memory-experiments/slurm-%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"

export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

hostname
nvidia-smi
python -c 'import torch; x = torch.zeros(1, device="cuda"); print("CUDA preflight passed:", torch.cuda.get_device_name(0), flush=True)'

models=(
  meta-llama/Llama-3.2-1B-Instruct
  meta-llama/Llama-3.2-3B-Instruct
  meta-llama/Llama-3.1-8B-Instruct
)
model_name="${models[$SLURM_ARRAY_TASK_ID]}"

python run_memory_experiments.py --is-local --model "$model_name" \
  --output-dir "results/memory-experiments/${SLURM_ARRAY_JOB_ID}/${model_name##*/}"
