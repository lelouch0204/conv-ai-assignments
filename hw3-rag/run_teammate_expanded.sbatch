#!/bin/bash -l
#SBATCH --job-name=hw3-team-updated
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=results/teammate-expanded/slurm-%j.out
#SBATCH --error=results/teammate-expanded/slurm-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"
export PYTHONUNBUFFERED=1
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

hostname
nvidia-smi
python -c 'import torch; x = torch.zeros(1, device="cuda"); print("CUDA preflight passed:", torch.cuda.get_device_name(0), flush=True)'

python eval_teammate.py \
  --archive results/teammate-expanded/A3_update-submitted.zip \
  --expanded-dataset ta_bot_evaluation_set_expanded.zip \
  --is-local --model meta-llama/Llama-3.1-8B-Instruct \
  --retrieval-context history --memory-mode hybrid --top-k 5 \
  --max-new-tokens 512 --temperature 0 --seed 42 \
  --output "results/teammate-expanded/job-${SLURM_JOB_ID}/updated-history-8b.json"
