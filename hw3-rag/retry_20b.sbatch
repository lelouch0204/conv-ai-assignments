#!/bin/bash -l
#SBATCH --job-name=hw3-20b-retry
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=results/answer-experiments-v1/retry-20b-%j.out
#SBATCH --error=results/answer-experiments-v1/retry-20b-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"
export PYTHONUNBUFFERED=1
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export KERNELS_CACHE="$SLURM_SUBMIT_DIR/results/kernels-cache"
hostname
nvidia-smi
python -c 'import torch, kernels, accelerate; x=torch.zeros(1,device="cuda"); print("CUDA and dependencies passed", flush=True)'
python run_answer_experiments.py --output-dir results/answer-experiments-v1 --variant 20b
