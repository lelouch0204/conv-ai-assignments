#!/bin/bash -l
#SBATCH --job-name=hw3-retrieval
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --array=0-4%2
#SBATCH --output=results/retrieval-experiments/slurm-%A_%a.out
#SBATCH --error=results/retrieval-experiments/slurm-%A_%a.err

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

answer_model=meta-llama/Llama-3.1-8B-Instruct
rewrite_model="$answer_model"
case "$SLURM_ARRAY_TASK_ID" in
  0) variant=current; retrieval_context=current ;;
  1) variant=carry_forward; retrieval_context=carry_forward ;;
  2) variant=rewrite_1b; retrieval_context=rewrite; rewrite_model=meta-llama/Llama-3.2-1B-Instruct ;;
  3) variant=rewrite_3b; retrieval_context=rewrite; rewrite_model=meta-llama/Llama-3.2-3B-Instruct ;;
  4) variant=rewrite_8b; retrieval_context=rewrite ;;
  *) printf 'Unknown array task: %s\n' "$SLURM_ARRAY_TASK_ID" >&2; exit 1 ;;
esac

python eval_dev.py --is-local --baseline --model "$answer_model" \
  --memory-mode extracted --memory-prompt few_shot --memory-answer-prompt complete \
  --retrieval-context "$retrieval_context" --rewrite-model "$rewrite_model" \
  --top-k 5 --history-limit 4 --retrieval-history-limit 4 \
  --rewrite-max-tokens 128 --max-new-tokens 512 --extraction-max-tokens 512 \
  --temperature 0 --seed 42 \
  --output "results/retrieval-experiments/${SLURM_ARRAY_JOB_ID}/${variant}.json"
