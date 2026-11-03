#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Run inside an existing GPU allocation.
# Usage: ./run_memory_experiments_srun.sh [output-directory] [extra runner flags...]
# Example: ./run_memory_experiments_srun.sh results/manual-8b --variants complete
experiment_output="${1:-results/memory-experiments/manual-8b}"
if (( $# > 0 )); then
  shift
fi

module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"

export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

python run_memory_experiments.py --is-local \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --output-dir "$experiment_output" "$@"
