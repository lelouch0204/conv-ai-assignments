#!/bin/bash -l
#SBATCH --job-name=hw3-topmp-all
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=results/expanded/slurm-%j.out
#SBATCH --error=results/expanded/slurm-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda3
conda activate "$HOME/scratch/conda/envs/hw3-rag"
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

outdir="results/expanded/job-${SLURM_JOB_ID}"
mkdir -p "$outdir"

echo "=== 1. Running Dev Set evaluation (Solution 1: Pre-RRF Top-m-P) ==="
python eval_dev.py --is-local --baseline \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --rewrite-model meta-llama/Llama-3.1-8B-Instruct \
  --retrieval-context rewrite --rewrite-prompt context_terms --rewrite-history bounded \
  --retriever hybrid --top-k 8 --candidate-k 20 --rrf-constant 60 \
  --max-chunks-per-paper 2 --min-cosine-score 0.38 --min-bm25-score 8.5 \
  --embedding-model sentence-transformers/all-mpnet-base-v2 --embedding-device cuda \
  --memory-mode extracted --memory-prompt few_shot --memory-answer-prompt complete \
  --answer-prompt grounded --max-new-tokens 512 --temperature 0 --seed 42 \
  --fail-on-errors --output "$outdir/dev-eval.json"

echo "=== 2. Judging Dev Set ==="
python eval_judge.py --is-local \
  --input "$outdir/dev-eval.json" \
  --output "$outdir/dev-judgments.json" \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --max-new-tokens 1536 \
  --continue-on-error

echo "=== 3. Running Expanded Set evaluation (custom + memory + coverage) ==="
python eval_expanded.py --is-local --scope all \
  --output "$outdir/selected-config.json" \
  --set 'model="meta-llama/Llama-3.1-8B-Instruct"' \
  --set 'rewrite_model="meta-llama/Llama-3.1-8B-Instruct"' \
  --set 'answer_prompt="grounded"' \
  --set 'top_k=8' \
  --set 'max_chunks_per_paper=2' \
  --set 'min_cosine_score=0.38' \
  --set 'min_bm25_score=8.5'

echo "=== 4. Judging Expanded Set ==="
python eval_judge.py --is-local \
  --input "$outdir/selected-config.json" \
  --output "$outdir/selected-config-judgments.json" \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --max-new-tokens 1536 \
  --continue-on-error
