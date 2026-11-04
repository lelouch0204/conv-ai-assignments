#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Run inside an existing GPU allocation with the project environment activated.
# Usage: ./run_hybrid_experiments.sh [output-directory] [extra evaluator flags...]
experiment_dir="${1:-results/hybrid-experiments}"
if (( $# > 0 )); then
  shift
fi

# Newest behavior first; each completed run must save results before continuing.
for variant in hybrid-rewrite hybrid-current dense-rewrite dense-current bm25-rewrite bm25-current; do
    retrieval_backend="${variant%-*}"
    context_mode="${variant##*-}"
    printf '\nStarting %s\n' "$variant"
    ./run_local_baseline.sh "${experiment_dir}/${retrieval_backend}-${context_mode}.json" \
      --model meta-llama/Llama-3.1-8B-Instruct \
      --memory-mode extracted --memory-prompt few_shot --memory-answer-prompt complete \
      --retriever "$retrieval_backend" --retrieval-context "$context_mode" \
      --rewrite-prompt contextual --rewrite-model meta-llama/Llama-3.2-3B-Instruct \
      --embedding-model sentence-transformers/all-mpnet-base-v2 --embedding-device cuda \
      --candidate-k 20 --top-k 5 --rrf-constant 60 \
      --max-new-tokens 512 --seed 42 --temperature 0 "$@" --fail-on-errors
    # Parse the just-written file before starting another configuration.
    python - "${experiment_dir}/${variant}.json" <<'CHECK_RESULT'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
result = json.loads(path.read_text())
print(f"Completed and saved {path}: {result['metrics']}", flush=True)
CHECK_RESULT
done
