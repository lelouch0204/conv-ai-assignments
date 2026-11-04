#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Run on an allocated GPU node with the hw3-rag environment activated.
# Extra evaluator flags can override models, retrieval backend, or history limits.
experiment_dir="${1:-results/contextual-focused}"
if (( $# > 0 )); then
  shift
fi

# Save each completed run before starting the next. New behavior first.
for variant in focused-bounded focused-users original-full; do
  case "$variant" in
    focused-bounded) prompt=contextual_focused; history=bounded ;;
    focused-users) prompt=contextual_focused; history=users ;;
    original-full) prompt=contextual; history=full ;;
  esac
  printf '\nStarting %s\n' "$variant"
  ./run_local_baseline.sh "$experiment_dir/$variant.json" \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --memory-mode extracted --memory-prompt few_shot --memory-answer-prompt complete \
    --retriever hybrid --retrieval-context rewrite \
    --rewrite-model meta-llama/Llama-3.2-3B-Instruct \
    --rewrite-prompt "$prompt" --rewrite-history "$history" \
    --embedding-model sentence-transformers/all-mpnet-base-v2 --embedding-device cuda \
    --candidate-k 20 --top-k 5 --rrf-constant 60 \
    --max-new-tokens 512 --seed 42 --temperature 0 "$@" --fail-on-errors
  python - "$experiment_dir/$variant.json" <<'CHECK_RESULT'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
result = json.loads(path.read_text())
print(f"Completed and saved {path}: {result['metrics']}", flush=True)
CHECK_RESULT
done
