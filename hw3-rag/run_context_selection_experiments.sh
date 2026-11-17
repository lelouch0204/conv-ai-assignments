#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run on an allocated GPU node with the project environment active.
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
experiment_dir="${1:-results/context-selection}"
source_run="${2:-results/contextual-focused/focused-bounded.json}"
mkdir -p "$experiment_dir"
# Freeze once so a concurrently overwritten source cannot change model inputs.
cp "$source_run" "$experiment_dir/frozen-input.json"
for size in 3b 8b; do
  if [[ "$size" == 3b ]]; then
    model=meta-llama/Llama-3.2-3B-Instruct
  else
    model=meta-llama/Llama-3.1-8B-Instruct
  fi
  for cap in 1 0; do
    python eval_context_selection.py --is-local --model "$model" \
      --source "$experiment_dir/frozen-input.json" \
      --max-chunks-per-paper "$cap" --output "$experiment_dir/$size-cap$cap.json"
  done
done
