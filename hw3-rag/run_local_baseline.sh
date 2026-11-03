#!/usr/bin/env bash
set -euo pipefail

# Run from a GPU allocation with the project dependencies installed.
cd "$(dirname "$0")"

export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Pass a different output path as the first argument for each run.
output_path="${1:-results/local-baseline-with-answers.json}"
if (( $# > 0 )); then
  shift
fi

python eval_dev.py --baseline --is-local \
  --model meta-llama/Llama-3.2-1B-Instruct \
  --output "$output_path" "$@"
