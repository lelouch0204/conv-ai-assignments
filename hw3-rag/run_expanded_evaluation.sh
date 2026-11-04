#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run on an allocated GPU node with the project environment activated.
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
output="${1:-results/expanded/selected-config.json}"
if (( $# > 0 )); then shift; fi
python eval_expanded.py --is-local --output "$output" "$@"
