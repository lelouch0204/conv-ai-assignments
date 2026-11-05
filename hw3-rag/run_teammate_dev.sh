#!/usr/bin/env bash
set -euo pipefail

# Run on an allocated GPU node with the project environment activated.
# Usage: bash run_teammate_dev.sh [output.json] [archive.zip] [extra evaluator flags...]
cd "$(dirname "$0")"

export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

output_path="${1:-results/teammate-history-8b.json}"
if (( $# > 0 )); then
  shift
fi
archive_path="${1:-/storage/ice1/4/5/nparikh44/conv-ai-assignments/hw3-rag/gwang-implementation/A3_update.zip}"
if (( $# > 0 )); then
  shift
fi

if [[ ! -f "$archive_path" ]]; then
  printf 'Archive not found: %s\nPass its path as the second argument.\n' "$archive_path" >&2
  exit 1
fi

python eval_teammate.py \
  --archive "$archive_path" \
  --is-local \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --retrieval-context history \
  --memory-mode hybrid \
  --top-k 5 \
  --max-new-tokens 512 \
  --temperature 0 \
  --seed 42 \
  --output "$output_path" "$@"
