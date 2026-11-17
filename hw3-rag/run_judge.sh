#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run inside an existing GPU allocation with the project conda environment active.
export HF_HOME="${HF_HOME:-/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
python eval_judge.py --is-local "$@"
