#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Run on an allocated GPU node in the project environment. No allocation commands.
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export KERNELS_CACHE="$PWD/results/kernels-cache"
output_dir="${1:-results/answer-experiments}"
python run_answer_experiments.py --output-dir "$output_dir" --prepare
# New behavior first, larger model last. Each process saves before continuing.
for variant in concise cap2 control 20b; do
  python run_answer_experiments.py --output-dir "$output_dir" --variant "$variant" --resume
done
