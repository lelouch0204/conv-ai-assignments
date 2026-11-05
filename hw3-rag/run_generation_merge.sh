#!/usr/bin/env bash
# Run inside an allocated GPU node with the project environment activated.
set -euo pipefail
cd "$(dirname "$0")"
dataset="${1:-dev}"
top_k="${3:-10}"
output_dir="${2:-results/generation-merge/manual-k${top_k}-${dataset}}"
if [[ ! "$top_k" =~ ^[0-9]+$ ]] || (( top_k < 1 || top_k > 20 )); then
    echo "top_k must be between 1 and 20" >&2; exit 2
fi
case "$dataset" in dev|expanded) ;; *) echo 'Dataset must be dev or expanded' >&2; exit 2;; esac
mkdir -p "$output_dir"
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
model="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
rewrite_model="${REWRITE_MODEL:-meta-llama/Llama-3.2-3B-Instruct}"
for variant in teammate baseline; do
    output="$output_dir/${dataset}-${variant}.json"
    log="$output_dir/${dataset}-${variant}.console.log"
    echo "Starting $dataset / $variant / k=$top_k. Detailed log: $log"
    if [[ "$dataset" == dev ]]; then
        command=(python eval_dev.py --is-local --baseline --model "$model"
            --rewrite-model "$rewrite_model" --retrieval-context rewrite
            --rewrite-prompt context_terms --rewrite-history bounded
            --retriever hybrid --top-k "$top_k" --candidate-k 20 --rrf-constant 60
            --max-chunks-per-paper 1 --embedding-model sentence-transformers/all-mpnet-base-v2
            --embedding-device cuda --memory-mode extracted --memory-prompt few_shot
            --memory-answer-prompt complete --max-new-tokens 512 --temperature 0 --seed 42
            --answer-prompt "$variant" --fail-on-errors --output "$output")
    else
        command=(python eval_expanded.py --is-local --scope all --output "$output"
            --set "answer_prompt=\"$variant\"" --set "model=\"$model\""
            --set "rewrite_model=\"$rewrite_model\"" --set "top_k=$top_k")
    fi
    if "${command[@]}" >"$log" 2>&1; then
        python - "$output" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(path.read_text())
if data.get('error'):
    raise SystemExit(data['error'])
print('Saved and verified:', path, flush=True)
if 'metrics' in data:
    print(json.dumps(data['metrics'], indent=2), flush=True)
else:
    for name, group in data['groups'].items():
        print(name + ': ' + json.dumps(group['summary']), flush=True)
print('Paper hit rates reflect different citation policies; review answers and selected evidence.', flush=True)
PY
    else
        echo "FAILED: $dataset / $variant; stopping. Diagnostics: $log" >&2
        tail -n 30 "$log" >&2
        exit 1
    fi
done
