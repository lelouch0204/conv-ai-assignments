# Bounded answer-quality experiments

Run on an allocated GPU node with the project environment active:

```bash
bash run_answer_experiments.sh results/answer-experiments-v1
```

The runner freezes all public dev cases and the first
two cases in each expanded group, in dataset order, before running any variant.
An existing manifest is reused unchanged. Rerunning the shell command skips
complete, error-free variants with matching manifest and configuration, and retries
failed or incomplete variants from their beginning. To deliberately rerun a
completed variant, use the Python command below without `--resume`. Use a new
directory to select a new question manifest.
The manifest contains the exact questions and dataset hash. These are development
questions, not a newly held-out evaluation. The same manifest is used for all runs.

Order: **concise → cap2 → control → 20b**. Each configuration gets a fresh process,
JSON result and per-case `.log`. Group results are saved before proceeding; runtime
errors save diagnostics and stop the sequence. Full answers and memory probes
are executed, unlike the earlier frozen retrieval replay. Use `compare_results.html`
to review these expanded-format outputs. Headline scores do not judge answer quality.

The control uses hybrid retrieval, 3B context selection, 8B generation/extraction,
top-k 10, candidate-k 20, cap 1, baseline answer prompt, 512 answer/extraction
tokens, temperature 0, seed 42, and the existing memory policies.

| Variant | Only deliberate changes from control |
|---|---|
| concise | `answer_style=concise`: direct answer, normally within 150 words; do not repeat the question |
| cap2 | `max_chunks_per_paper=2`, with the same total top-k budget |
| control | None |
| 20b | Main model `openai/gpt-oss-20b`, 4096 answer/extraction tokens, low local reasoning effort; selector remains 3B |

The 20B comparison changes memory extraction as well as answer generation, and
has a different token budget. It is a system comparison, not a pure answer-model
ablation. The concise instruction affects answers only, not extraction or selection.

## Local 20B compatibility

The temporary `is_local` path places the quantized model during loading, applies
its cached chat template, stops at the final-turn terminator, and extracts only
the complete final channel. Missing/truncated final output raises an error rather
than returning analysis. Both the course cache's token spelling and the newer
Harmony spelling are supported. Endpoint inference continues to use the server's
chat-completion content and does not locally parse its output.

The runner checks final-answer generation and valid extraction JSON before 20B
evaluation. An optional dependency file is provided:

```bash
pip install -r requirements-local-gptoss.txt
```

Native MXFP4 loading needs compatible GPU hardware and kernels; the documented
optimized path uses Hopper or newer GPUs. This runner does not silently change
precision, download models, or fall back to CPU. The course cache is offline, so
required kernel dependencies must already be available. See the
[official Transformers guide](https://developers.openai.com/cookbook/articles/gpt-oss/run-transformers).
GPU execution and native-kernel availability must be verified on the allocated node.

The current Transformers environment requires `kernels==0.17.2`; 0.18.1 caused
a BF16 fallback. Kernel files and the `v1` reference have been cached under
`results/kernels-cache`, and the shell runners set `KERNELS_CACHE` accordingly.
If setting up a fresh checkout, download the kernel while online before running
offline (this is a library dependency, not a model change):

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("kernels-community/gpt-oss-triton-kernels", repo_type="kernel", revision="v1", cache_dir="results/kernels-cache")'
```

`sbatch retry_20b.sbatch` runs only the 20B variant in the existing v1 output
directory. Failed final-channel decoding saves prompt, raw output, generated-token
count, token ceiling, and stop-token IDs in `20b-diagnostics/generation-failure.json`.
The result JSON also records which compatibility stage failed. This debugging
artifact is local development output; analysis is never returned as an answer.
The first diagnostic retry isolated a completed 42-token memory response with
`final <|constrain|>JSON<|message|>` metadata. The parser now accepts this valid
header (and its newer Harmony spelling), with regression coverage, while still
rejecting missing or unterminated final answers.

To retry one variant after fixing an environment problem without replacing the
manifest, export the cache variables as in `run_local_baseline.sh`, then run:

```bash
python run_answer_experiments.py --output-dir results/answer-experiments-v1 --variant 20b
```

For the ordinary dev evaluator, use `--answer-style concise` to test brevity.
The default is `default`, preserving existing behavior. `--local-reasoning-effort`
controls local gpt-oss only. All local-only inference code must be removed before
submission as already required by AGENTS.md.

Keep a variant only if several answers improve without material comparison or
memory regressions. Inspect factual support, completion of the requested
explanation, irrelevant material, and multi-paper coverage. Do not combine
settings before their individual effects are established.
