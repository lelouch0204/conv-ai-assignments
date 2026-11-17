# Conversational Retrieval Experiments

## Dense, Hybrid, and Minimal Context Resolution

Install the updated requirements (including Sentence Transformers) in the project
environment. On an allocated GPU node, the six-run comparison can be launched with:

```bash
./run_hybrid_experiments.sh results/hybrid-comparison
```

This fixes answer generation and memory extraction at Llama 3.1 8B, rewriting at
Llama 3.2 3B, and embeddings at `sentence-transformers/all-mpnet-base-v2`. It runs
BM25, dense, and hybrid retrieval with current-message queries and with minimal
context resolution. Order: hybrid/rewrite, hybrid/current, dense/rewrite,
dense/current, BM25/rewrite, BM25/current. Each configuration saves and confirms
its result before the next starts. Runtime evaluation errors stop the sequence
after diagnostics are saved; low scores alone do not stop comparisons.
Extra evaluator flags can override settings, for example
`--embedding-device cpu`. Each run gets a separate output file; rerunning replaces
those files. The script expects an existing GPU allocation and activated environment.

For one hybrid run:

```bash
./run_local_baseline.sh results/hybrid-contextual.json \
  --model meta-llama/Llama-3.1-8B-Instruct --memory-mode extracted \
  --retrieval-context rewrite --rewrite-prompt contextual \
  --rewrite-model meta-llama/Llama-3.2-3B-Instruct \
  --retriever hybrid --embedding-model sentence-transformers/all-mpnet-base-v2 \
  --embedding-device cuda --candidate-k 20 --top-k 5 --rrf-constant 60
```

The `contextual` prompt preserves self-contained questions, resolves follow-ups
using relevant recent user/assistant turns, preserves topic switches, and uses
stored user facts only for dependent requests. It requests no answer, expansion,
assumptions, or clarification. This is model behavior to evaluate, not a rule-based
guarantee. The same resolved natural-language question reaches both hybrid branches.

Dense retrieval uses normalized embeddings and NumPy cosine ranking. Hybrid
retrieval retrieves `candidate_k` chunks per branch, fuses by chunk ID with
`sum(1 / (rrf_constant + rank))`, and supplies `top_k` passages. Ties use chunk ID.
It does not add carry-forward's paper-diversity selection. Existing `carry_forward`
can still be combined with any backend, but it is outside this six-run comparison.

Local embeddings are offline-only and enabled only with `is_local`. Other runs
use `/v1/embeddings` on `--embedding-endpoint` or the normal configured endpoint.
Per the instructor's Piazza clarification, the graded server always embeds with
`sentence-transformers/all-mpnet-base-v2` and ignores model selection. Endpoint
requests send `{"model": config["model"], "input": [...]}`; no separate embedding
model configuration is required. `--embedding-model` selects the local encoder
(and can label a cache), not a model on the graded embedding endpoint. Returned
vectors are already pooled: normalize both corpus and query vectors, without
pooling again or assuming dimension. The mock has 128 dimensions; grading has 768.
`--embedding-batch-size`
defaults to 32; local `--embedding-max-length` defaults to 384 tokens. Endpoint
tokenization/truncation is controlled by that server.

Embeddings are cached under `results/embedding-cache` by default, configurable
with `--embedding-cache-dir`. Keys include the model, local snapshot or supplied
`--embedding-revision`, backend/endpoint, text representation, ordered chunk IDs,
and corpus text. Text representation is paper title, lecture tags, and passage.
Cache writes are atomic for parallel runs. For a served model updated under the
same name/URL, change `--embedding-revision` to invalidate old cached embeddings.
Local and endpoint caches are deliberately separate. Query embeddings are never
reused from another model's index. The cache-hit flag describes initial index loading.

Saved retrieval audits include resolver context, BM25/dense candidates, fused
scores and ranks, and selected passages. Existing metrics remain unchanged;
there are no latency measurements. The bundled mock embedding generator was
corrected to map hash integers to finite unit vectors instead of interpreting
arbitrary IEEE floating-point bit patterns.

## Earlier BM25 Context Experiments

Run inside a GPU allocation with the project environment available. The existing
local script sets the offline cache exports. Keep the answer model, memory mode,
seed, history settings, and passage budget identical between runs.

```bash
./run_local_baseline.sh results/retrieval-current.json \
  --model meta-llama/Llama-3.1-8B-Instruct --memory-mode extracted \
  --retrieval-context current

./run_local_baseline.sh results/retrieval-carry.json \
  --model meta-llama/Llama-3.1-8B-Instruct --memory-mode extracted \
  --retrieval-context carry_forward

./run_local_baseline.sh results/retrieval-rewrite-1b.json \
  --model meta-llama/Llama-3.1-8B-Instruct --memory-mode extracted \
  --retrieval-context rewrite --rewrite-model meta-llama/Llama-3.2-1B-Instruct
```

Replace the rewrite model with `meta-llama/Llama-3.2-3B-Instruct` or
`meta-llama/Llama-3.1-8B-Instruct` and use distinct output paths for comparisons.
The answer model also performs memory extraction in every mode.

To compare a prompt explicitly targeting BM25 keyword search, use the same
settings and add `--rewrite-prompt bm25`, with a new output file:

```bash
./run_local_baseline.sh results/rewrite-3b-bm25.json \
  --model meta-llama/Llama-3.1-8B-Instruct --memory-mode extracted \
  --retrieval-context rewrite --rewrite-model meta-llama/Llama-3.2-3B-Instruct \
  --rewrite-prompt bm25
```

The existing prompt remains the default, `--rewrite-prompt standalone`. The
variant and exact rewriting instruction are included in the retrieval audit.

`--rewrite-prompt bm25_conservative` is a separate experiment: preserve a
self-contained message's concepts and scope, use history only to resolve missing
references, and retain relevant named papers/methods. Related-term expansion is
still allowed. Keep other settings fixed and use a separate output path, such as
`results/rewrite-3b-bm25-conservative.json`. Evaluation metrics are unchanged.

## Methods and Controls

- `current` is the default: search only the current message.
- `rewrite` supplies previous user messages and the current message to the
  rewrite model, then searches the returned standalone query. Assistant answers
  are excluded from rewriting. Answer generation still receives the original
  question. Empty or punctuation-only output falls back to the original query;
  generation errors propagate normally.
- `carry_forward` merges current BM25 results with recent raw result lists.
  Reciprocal-rank contributions use `1 / (60 + rank)`, discounted by
  `carry_decay ** age`. Each paper contributes once per list. Select one chunk
  per ranked paper before filling remaining slots with ranked chunks. This
  encourages paper diversity, but can retain irrelevant sources after a topic
  switch; it is not a learned relevance filter.
- `--retrieval-history-limit` defaults to 4 previous user turns/result lists,
  independently of `--history-limit` for answer generation. Both are scoped to
  the user and session. Carry-forward stores raw results, not recursively merged
  results, so older sources expire.
- `--top-k` limits final chunks in every mode. `--carry-decay` defaults to 0.8.
  `--rewrite-max-tokens` defaults to 128.

Local mode loads a second model only when rewriting uses a different model;
identical model IDs reuse the same loaded model. With endpoint inference, the
configured server must serve the rewrite model. `--rewrite-endpoint` can point
to a separate server; otherwise the normal endpoint is used. The course grading
server's support for a second model is not assumed.

Each saved turn includes `retrieval_audit`: the original/search query, raw rewrite,
recent user messages, carried candidates, raw retrieval, and final passages.
Compare retrieval coverage and inspect answer grounding; citations identify the
supplied evidence, not verified source use. Mock rewrites are canned and do not
measure rewriting quality. No latency metrics are collected.

## Focused contextual resolver

On an allocated GPU node with the environment activated, run:

```bash
bash run_contextual_experiments.sh results/contextual-focused
```

Runs `focused-bounded`, `focused-users`, then `original-full`, saving each JSON
before starting the next and stopping on runtime errors. The answer model is
8B, rewriter 3B, and retrieval hybrid. Pass evaluator flags after the output
directory to override settings (for example `--retriever bm25`).

`--rewrite-prompt contextual_focused` puts the current message last in a labeled
input and adds examples for topic switches, references, comparisons, personal
context, and statements. `--rewrite-history bounded` keeps complete prior user
messages and the first/last portions of assistant answers, with a default total
of 600 characters per answer (excluding the omission marker). Adjust with
`--rewrite-assistant-chars`. `users` omits assistant answers; `full` retains them.
These controls affect only rewriting, not answer-generation history or memory.
The original `contextual` prompt still defaults to full history.

Inspect `retrieval_audit.rewrite_input`, `raw_rewrite`, and `search_query` to check
whether current named subjects survive, comparisons retain all referents, and
statements remain statements. Bounded excerpts can omit an antecedent, while
user-only history cannot resolve subjects introduced only by the assistant.
Unit tests cover input construction and isolation; real-model improvement is
unverified until these experiments run. The original comparison versus focused
also changes the prompt, so it does not isolate formatting alone.

## Additive context selection and paper diversity

`--retrieval-context rewrite --rewrite-prompt context_terms` requests a JSON
array of context phrases. Code checks that each phrase appears verbatim in the
supplied history or current user's facts, removes duplicates and phrases already
in the question, and appends the remainder. The original question is never
replaced. Invalid arrays fall back atomically to the original question and record
`context_selection_error`; generation timeouts still propagate. Limits are
configurable with `--context-max-terms` (8) and `--context-max-term-chars` (120).
Copy validation establishes provenance, not relevance: wrong historical topics
can still be selected. Existing rewrite prompts remain available.

`--max-chunks-per-paper 1` applies a strict cap while walking the ranked candidate
list. Zero (default) disables it. Candidate depth is `--candidate-k`; insufficient
distinct papers can produce fewer than top-k chunks. This works with BM25,
dense, and hybrid search. It may trade useful detail for paper coverage.

For a controlled local comparison on an allocated GPU node:

```bash
bash run_context_selection_experiments.sh results/context-selection
```

The default input is `results/contextual-focused/focused-bounded.json`; pass a
different saved contextual evaluation as the second argument. The script copies
it to `frozen-input.json` and tests 3B cap=1, 3B cap=0, 8B cap=1, then 8B cap=0.
Each configuration saves before the next starts; runtime errors stop the script.
Only course-listed Llama models are used, without training or custom checkpoints.

`eval_context_selection.py` replays single/multi-turn resolver inputs through real
model inference and retrieval. It does not generate answers or extract memories;
recorded user facts and conversation are fixed for all runs. Results contain the
source hash, raw selection, accepted terms, fallback reasons, ranked candidates,
and citations. This isolates selection and retrieval rather than measuring full
answer quality or memory probes. It is a development comparison on known cases,
not a held-out generalization evaluation. Endpoint mode is also supported with
`--endpoint URL` instead of `--is-local`.

Console output shows headline single-turn and final-turn multi-turn paper hit
rates using the existing public gold labels, plus validation fallback and runtime
error counts. Per-case inputs, selections, queries, and diagnostics go to a JSONL
`.log` file beside the output JSON (`--log` overrides its path). Phrases already
present in the current question are ignored before checking history provenance.

For a full dev evaluation, pass `--rewrite-prompt context_terms` and
`--max-chunks-per-paper 1` to the usual local/evaluator command alongside
`--retrieval-context rewrite`. Real-model improvements remain to be measured.

## Answer grounding experiment

Add `--answer-prompt grounded` to the end-to-end evaluator command. The default
`baseline` preserves the previous prompt and formatting. The grounded variant
uses a short evidence policy: answer the current message from relevant excerpts,
cite supporting paper IDs beside factual claims, and identify insufficient
evidence. It separates paper excerpts, stored user facts, and the current message
into labeled sections. Every excerpt includes its paper ID and title; embedded
markup is escaped. Conversation history stays in its original chat roles.

Retrieval, memory policy, models, and token budgets are unchanged. Use a new output
path, such as `results/end-to-end-context-3b-cap1-k10-grounded.json`, and keep the
other flags identical for comparison. No task-specific examples or additional
model calls are introduced. Mock checks validate plumbing, not grounding quality.
