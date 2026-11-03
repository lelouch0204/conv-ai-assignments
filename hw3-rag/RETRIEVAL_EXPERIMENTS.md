# Conversational Retrieval Experiments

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
