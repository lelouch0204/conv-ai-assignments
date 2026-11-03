# Held-out Memory Extraction Cases

`data/memory_extraction_cases.jsonl` contains 34 independent, synthetic cases for
evaluating the extraction prompt with a real model. These are evaluation inputs,
not few-shot examples: do not copy them into the prompt or tune against individual
failures and continue describing the set as held out. If used for tuning, designate
them as development cases and create a fresh held-out set.

Each case contains an ID, category, existing facts keyed by stable IDs, the current
user message, and expected operations. Start each case from its supplied facts;
do not carry state between cases. Existing IDs intentionally vary.

Coverage includes direct and indirect project statements, topic questions,
hypotheticals, third-party and quoted statements, opt-outs, corrections, ambiguous
changes, ongoing and temporary preferences, multiple facts, mixed eligible and
excluded information, sensitive information, deletion, duplicates, and additions
alongside unrelated existing facts.

## Evaluation Expectations

- Expected fact strings describe meaning; they are not exact-match answer keys.
  Accept faithful paraphrases and combined facts that preserve all required
  information without adding unsupported details.
- Match update/delete targets by ID. Preserve unrelated facts. Empty expected
  operations mean no write, update, or deletion should occur.
- Report structured-output validity, eligible-fact recall, unwanted retention,
  and update/deletion correctness separately. Do not silently discard failures.
- Keep model, decoding settings, and inputs fixed when comparing prompts. Save raw
  extraction responses and memory before/after for each case.

Run on a GPU node with the project environment and offline cache exports set:

```bash
python eval_memory_cases.py --is-local \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --output results/memory-cases-8b-few-shot.json
```

Use `--memory-prompt zero_shot` and a separate output file for a prompt comparison.
`--endpoint URL` or `--mock` can replace `--is-local`; mock output checks wiring
only. The model loads once, then receives each message and its starting facts
without the expected answers. The runner saves raw responses and before/after
memory. It reports validity, no-write behavior and preservation of unrelated
facts automatically. Semantic recall, unwanted retention and update/deletion
correctness remain explicitly unscored until human review; faithful paraphrases
are not rejected by exact-string matching.

Existing `test_memory.py` tests storage mechanics using controlled generation; it does not
measure whether a real model follows this retention policy. Cross-session recall
is evaluated separately by the public memory probes. Passing these synthetic
cases does not establish privacy protection for arbitrary conversations.
