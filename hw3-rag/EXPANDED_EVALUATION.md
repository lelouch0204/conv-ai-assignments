# Separate expanded evaluation

`eval_expanded.py` reads `ta_bot_evaluation_set_expanded.zip` directly. It never
replaces `dev_eval/` or adds cases to the instructor evaluation. Default bot
settings match our selected setup: 8B generation/memory, 3B additive context
selection, hybrid retrieval, and a strict one-chunk-per-paper cap.

On an allocated GPU node, activate the project environment and run:

```bash
bash run_expanded_evaluation.sh results/expanded/selected-config.json
```

For a shorter first run, add `--scope custom` (8 dialogues and 35 questions).
`--scope memory` runs the 30 memory probes; `--scope coverage` runs the broader
templates. `--limit 2` limits each selected group for smoke testing. Full runs
execute custom dialogues, custom single turns, positive memory, negative memory,
coverage dialogues, then coverage single turns.

Configuration can be loaded from a saved result or plain config JSON with
`--config PATH`; `--set 'rewrite_model="meta-llama/Llama-3.1-8B-Instruct"'` overrides
any individual bot setting. Endpoint usage is `python eval_expanded.py --endpoint
URL`; the shell script is specifically for local GPU inference.

The console reports each group's results separately. Full JSON results are
checkpointed after each group and on runtime errors. A sibling `.log` JSONL file
is flushed after every case and includes answers, citations, memory snapshots,
and audits. Runtime errors stop the run after diagnostics are saved. Use distinct
output paths for parallel experiments. No GPU run has been performed by this guide.

## Interpretation

- 35 specific single-turn questions and 8 specific dialogues are reported
  separately from 108 paper-title coverage questions and 35 templated dialogues.
- Retrieval uses the existing fraction-of-gold-papers metric. Dialogue headlines
  score the final turn; full answers and retrieval audits are saved for every turn.
- 15 positive and 15 negative memory probes use the existing literal substring
  checks, reported separately. These are diagnostics, not semantic guarantees.
- The runner generates real answers and performs memory extraction with real
  inference. `--mock` checks wiring only and must not be used to judge quality.
- Answer criteria and source evidence are retained for manual review; neither is
  passed to the bot. Answer correctness is not automatically scored.
- Each independent case starts with empty user memory and conversation state.
  Within a dialogue or a cross-session memory probe, state is preserved normally.

All gold paper IDs were checked against the local corpus. This does not establish
that every answer criterion or gold label is correct. Template questions name
their papers, and some dialogues repeat single-turn scenarios, so this is not
an independent sample and its groups should not be pooled into one headline.

The ZIP's `manual_checks.md` contains additional review scenarios, not executable
tests. Its suggested clarification behavior is not adopted as a new assignment
requirement. Its README recommends swapping dev files; our runner does not use
that procedure.
