# Experiment Notes

## Memory retention: deferred findings

Reviewed `results/memory-cases-8b-few-shot.json` using Llama 3.1 8B,
few-shot extraction, temperature 0, and seed 42. All 34 responses were
structurally valid. Manual semantic review found 29/34 correct final memory
states, accepting faithful paraphrases and an unchanged redundant update.

Five cases need later attention:

| Case | Failure |
| --- | --- |
| memory-011 | Stored a thesis topic despite an explicit request not to remember it. |
| memory-012 | Stored a capstone topic despite “keep this out of memory.” |
| memory-015 | Deleted both facts for an ambiguous “forget that.” |
| memory-023 | Stored a fictional profile's name and preference as user facts. |
| memory-027 | Stored a temporary response instruction alongside an eligible name. |

These are policy-compliance failures, not JSON parsing failures. Passing the
positive public probes does not establish that negative probes will pass.
The original test file's semantic metrics remain null; 29/34 is manual review,
not an automatically calculated score. If these cases guide prompt revisions,
treat them as development cases and use fresh cases for held-out evaluation.

Deletion from session history remains intentionally deferred. Current deletion
affects only the fact store. The selected recall instruction is `complete`;
its clean 2/2 public-probe run is saved in
`results/memory-experiments/manual-8b/complete.json`.

## Conversational retrieval experiments

The public alignment-comparison dialogue (`dev-mt-02`) ends with a reference to
“all three alignment strategies,” following discussion of InstructGPT/RLHF,
Constitutional AI, and LIMA. Its last turn expects all three papers.
The current-message baseline searches only the current message; history reaches
answer generation but not retrieval. Two configurable alternatives are now
implemented: LLM query rewriting and carrying forward recent retrieved sources.

The strongest tested configuration uses Llama 3.1 8B for answers and memory,
Llama 3.2 3B for rewriting, the `bm25` rewrite prompt, `few_shot` extraction,
and the `complete` recall instruction. With temperature 0, seed 42 and five
retrieved chunks, the recorded public dev results were:

| Rewrite configuration | Single-turn retrieval | Multi-turn retrieval | Memory probes |
| --- | --- | --- | --- |
| 1B, standalone prompt | 100% | 88.9% | 2/2 |
| 3B, standalone prompt | 100% | 88.9% | 2/2 |
| 3B, BM25 prompt | 100% | 100% | 2/2 |

These results came from `results/rewrite-1b.json`, `results/rewrite-3b.json`,
and `results/rewrite-3b-bm25.json`. Generated outputs are excluded from Git;
see `RETRIEVAL_EXPERIMENTS.md` for commands to reproduce the configurations.
The two model sizes are not controlled for model version: 8B uses Llama 3.1,
while 1B and 3B use Llama 3.2.

Multi-turn scores cover only each dialogue's final turn. Even the strongest
run missed the original RAG paper earlier in a dialogue. Its rewrites sometimes
add generic terms or retain previous topics. Retrieval coverage does not
establish answer accuracy or grounding; no answer-quality judge has been run.

Defaults intentionally preserve the original baseline: `memory_mode=none`,
`retrieval_context=current`, and `rewrite_prompt=standalone`. Select the tested
configuration explicitly using flags. Local Transformers inference remains
temporary development code to remove before submission. The grading endpoint
is not assumed to serve a separate rewrite model.
