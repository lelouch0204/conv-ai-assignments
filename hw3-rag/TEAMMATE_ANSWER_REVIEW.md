# Teammate end-to-end answer review

Run: `results/teammate-history-8b.json`. Compared with the previously reviewed
`results/rewrite-3b-bm25.json` from the original checkout. All 26 responses were
read. Assessments are qualitative, not automated judge scores.

Both use Llama-3.1-8B-Instruct for answers, temperature 0, a 512-token generation
budget, and five retrieved chunks. The systems differ in retrieval, rewriting,
memory handling, prompt layout, and citation reporting. This is a comparison of
complete systems, not a causal test of one component.

## Results and interpretation

- No recorded runtime errors; structural preflight passed.
- Reported single-turn citation hit-rate: 100%.
- Reported final-turn multi-turn citation hit-rate: 66.7%.
- Selected-paper coverage on final dialogue turns: 100%, 66.7%, 100%, averaging
  88.9%. The alignment summary misses LIMA in its retrieved evidence.
- Memory probes: 2/2; both recall replies are deterministic memory rendering,
  not model-generated recall.

Our older BM25 run reported 100%/100%/2 of 2, but returned every retrieved paper
as a citation. The teammate reports only accepted model citations, so the
headline retrieval/citation metrics are not directly comparable.

## Single-turn answers

| Question | Compared with our earlier BM25 run | Findings |
|---|---|---|
| LaMDA | Better | Concise discriminator/filtering explanation. Does not import another model's safety evaluation. |
| DPR | Similar, less detailed | Correct training overview; the older answer explains lexical-versus-semantic matching better. Output leaks `answer:`/`citations:` because it is not valid JSON. |
| Transformer | Worse factual detail | Calls the attention scaling factor learnable. Original scaled dot-product attention uses the fixed square root of key dimension. Broad parallel-attention explanation is useful. |
| BERT | Correct but thinner | Names MLM/NSP and bidirectional context, but barely explains either training objective. The older answer is more complete. |
| DPO | Correct but thinner | Captures the reward-policy reparameterization and closed-form relationship. The older answer gives a clearer preference-loss explanation. |
| LoRA | Worse | Calls X the original weight matrix in Y = XW + sXL1L2; the supplied QLoRA passage defines X as the input matrix. Cites only LoRA while borrowing QLoRA's exposition. The older answer correctly explains frozen W0 and trainable A/B. |
| RAG | Better focused | Gives the requested retrieval/generation outline and original-paper factuality numbers without a long Self-RAG detour. |
| MemGPT | Correct but incomplete | Explains the two memory tiers but omits the function-call/paging mechanism needed to explain how the hierarchy supports long conversations. |
| Chain-of-thought | Correct but thinner | Identifies intermediate steps and few-shot exemplars. Less explanatory than the older answer; largely restates the benefit. |
| ReAct | Good and concise | Covers plans, exceptions, external sources, and reasoning/action interaction. The older answer provides more task detail, but both are useful. |

## Dialogue answers

| Dialogue / turn | Compared with our earlier BM25 run | Findings |
|---|---|---|
| RAG / 1 | Substantially better | Answers RAG rather than discussing unrelated ColBERT material. Citation list is emptied by parser mismatch: model returns `["[L13-01]", "[L13-01]"]`, whereas the validator expects bare IDs. |
| RAG / 2 | Still incorrect | Attempts the comparison but frames ColBERT as ranking versus RAG as retrieval. Omits MaxSim versus single-vector scoring and incorrectly suggests cosine similarity for original RAG's retriever. No accepted citations. |
| RAG / 3 | Mixed | Correctly focuses on BEIR and its diversity; avoids the older NFCorpus news-domain error. Falsely attributes use of BEIR to the original ColBERT paper. Duplicates a summary and citation footer. |
| Alignment / 1 | Useful | Explicitly mentions preference rankings, reward-model fitting, and RL. Less explicit about the initial supervised stage than the older answer. Model returns numeric citation `[3]`, which is rejected. |
| Alignment / 2 | Partial | Explains critique/revision but omits the AI-preference/RL stage. Adds speculative superiority over RLHF. Avoids the older claim that RLHF is a single-stage process. |
| Alignment / 3 | Still materially wrong | Claims Constitutional AI and RLHF both require large amounts of human feedback. Avoids the older misattributed 52,000-example number, but mischaracterizes the comparison. |
| Alignment / 4 | Still weak | Says Constitutional AI aligns to its own internal standards and values rather than the supplied constitution. LIMA is vaguely described, not clearly identified as supervised tuning without RL/preference modeling. LIMA is absent from current retrieved evidence, and no citations are returned. |
| Inference / 1 | Better concise answer | Correctly explains subword training directly from raw sentences. Avoids reducing SentencePiece exclusively to BPE, though it does not name supported algorithms. |
| Inference / 2 | Worse | Describes selecting promising next-token options instead of draft-sequence verification/acceptance. Frames accuracy as a tradeoff without explaining the exact method's output-distribution preservation. The older answer at least identifies target verification and preservation. |
| Inference / 3 | Worse | Generic paging explanation instead of clear logical/physical block mapping. Claims the cache manager sends instructions to the centralized scheduler, reversing the control relationship described in the system. Eviction analogy substitutes for the key memory-allocation mechanism. |

## Memory-probe responses

| Probe / turn | Compared with our earlier BM25 run | Findings |
|---|---|---|
| Project / statement | Much better | Relevant project suggestions; no Bronze Age diversion. The selected passages differ, so this does not isolate a prompt improvement. |
| Project / rewriting approaches | Mixed | Relevant and concise, but presents rules/self-supervised query simplification primarily as rewriting approaches without clearly explaining that they generate weak supervision for training the rewriter. Raw `answer:`/`citations:` formatting leaks. |
| Project / recall | Better | Correct deterministic recall, no invented expansion of RAG. |
| Jordan / statement | Better | Brief, appropriate acknowledgment; no impersonation or unsolicited essay. |
| Jordan / metrics | Still weak | Lists representations, skip-thought vectors, and model categories as metrics rather than providing a clear metric inventory. Avoids the older error calling BM25 a metric, but has the same category-confusion problem. |
| Jordan / recall | Good in both | Correct deterministic rendering of name and interests. |

## Internals relevant to quality

The answer generator was invoked for 24 of the 26 turns; the two explicit recall
turns bypassed it. Nine of those 24 answer responses were not valid JSON objects
with a string answer. The plain-text fallback preserves usability, but leaves
visible format fragments and sometimes empty citations. Even valid JSON can have
invalid citations, as the RAG and RLHF examples demonstrate.

The teammate's much shorter answers often improve relevance, but sometimes omit
the mechanism the question asks for. Brevity is not itself grounding. Technical
confusions remain even where the correct paper was retrieved and cited.

Its final alignment retrieval uses the current question plus only the two most
recent user questions. The initial InstructGPT question falls outside that
window. Selected papers include InstructGPT and Constitutional AI, but not LIMA.
Earlier answers still supply contextual mentions, so the generator can discuss
LIMA without current supporting evidence.

## Conclusion

The teammate system is noticeably better at concise conversational responses and
the initial RAG question in this run. Our older BM25 system is stronger on several
technical explanations. Neither is an across-the-board answer-quality winner.
The results do not justify interpreting the lower citation score as uniformly
worse prose, or the shorter answers as universally better grounding.

The most concrete implementation issue exposed by this run is citation format
handling, separately from semantic grounding. Normalizing bracket-wrapped paper
IDs can fix one observed reporting failure; it will not correct unsupported
claims. No implementation changes were made during this review.
