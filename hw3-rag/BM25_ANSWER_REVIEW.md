# Answer quality review: earlier BM25 experiment

Reviewed: `results/rewrite-3b-bm25.json`, all 26 generated responses (10
single-turn, 10 dialogue turns, and 6 memory-probe turns). This is a manual
qualitative review, not an automated judge score or a hidden-set evaluation.

Configuration: BM25, top-k 5, Llama-3.2-3B-Instruct keyword rewriting,
Llama-3.1-8B-Instruct generation, few-shot memory extraction, complete recall.
Reported scores: single-turn 100%, final-turn multi-turn 100%, memory 2/2.
The final-turn citation metric does not assess intermediate answers, factual
correctness, or whether the retrieved passages support the response.

## Overall finding

This simpler system produces several substantively better explanations than the
later hybrid k=10 runs, particularly DPR, DPO, LoRA, chain-of-thought, and ReAct.
It is a useful control and should not be discarded based on architectural
complexity. However, its full dev score does not establish good end-to-end quality:
the first RAG answer fails, the alignment comparison confuses experimental facts
across papers, and document-example contamination is already present.

These are comparisons between complete configurations, not an isolated test of
BM25 versus dense retrieval: rewriting, candidate selection, paper diversity,
and top-k also differ. The evidence supports retaining this baseline, not a
general claim that BM25 is superior.

## Single-turn answers

| ID / topic | Assessment | Findings |
|---|---|---|
| st-01 LaMDA | Mixed | Substantial, useful explanation of safety objectives, discriminator training, filtering, and crowdworker labels. Adds LLM-as-judge safety evaluation from L16-05 (DeepSeek-R1), which is not evidence for LaMDA's own procedure. Its wording is partly hypothetical, but it still distracts from the requested mechanism. |
| st-02 DPR | Good core answer | Explains bi-encoder training and semantic matching versus BM25's lexical matching. More responsive than later runs. Hardware-dependent throughput numbers are unnecessary and should not be read as a universal speed comparison. |
| st-03 Transformer | Mostly useful | Explains Q/K/V, multiple heads, and shorter paths between distant positions. Omits a clear scaled-dot-product/softmax explanation and the output projection. No later-run false cubic recurrence claim. |
| st-04 BERT | Good | Correct MLM/NSP distinction, positive/random NSP sampling, and bidirectional versus left-only context. Clear and relevant. |
| st-05 DPO | Good | Describes the change of variables, direct preference loss, implicit reward, and removal of explicit reward-model/RL training. Much better than copying garbled equations in later runs. |
| st-06 LoRA | Good core answer | States frozen W0, trainable A/B, dimensions and low rank. The parameter formula assumes a particular matrix shape; the general count is r(d+k), rather than always 2dr. |
| st-07 RAG | Mostly useful | Gives original-paper factuality evidence, but mixes fact-verification, generation, and Self-RAG findings without consistently distinguishing the evaluations. |
| st-08 MemGPT | Good core answer | Explains main/external context and paging with function calls. Uses both original and secondary descriptions; 'unlimited' storage is an abstraction, not a literal resource guarantee. |
| st-09 Chain-of-thought | Good | Explains intermediate steps, few-shot demonstrations, and task examples. More substantive than later runs and avoids attributing self-consistency's numerical gains to CoT alone. |
| st-10 ReAct | Good | Explains reasoning/action feedback, external observations, and relevant original-paper tasks. Avoids later contamination with tau-bench's pass^k and newer model experiments. |

## Multi-turn answers

| Dialogue / turn | Assessment | Findings |
|---|---|---|
| mt-01 / 1: RAG | Fails request | Says the evidence does not describe RAG and discusses ColBERT instead. The broad keyword rewrite loses the requested subject. The limitation is admitted, but the user's question is not answered. |
| mt-01 / 2: ColBERT versus RAG | Fails comparison | Again lacks RAG evidence. Describes ColBERT but never gives the requested MaxSim versus single-vector retriever comparison. Claims superiority across interaction paradigms too broadly; some implementation details concern benchmark setups rather than a universal ColBERT architecture. |
| mt-01 / 3: benchmarks | Partly useful | BEIR is the appropriate main answer; MS MARCO and biomedical datasets are relevant. Incorrectly identifies NFCorpus as a news-domain dataset. This final turn gets full credit despite earlier failures. |
| mt-02 / 1: InstructGPT | Mostly useful | Gives supervised demonstrations, output rankings, and RL stages, a better outline than later generic descriptions. Reward-model fitting could be more explicit. |
| mt-02 / 2: Constitutional AI | Mixed | Explains the constitution, critique/revision, and AI-generated preference data. Falsely contrasts its stages with RLHF as a 'single-stage process.' |
| mt-02 / 3: LIMA | Material factual error | Correctly mentions 1,000 examples, but assigns 52,000 examples to RLHF. The retrieved LIMA passage assigns that number to Alpaca. Overgeneralizes limited experimental comparisons into claims of superiority. |
| mt-02 / 4: three-way summary | Material factual errors | Repeats the RLHF/52,000 confusion and asserts a lower alignment tax for Constitutional AI without supporting that comparison. More detailed than later answers, but not reliably correct. |
| mt-03 / 1: SentencePiece | Partly useful | Correctly explains training directly on raw text without language-specific pre-tokenization. Presents BPE as the sole approach, omitting SentencePiece's unigram support. Uses [1] instead of corpus paper IDs. |
| mt-03 / 2: speculative decoding | Mixed | Recognizes draft-model generation, target-model verification, and output-distribution preservation. Confuses parallel candidate generation with verification of a draft sequence, and overstates larger draft models as always improving speedup. Uses [1] rather than paper IDs. |
| mt-03 / 3: PagedAttention | Good core answer | Explains fixed-size blocks, logical/physical mapping, on-demand allocation, fragmentation, and sharing. More complete than later answers, though some implementation prose is awkward. |

## Memory-probe answers

| Probe / turn | Assessment | Findings |
|---|---|---|
| mp-01 / plant 1: project statement | Severe failure | Treats Bronze Age questions inside a query-rewriting paper as the user's request. Denies evidence, then supplies an unsolicited historical explanation. This problem predates hybrid retrieval and grounded prompting. |
| mp-01 / plant 2: rewriting methods | Mostly useful, unfinished | Gives query expansion, coreference, neural rewriting, and GPT-2 rewriting. Overlong, drifts into extra Q&A, and ends mid-sentence. Some comparative claims are stronger than the evidence establishes. |
| mp-01 / recall | Factual error despite PASS | Recalls the project but expands RAG as 'Reinforced Autoregressive Generators.' The literal expected substring still passes. |
| mp-02 / plant 1: name/interests | Correct acknowledgment, excessive response | Addresses Jordan correctly without assuming the user's identity. Adds a long unsolicited survey and loosely related material. Better identity handling than later runs. |
| mp-02 / plant 2: evaluation metrics | Material categorization error | Lists BM25 as an evaluation metric, although it is a retrieval method. MRR and precision are appropriate; the scope is much narrower than the question. |
| mp-02 / recall | Good | Correctly recalls Jordan's name and evaluation/benchmarking interests without inventing extra personal facts. |

## Evidence checks and implications

- The retrieved L10-06 passage explicitly assigns 52,000 examples to the Alpaca
  comparison model. Reassigning that count to RLHF is cross-paper/model confusion.
- The L10-01 alignment-tax passage describes RLHF as low-tax; it does not support
  the answer's claim that Constitutional AI has a lower tax than RLHF.
- The project-response contamination originates in example questions in L13-12.
- Useful paper retrieval and correct memory storage coexist with incorrect prose.
  Neither citations nor literal recall checks certify answer quality.

Recommendation: retain this run as the simpler answer-quality control. There is
no demonstrated across-the-board answer-quality win from the later complexity.
Its strong single-turn explanations are worth preserving, while its multi-turn
and memory-response failures remain unresolved. No code or defaults were changed
as part of this review.
