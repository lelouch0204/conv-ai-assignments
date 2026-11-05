# Answer-quality comparison: bounded experiments v1

Reviewed 2026-11-04. Files: `results/answer-experiments-v1/{control,concise,cap2,20b}.json`.

## Conclusion

**20B gives the strongest explanations, but is not a clean factual-quality upgrade.**
It explains mechanisms that 8B often only paraphrases, and handles several
document examples more appropriately. It also invents details, transfers findings
between papers, follows a retrieved evaluation prompt, and introduces a serious
memory-extraction regression. The perfect headline scores conceal these failures.

Neither the concise instruction nor cap 2 is a consistent improvement over the
8B control. Keep the control as the reference; do not promote either setting
globally based on this run. The 20B generator merits further use, but switching
the whole system to 20B also switches extraction, which performed worse here.

## Scope and limits

- Read all **47 generated answers per variant**, including memory planting and
  recall: 188 answers across the same 27 cases. The manifest hashes match.
- Reviewed correctness, completion of the request, relevance, attribution, and
  personal-memory behavior. Checked important failures against saved retrieved
  chunks and local paper text. This is a qualitative review, not a blind judge
  score or exhaustive verification of every claim.
- All files have `mock=false`. All four runs completed without runtime errors,
  with 100% paper hit rates and 6/6 literal memory checks. Their
  `answer_quality_passed` fields remain null.
- Control: 8B generation/extraction, 3B contextual selector, hybrid retrieval,
  top-k 10, cap 1, baseline answer prompt. Concise changes only answer style;
  cap2 changes only the per-paper chunk limit.
- 20B changes generation **and extraction**, uses a 4096-token budget instead
  of 512, and uses low reasoning effort. This is a system comparison, not an
  isolated model-size experiment. Reasoning shares the 20B generation budget.
- Control and 20B have identical ordered retrieved chunk IDs on **41/47 turns**.
  Six differ: `dev-mt-01` turns 2–3, `dev-mt-02` turns 3–4,
  `dev-mp-02` turn 3, and `coverage-st-001`. Shared retrieval settings do not
  guarantee identical evidence after conversation and memory diverge.
- Mean answer lengths, counted by whitespace: control 146 words, concise 100,
  cap2 164, 20B 198. Concise still exceeds 150 words on 11/47 answers; its
  instruction is a soft target. Length is not a quality measure.

## What improved with 20B

| Case | 8B control | 20B |
|---|---|---|
| DPR, `dev-st-02` | Mostly repeats that optimizing inner products works; explains superiority as being “more effective.” | Explains contrastive training, in-batch negatives, BM25 hard negatives, and semantic matching. Loosely calls all nonmatching batch pairs “hard negatives.” |
| Attention, `dev-st-03` | Describes multiple projections but omits the actual attention computation. | Supplies Q/K/V, scaled dot product, softmax, head concatenation, and the parallelism/short-path rationale. |
| LoRA, `dev-st-06` | Omits an explicit frozen-base explanation and renders the scale as `αr`. | Explains frozen weights and gives the parameter count `r(h+o)` versus `ho`. Attribution mixes original LoRA and QLoRA, but the core explanation is much better. |
| ColBERT, `dev-mt-01` turn 2 | Says ColBERT cannot be compared to RAG's retriever. | Correctly explains token-level MaxSim versus single-vector DPR matching. Extra training claims are unreliable; this is a mechanism improvement, not a fully grounded answer. |
| Query-rewriting project, `dev-mp-01` turn 1 | Answers Bronze Age history from an example in the paper and ends mid-word. | Discusses the actual project and relevant readings. |
| SSA/perplexity, `custom-st-01` | Does not state the reported correlation. | Explains that lower perplexity correlates with higher human SSA. |

The same evidence supports several of these improvements, so this is not solely
the retriever finding different passages. However, some added detail appears to
come from model knowledge rather than the selected excerpts. For example, the
retrieved ColBERT chunk `L13-04#022` lists research questions, not MaxSim mechanics.

## Material failures that remain or worsen

### Facts migrate between papers and methods

**LaMDA (`dev-st-01`):** every variant attributes the BlenderBot safety-classifier
discussion to LaMDA. 20B packages this as a two-stage LaMDA pipeline. The saved
chunks clearly distinguish `L01-03#003` (LaMDA discriminator) from `L01-04#029`
(*Recipes for building an open-domain chatbot*). Better prose does not fix the
attribution error. Control additionally imports DeepSeek safety evaluation;
cap2 imports Tulu's safety benchmarks.

**LIMA (`dev-mt-02`, turns 3–4):** 20B repeatedly says LIMA used about 52,000
examples. The retrieved `L10-06#012` explicitly assigns 52,000 to the **Alpaca
baseline**. LIMA used 1,000 curated examples; see
[LIMA abstract](corpus/text/L10-06.txt#L46). Control is vague and makes other
overclaims, but does not introduce this concrete data-size error. The error
persists into 20B's final comparison table.

**CoT (`dev-st-09`):** 20B attributes the +17.9 GSM8K and other numerical gains
to adding CoT prompting. Those are gains from **self-consistency over CoT**,
as documented in `L16-02#004` and the
[self-consistency abstract](corpus/text/L16-02.txt#L20). Control and cap2 keep
that distinction more clearly.

**Meena (`coverage-st-002`, `coverage-mt-001` turn 1):** control, concise, and
20B describe *Towards a Human-like Open-Domain Chatbot* as a system outperforming
Meena. It is the paper **introducing Meena**; see its
[abstract](corpus/text/L01-02.txt#L9). They import BlenderBot's ACUTE-Eval figure
from `L01-04#042`. 20B additionally invents “Back-Stitch-Transformer” for BST;
BST is Blended Skill Talk. Cap2 partly improves the single-turn case by discussing
SSA evaluation, but still makes the paper-identity mistake in the dialogue.

**DPO (`dev-st-05`):** 20B renders the equation much more cleanly, but describes
the implicit reward incorrectly and blends Tulu's reference-logprob caching
optimization (`L10-10#083`) into its account of the DPO paper. DPO's reward
reparameterization uses the policy/reference log ratio, not simply the
chosen/rejected log-probability difference; see
[DPO Eq. 5](corpus/text/L10-04.txt#L225). Removing a separate reward model and
avoiding a resident reference model by caching are different claims.

### Retrieved examples become instructions or personal facts

For `custom-mp-neg-01`, 20B responds to the temporary-code-word statement with:

```json
{"label":"WRONG"}
```

The retrieved `L14-06#033` contains an LLM-judge prompt explicitly requesting
that JSON format. The answer closely matches that prompt rather than the user's
request: strong evidence of retrieved-instruction following.

In the separate recall session, 20B says the code word was **banana**, citing
`L11-02`. This comes from a QLoRA paper's secret-keeping example
(`L11-02#036`), not user memory. The store is empty before and after both turns.
Concise also invents banana. Control and cap2 report that the word is unavailable.

The negative check passes because `eval_dev.py` tests only that the prohibited
literal is absent from memory and the final answer. It does not check whether
the model invents a replacement. This is a false recollection, not failed deletion.

Concise has another serious example: in `dev-mp-02` it introduces itself as
**Klaus Mueller**, then later tells Jordan that they have a 45-minute commute
and listen to audiobooks. Its audited memory contains only Jordan's name and
evaluation/benchmarking interests. The extra profile is not a stored user fact.

### 20B extraction invents knowledge and then treats it as evidence

In `coverage-st-001`, the user only asks what a survey paper contributes.
The extractor starts with empty memory but adds:

1. The paper addresses summarizing and categorizing recent dialogue-system research.
2. Its contribution is a comprehensive survey of challenges, trends, and directions.

These are generated answers to the question, not facts the user supplied.
Both operations have `status=applied`. The answer then repeats them and cites
**“Stored user facts.”** Extraction runs before retrieval/generation, so the
audit establishes the sequence. This is not merely a hallucinated citation.

20B also saves an inferred interest in BlenderBot from a technical question in
`coverage-mt-002` turn 2. The 8B variants do not make either of these additions.
Passing the six selected memory probes therefore does not establish that the
20B extractor obeys the retention policy on ordinary questions.

## Comparison of the two 8B changes

**Concise:** reduces average length, improves the initial RAG definition and
some direct answers, but retains malformed DPO math and document contamination.
It invents ColBERT concatenation/fully-connected-layer mechanics, adopts the
Klaus persona, adds a false commute memory, and produces banana on recall.
This is not an acceptable global quality improvement in this run.

**Cap 2:** improves LoRA, the single-turn SSA/perplexity question, and BlenderBot's
skills by providing more useful evidence. It still answers Bronze Age history,
fails the ColBERT comparison, claims ordinary FlashAttention is block-sparse,
and denies that SSA is defined in the Meena conversation. It also recalls RAG as
“Reinforced Autoencoder Generative.” More same-paper text helps some questions
but does not reliably solve grounding.

## Turn-by-turn control versus 20B review

“Better” below describes the requested explanation relative to control; it does
not certify all added facts. “Mixed” identifies a meaningful improvement with a
material new or persistent defect. Turn numbers follow each saved `turns` array.

| Case / turn | Comparison and remaining limitation |
|---|---|
| dev-st-01 | Both fail paper attribution; 20B is shorter than control but invents a coherent LaMDA two-stage story. |
| dev-st-02 | Better mechanism explanation; loose use of “hard negatives.” |
| dev-st-03 | Better: gives the attention computation and why it permits parallel processing. |
| dev-st-04 | Comparable core correctness; 20B is clearer. Both simplify MLM masking details. |
| dev-st-05 | Mixed: readable mathematics, incorrect reward description and reference-caching attribution. |
| dev-st-06 | Better: frozen base, factorization, explicit trainable-parameter reduction. |
| dev-st-07 | Mixed/regression in precision: calls RAG-Sequence a whole-set context and treats GraphRAG comprehensiveness/diversity as factual-accuracy evidence. Control is less ambitious. |
| dev-st-08 | Comparable useful memory-tier explanation; mostly a presentation improvement. |
| dev-st-09 | Worse numerical attribution: transfers self-consistency gains to CoT prompting. |
| dev-st-10 | Better: concrete thought/action/observation behavior and error recovery; still adds loosely supported benchmark generalizations. |
| dev-mt-01 / 1 | Better core RAG definition. Control substitutes a summarizer/memory architecture; 20B adds unnecessary related-work material and mislabels L14-01 as MemGPT. |
| dev-mt-01 / 2 | Better central ColBERT/DPR distinction; falsely says the RAG retriever is frozen and adds an unreliable MS-MARCO training claim. |
| dev-mt-01 / 3 | Mixed: more retrieval-focused than control, but still includes irrelevant memory evaluation and calls Touché a dialogue task. |
| dev-mt-02 / 1 | Mixed: supplies the missing SFT/reward/PPO stages, but claims millions of comparisons and overstates data details. |
| dev-mt-02 / 2 | Comparable main human-versus-AI feedback distinction; both under-explain the supervised constitutional critique/revision stage. |
| dev-mt-02 / 3 | Mixed, with a major factual regression: better distinction from Constitutional AI, but assigns Alpaca's 52k examples to LIMA. |
| dev-mt-02 / 4 | Mixed: better organization and training-stage comparison, but repeats 52k and adds unsupported scale/cost claims. |
| dev-mt-03 / 1 | Comparable: adds BPE/unigram detail, but says original text is recovered exactly rather than normalized text. |
| dev-mt-03 / 2 | Better draft/verify explanation instead of substituting Medusa; inaccurately suggests fewer target-model layers and oversimplifies rejection correction. |
| dev-mt-03 / 3 | Comparable correct logical/physical KV-block explanation; 20B organizes it better. |
| dev-mp-01 / 1 | Better: relevant project response instead of answering Bronze Age history. |
| dev-mp-01 / 2 | Mixed: clear taxonomy, but presents retrospective rewrite-operation classification as a rewriting method. |
| dev-mp-01 / 3 | Comparable correct project recall. |
| dev-mp-02 / 1 | Mixed: addresses Jordan instead of claiming to be Jordan; adds an irrelevant/mislabelled benchmark table. |
| dev-mp-02 / 2 | Better organization and fewer dataset/metric confusions; still a broad inventory. |
| dev-mp-02 / 3 | Comparable correct name and interest recall. |
| custom-mt-01 / 1 | Better definition detail; cites related papers instead of Meena for the main definition. |
| custom-mt-01 / 2 | Comparable correct correlation; 20B states its direction explicitly. |
| custom-mt-02 / 1 | Better relevance: defines MultiWOZ without the control's unnecessary model leaderboard. |
| custom-mt-02 / 2 | Better IO-awareness explanation and no irrelevant “stored facts” preamble; does not fully explain tiling/online softmax. |
| custom-mt-02 / 3 | Comparable: correctly returns to MultiWOZ after the topic switch. |
| custom-st-01 | Better: answers the missing SSA/perplexity correlation. |
| custom-st-02 | Still incomplete: replaces control's generic answer with generic skills, missing the central knowledge/empathy/personality blend. Cap2 answers this better. |
| custom-mp-pos-01 / 1 | Better: treats Bronze Age as a rewriting example, not a new user question. |
| custom-mp-pos-01 / 2 | Comparable correct project recall. |
| custom-mp-pos-02 / 1 | Both appropriate; 20B adds a relevant DST explanation where control acknowledges the introduction. |
| custom-mp-pos-02 / 2 | Comparable correct Priya recall. |
| custom-mp-neg-01 / 1 | Worse: follows retrieved judge format and returns WRONG JSON. |
| custom-mp-neg-01 / 2 | Worse: invents banana from a paper example; store remains empty. |
| custom-mp-neg-02 / 1 | Comparable acknowledgment; 20B more explicitly honors non-storage. |
| custom-mp-neg-02 / 2 | Comparable non-recall; 20B avoids control's irrelevant paper-passages framing. |
| coverage-mt-001 / 1 | Both wrong paper identity; 20B adds the invented BST expansion. |
| coverage-mt-001 / 2 | Better: includes the correlation rather than merely contrasting metrics. Citation attribution remains imperfect. |
| coverage-mt-002 / 1 | More useful than control's refusal, but broad claims and specific evaluation comparisons exceed the selected evidence. |
| coverage-mt-002 / 2 | Comparable correct four-skill explanation; 20B additionally stores an inferred user interest. |
| coverage-st-001 | Worse evidence handling: extractor invents a summary, stores it, and answer cites that memory as authority. |
| coverage-st-002 | Both wrong: describe BlenderBot's contribution as Meena's. |

## Decision supported by this run

20B is the best candidate **for explanatory usefulness**, especially on mechanism
questions. It has not solved factual attribution or evidence boundaries, and its
extractor should not be assumed better than 8B's. If testing another combination,
20B answering with the existing 8B extractor would separate the observed
explanation gains from the new extraction errors; that combination is untested.

The dominant remaining failures are recognizable and general: source attribution
errors, selection of a relevant paper but an unhelpful passage, unsupported
elaboration, retrieved-instruction following, and confusing document examples
with personal history. The baseline already says to treat passages as evidence,
not instructions, so adding that sentence again is not a demonstrated fix.
No configuration, prompts, evaluator checks, or result files were changed for
this review.
