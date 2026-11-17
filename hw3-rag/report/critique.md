# Assignment 3 Report: Revision Instructions

## Objective

Revise `conv_ai_hw3.pdf` (and its corresponding LaTeX source) to ensure compliance with the Assignment 3 README and improve technical clarity.

**Priorities:**
1. Satisfy all mandatory rubric requirements.
2. Preserve technical correctness and experimental evidence.
3. Resolve inconsistencies and ambiguous claims.
4. Fit the entire report within the **3-page limit**, including AI-use disclosure.
5. Avoid unnecessary rewriting or stylistic changes.

Do not invent experimental results, implementation details, or reproducibility evidence. Consult the actual code, evaluation outputs, and README whenever necessary.

---

## P0: Mandatory Compliance Fixes

### 1. Reduce the report to 3 pages

**Current issue:** The report occupies 4 pages, with the AI-use disclosure spilling onto page 4.

**Required changes:**
- Ensure the final PDF is at most 3 pages, including the disclosure.
- Remove any standalone abstract, if present in the source.
- Condense Section 4 (End-to-End System Performance), especially prose that repeats information already presented in Table 2.
- Reduce redundant explanations and overly long figure captions.
- Consider reducing Figure 1's vertical footprint if necessary.
- Preserve important experimental details, findings, and rubric-required sections.

Do not solve the page-limit issue by removing critical ablation methodology or memory-policy information.

### 2. Clarify when memory is written

**Current issue:** Section 2.1 explains what memory stores and how extraction works, but does not explicitly establish when extraction occurs.

**Required changes:**
- State when memory extraction is triggered.
- Clarify whether extraction occurs after every user turn, only when personal information is detected, or according to another condition.
- Explain whether memory writes happen before or after response generation, if relevant.
- Describe when existing facts are updated or deleted.
- Confirm all statements against the implementation.

Keep this addition concise, ideally 1–3 sentences.

### 3. Strengthen reproducibility information

**Current issue:** Section 6 reports `temperature=0`, `seed=42`, evaluation commands, and configuration parameters, but doesn't establish empirical repeatability.

**Required changes:**
- Check the README's reproducibility requirements.
- If repeated evaluation runs exist, report their score differences or other relevant reproducibility evidence.
- If repeated evaluations were not performed, do not claim that determinism guarantees identical results.
- Verify that the documented commands and configuration correspond to the actual submission.
- Ensure the report does not imply stronger reproducibility guarantees than supported by evidence.

Do not fabricate repeated-run results.

---

## P1: Technical Accuracy and Consistency

### 4. Reconcile LLM judge scores

The current report contains:

| Location | Reported score |
|---|---|
| Figure 1 | 3.82 |
| Section 3.3 | 3.822 |
| Table 1, complete architecture | 3.831 |

**Required changes:**
- Identify the exact experimental configuration represented by each score.
- Determine whether differences result from rounding or different configurations.
- If 3.822 corresponds to Top-m-P without abstract folding and 3.831 corresponds to the complete architecture, explicitly distinguish them.
- If the results should represent the same experiment, correct the inconsistency using the actual evaluation output.

Ensure figure captions, tables, and narrative claims agree.

### 5. Clarify ablation controls

**Current issue:** The ablation compares uncapped hybrid retrieval against Pre-RRF Per-Document Grouping (Top-m-P), while the full architecture includes other improvements.

**Required changes:**
- Define precisely what changes between the baseline and ablated configuration.
- Establish whether abstract folding, relevance gating, prompt construction, generation settings, and memory behavior are held constant.
- If multiple components differ, acknowledge this and avoid attributing the entire improvement exclusively to Top-m-P.
- Ensure the ablation is genuinely a single-axis experiment, as required by the README.

The intended causal claim should be supported by the actual experimental setup.

### 6. Clarify candidate monopolization statistics

**Current issue:** Section 3.1 states that one paper occupies an average of 18.4 out of 20 candidate slots in both BM25 and dense retrieval.

This is ambiguous.

**Required changes:**
- Verify whether 18.4 is calculated separately for BM25 and dense retrieval, or averaged across the two.
- State the aggregation explicitly.
- Verify the associated 98.4% statistic.
- Ensure the statistics agree with Figure 1 and the raw experimental outputs.

Preserve the central finding about pre-fusion candidate starvation.

### 7. Distinguish retrieval hit-rate from answer quality

**Current observation:** Table 1 reports a 100% retrieval hit-rate for the pure BM25 baseline, despite a substantially lower LLM judge score.

This is not necessarily contradictory.

**Required changes:**
- Briefly explain that retrieving the correct source paper does not guarantee a complete, accurate, or well-grounded answer.
- Distinguish retrieval success from downstream generation quality.
- Avoid implying that improved document diversity automatically produces better answers without supporting evaluation evidence.

This distinction strengthens the technical interpretation.

---

## P2: Bonus Section Improvement

### 8. Strengthen the LLM judge failure analysis

**Current example:** Section 5 analyzes a judge error on `custom-st-27`, concerning TOFU's use of fictitious author profiles.

**Concern:** The current quoted paper excerpt supports the motivation for a clean unlearning setup, but the judge's rationale makes a more specific distinction between fine-tuning data construction and evaluating unlearning.

**Required changes:**
- Consult the actual retrieved evidence or source paper.
- If available, include a short additional excerpt establishing how TOFU uses fictitious author biographies for fine-tuning and unlearning evaluation.
- Explain precisely why the judge's objection is incorrect.
- Avoid overstating what the cited excerpt independently establishes.
- Preserve the original model answer, judge verdict, and failure diagnosis.

Keep the analysis compact. Do not sacrifice mandatory report content to expand the bonus section.

---

## P3: Final Submission Verification

Review the final report against the README using this checklist:

- [ ] Entire report fits within 3 pages.
- [ ] No unnecessary standalone abstract.
- [ ] Ablation has a clearly defined experimental axis.
- [ ] Ablation includes a plot and quantitative measurements.
- [ ] Ablation includes a defensible interpretation.
- [ ] Memory design explains what is stored.
- [ ] Memory design explains when facts are written, updated, and deleted.
- [ ] Memory design explains refused information and privacy boundaries.
- [ ] AI-use disclosure identifies tools, purposes, and human verification.
- [ ] AI-use disclosure occupies no more than half a page.
- [ ] Reproducibility section describes accurate commands and settings.
- [ ] Numerical claims match the actual experimental outputs.
- [ ] Tables, figure captions, and prose are mutually consistent.
- [ ] Bonus judge analysis is supported by quoted evidence.
- [ ] No unsupported or fabricated claims.

## Editing Constraints

**Preserve:**
- Overall report structure wherever practical.
- Figure 1 and its central findings.
- Top-m-P methodology and mathematical details.
- Abstract folding and relevance-gating descriptions.
- Memory privacy and reset behavior.
- Key quantitative benchmark results.
- Bonus judge-failure example.

**Avoid:**
- Introducing new experiments or results without evidence.
- Making unsupported causal claims.
- Replacing technical explanations with vague summaries.
- Excessively shrinking fonts or margins to meet the page limit.
- Extensive stylistic rewrites when targeted edits suffice.

## Expected Deliverable

Produce a revised, compilable LaTeX report and final PDF satisfying the 3-page limit.

After revision, provide a short change summary indicating:
1. Which compliance issues were resolved.
2. Which numerical inconsistencies were corrected.
3. Whether any claims could not be verified against available code/results.
4. Final compiled PDF page count.

**The main goal is a technically defensible, rubric-compliant submission with minimal disruption to the existing report.**