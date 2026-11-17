# Development conversation judge

`eval_judge.py` scores saved expanded **or** instructor dev results without changing
those files or calling the bot again. Keep their judge outputs separate. This is
our development rubric based on the public assignment criteria, not a reproduction
of the hidden judge. README.md is unchanged.

## Run on an allocated GPU

Activate the project environment, then run a small diagnostic first:

```bash
bash run_judge.sh \
  --input results/expanded/job-6799921/selected-config.json \
  --output results/judge/k10-grounded-diagnostic.json \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --case-id expanded-mp-pos-10 --case-id coverage-st-044
```

For the whole dataset, remove both `--case-id` arguments and choose a new output
path. `--limit N` limits conversations. `--prepare-only` saves inputs without model
inference. `--resume` retries failed or unfinished judgments with identical settings;
`--overwrite` explicitly replaces a judge report. Each answer is saved immediately;
malformed JSON, fabricated evidence quotes, and runtime errors stop the run with
raw diagnostics saved. No silent truncation or automatic score repair occurs.

For the course endpoint, use `python eval_judge.py --endpoint "$COURSE_ENDPOINT"`
instead of the shell wrapper, plus the same input/output/model flags. Only use
allowed course models. Model choice is independent of the answering model. Local
Transformers inference is temporary development code, not submitted bot inference.

## Meaning of the scores

Each answer receives 1–5 scores for accuracy, relevance, completeness, grounding,
and holistic overall quality. The judge sees earlier conversation turns, explicit
memory-session boundaries, memory snapshots, retrieved passages, and dataset
reference criteria/excerpts where present. It does not see existing scores or bot
model/configuration. References are not complete for every case; the judge must
report limitations and may leave unverifiable dimensions unscored (`null`).

Conversation scores average their scored answers; the headline averages scored
conversations equally. Check completion status and unscored dimensions before
comparing runs. This aggregation is ours: do not map it to the course's 0.76
threshold, whose normalization is unspecified. Retrieval hit-rate is separate.

## Reviewing judge errors and bonus evidence

The report retains the exact prompt, per-answer messages, raw judge response,
scores, verbatim findings, source-file hash, model, and settings. A quote check
only proves the quotation exists, not that the judge interpreted it correctly.
An 8B judge can share the answering model's errors; manually review high and low
scores, paper attribution, personal recall, and disagreements across judge models.

For each disputed score, record:

- Run path/hash, case ID, turn, judge model and score.
- Exact user question, answer, and judge explanation.
- Correct assessment with a paper excerpt and locator or memory evidence.
- Why the judge's reasoning is wrong, and the proposed corrected score.
- Reviewer and review date; whether the dispute is confirmed or unresolved.

A disagreement with our judge is a development finding. The README bonus concerns
an evidenced mistake by the grading judge; retain the actual course judgment if
available. Do not claim a local disagreement proves bonus eligibility, infer the
hidden judge prompt, or optimize answers to exploit a judge weakness.
