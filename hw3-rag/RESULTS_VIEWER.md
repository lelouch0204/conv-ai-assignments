# Comparing experiment outputs

Open `compare_results.html` in a desktop browser and select a JSON file for each
side. It is a standalone local file: no installation, server, internet access, or
upload is required. If the repository is on PACE, copy the HTML and the result
JSON files to your laptop first. The HTML does not need the rest of the repository.

For the current review, compare `results/rewrite-3b-bm25.json` against
`results/end-to-end-context-3b-cap1-k10-grounded.json` (or the non-grounded k=10 run).

The viewer supports:

- Public dev results, expanded evaluation groups, frozen retrieval replay, and
  memory-extraction case results.
- Side-by-side answers matched by group, case ID, and turn position, with missing
  turns retained and differing questions/phases explicitly flagged.
- Group/search filters and a changed-answer/citation filter.
- Saved headline metrics, full configurations, and configuration differences.
- Expandable queries, selections, evidence passages, memory audits, and raw turns.

Experiment text is displayed verbatim, including Markdown, rather than executed
as HTML. This avoids rendering potentially untrusted document or model content.
No answer-quality score is inferred from the saved retrieval/memory metrics.
Missing configuration keys remain visibly missing rather than silently assuming
historical defaults. Different group labels are not automatically merged.

Validation covered normalization/alignment for supported schemas and actual run
files, including missing cases and invalid input. Browser UI was not exercised
with an automated browser in this environment; no browser runtime was installed.
