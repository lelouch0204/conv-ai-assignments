# Repository Guidelines

## Project Structure & Module Organization

- `ta_bot.py` implements `TABot`, the interface imported by the grading harness.
- `eval_dev.py` runs structural checks and evaluates the public examples in `dev_eval/`. `mock_endpoint.py` supplies a local, canned vLLM-compatible endpoint.
- `corpus/` contains `corpus.db`, paper metadata, extracted text, default chunks, and the corpus build script. See `corpus/README.md` for its schema and rebuilding instructions.
- `requirements.txt` lists Python dependencies. The assignment and submission requirements are in `README.md`.

## Build, Test & Development Commands

- `pip install -r requirements.txt` installs dependencies.
- `python eval_dev.py --mock --baseline` runs preflight and the public dev evaluation using the local mock.
- `python eval_dev.py --endpoint http://localhost:8000/v1 --model MODEL` evaluates against a running course endpoint.
- `python eval_dev.py --mock --baseline --top-k 5 --output results/run.json` saves a run's configuration and results, replacing an existing file. Use distinct output paths for parallel experiments.
- `python mock_endpoint.py` starts the mock endpoint independently.

## Coding Style & Interfaces

Use four-space Python indentation, descriptive `snake_case` names, and type annotations where useful. Follow the surrounding code's docstrings and standard-library conventions. No formatter or linter is configured. Preserve the `TABot` class and required method signatures; obtain the endpoint, model, corpus path, temperature, and seed from its config. Return paper IDs, not chunk IDs, in citations.

## Testing Guidelines

Run `python eval_dev.py --mock` after changes to the bot or evaluation flow. The preflight checks interface shape; the dev set reports retrieval and memory results. Mock completions are canned and cannot measure answer quality. For generation quality, also test with a real course endpoint when available. Add focused tests for changed behavior; no test framework or coverage threshold is currently configured.

## Collaboration & Configuration

For sequential experiments, run the newest configuration first. Save and confirm
each configuration's results before starting the next, and stop on runtime errors
after saving available diagnostics. Use separate output paths per configuration.

The `is_local` Transformers inference path is temporary development code. Remove it and its evaluation flags before submission; submitted inference must use the configured course endpoint.

No commit conventions are established in this project directory's Git history. Use concise, descriptive commit subjects and explain behavior changes and validation in pull requests. Keep experiment settings configurable and use separate output files for parallel runs. Do not hard-code endpoints or paper IDs, use external inference APIs, or alter essential assignment files without a reason. Follow the academic-integrity and AI-use disclosure requirements in `README.md`.
