"""Run independent memory extraction cases; save audits for semantic review."""
import argparse
import hashlib
import json
from pathlib import Path

from ta_bot import TABot, MEMORY_PROMPT, MEMORY_FEW_SHOT_PROMPT

ROOT = Path(__file__).resolve().parent


def run_cases(bot, cases):
    records = []
    for case in cases:
        # Do not expose expected operations to the extraction model.
        bot.memory.clear()
        bot.history.clear()
        bot.memory["case_user"] = dict(case["existing_facts"])
        # Allocate above every supplied ID, including sparse IDs.
        ids = [int(k[1:]) for k in case["existing_facts"] if k.startswith("f") and k[1:].isdigit()]
        bot.next_fact_id = max(ids, default=0) + 1
        bot.last_memory_error = None
        bot.last_memory_audit = None
        error = None
        try:
            bot._extract_memory("case_user", case["message"])
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        audit = bot.last_memory_audit
        valid = audit is not None and audit["status"] in {"applied", "no_change"}
        expected = case["expected_operations"]
        before = case["existing_facts"]
        after = bot.memory.get("case_user", {})
        targets = {op["id"] for op in expected if op["operation"] in {"update", "delete"}}
        unrelated_preserved = all(after.get(k) == v for k, v in before.items() if k not in targets)
        record = {**case, "audit": audit, "error": error,
                  "checks": {"valid_operations": valid,
                             "expected_no_write_satisfied": (valid and after == before) if not expected else None,
                             "unrelated_facts_preserved": unrelated_preserved},
                  "semantic_review": {"eligible_fact_recall": None,
                                      "unwanted_retention": None,
                                      "update_delete_correct": None}}
        records.append(record)
        print(f"{case['id']} ({case['category']}): valid={valid}, "
              f"status={audit['status'] if audit else 'missing'}, "
              f"no_write={record['checks']['expected_no_write_satisfied']}", flush=True)
    return records


def summarize(records):
    no_write = [r for r in records if not r["expected_operations"]]
    return {"cases": len(records),
            "valid_operations": sum(r["checks"]["valid_operations"] for r in records),
            "no_write_cases": len(no_write),
            "no_write_passed": sum(r["checks"]["expected_no_write_satisfied"] for r in no_write),
            "unrelated_facts_preserved": sum(r["checks"]["unrelated_facts_preserved"] for r in records),
            "semantic_review_pending": len(records),
            "eligible_fact_recall": None, "unwanted_retention": None,
            "update_delete_correct": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--is-local", action="store_true")
    backend.add_argument("--endpoint")
    backend.add_argument("--mock", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", type=Path, default=ROOT / "tests/data/memory_extraction_cases.jsonl")
    parser.add_argument("--corpus", default=str(ROOT / "corpus"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-prompt", choices=["zero_shot", "few_shot"], default="few_shot")
    parser.add_argument("--extraction-max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    raw_data = args.cases.read_bytes()
    cases = [json.loads(line) for line in raw_data.splitlines() if line.strip()]
    if not cases or len({c['id'] for c in cases}) != len(cases):
        parser.error("Dataset must be nonempty with unique IDs")
    for case in cases:
        if not isinstance(case["message"], str) or not isinstance(case["existing_facts"], dict) or not isinstance(case["expected_operations"], list):
            parser.error(f"Invalid case: {case['id']}")
    server = None
    endpoint = args.endpoint
    if args.mock:
        from mock_endpoint import start_mock_endpoint
        endpoint, server = start_mock_endpoint()
    config = {"endpoint": endpoint, "model": args.model, "is_local": args.is_local,
              "corpus_path": args.corpus, "seed": args.seed, "temperature": args.temperature,
              "timeout": args.timeout, "memory_mode": "extracted",
              "memory_prompt": args.memory_prompt, "extraction_max_tokens": args.extraction_max_tokens}
    try:
        bot = TABot(config)
        records = run_cases(bot, cases)
        result = {"config": config, "mock": args.mock, "dataset": str(args.cases),
                  "dataset_sha256": hashlib.sha256(raw_data).hexdigest(),
                  "extraction_prompt": MEMORY_FEW_SHOT_PROMPT if args.memory_prompt == "few_shot" else MEMORY_PROMPT,
                  "metrics": summarize(records), "cases": records,
                  "scoring_note": "Automatic checks assess structure and unchanged memory only. Review fact meaning and unsupported additions manually; null semantic metrics are unscored, not failures or passes."}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["metrics"], indent=2))
        print(f"Saved {args.output}. Semantic correctness requires review.")
        bot.index.close()
    finally:
        if server:
            from mock_endpoint import stop_mock_endpoint
            stop_mock_endpoint(server)


if __name__ == "__main__":
    main()
