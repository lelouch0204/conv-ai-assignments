"""Replay frozen conversation inputs through real context selection and retrieval.

No answers or memories are generated, so model comparisons see identical inputs.
Input is a saved eval_dev JSON containing resolver_context audits.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from ta_bot import TABot


def frozen_cases(source):
    turns = list(source.get("single_turn_results", []))
    for dialogue in source.get("multi_turn_results", []):
        turns.extend(dict(turn, id=f"{dialogue['id']}-{i}")
                     for i, turn in enumerate(dialogue["turns"], 1))
    cases = []
    for turn in turns:
        audit = turn.get("retrieval_audit") or {}
        payload = audit.get("resolver_context")
        if payload:
            cases.append({"id": turn.get("id"), "input": payload})
    if not cases:
        raise ValueError("Source must contain contextual resolver audits")
    return cases


def run_cases(bot, cases, log=None):
    results = []
    for case in cases:
        payload = case["input"]
        previous = []
        for item in payload["recent_conversation"]:
            if item["role"] == "user":
                previous.append({"message": item["content"], "chunks": []})
            elif item["role"] == "assistant" and previous:
                previous[-1]["answer"] = item["content"]
        bot.retrieval_sessions = {("replay", "replay"): previous}
        bot.memory = {"replay": {f"f{i}": fact for i, fact in enumerate(payload["stored_user_facts"])}}
        result = {"id": case["id"], "input": payload}
        try:
            rows, _ = bot._retrieve(("replay", "replay"), payload["current_message"])
            result["citations"] = list(dict.fromkeys(r["paper_id"] for r in rows))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["retrieval_audit"] = copy.deepcopy(bot.last_retrieval_audit)
        results.append(result)
        if log is not None:
            audit = result["retrieval_audit"] or {}
            log.write(json.dumps({"id": case["id"], "input": payload,
                                  "raw_selection": audit.get("raw_rewrite"),
                                  "selected_terms": audit.get("selected_context_terms"),
                                  "search_query": audit.get("search_query"),
                                  "fallback": audit.get("rewrite_fallback"),
                                  "validation_error": audit.get("context_selection_error"),
                                  "citations": result.get("citations"),
                                  "error": result.get("error")}) + "\n")
            log.flush()
        if "error" in result:
            break
    return results


def summarize(results):
    """Use the public evaluator's existing paper hit-rate, on completed cases."""
    from eval_dev import hit_rate
    by_id = {r["id"]: r for r in results}
    metrics = {}
    for kind in ("single_turn", "multi_turn"):
        path = Path(__file__).resolve().parent / "dev_eval" / f"{kind}.jsonl"
        scores = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            case_id = item["id"]
            gold = item.get("gold_paper_ids", [])
            if kind == "multi_turn":
                case_id += f"-{len(item['turns'])}"
                gold = item["turns"][-1].get("gold_paper_ids", [])
            if case_id in by_id:
                scores.append(hit_rate(by_id[case_id].get("citations", []), gold))
        metrics[kind + "_hit_rate"] = sum(scores) / len(scores) if scores else None
        metrics[kind + "_count"] = len(scores)
    metrics["fallbacks"] = sum(bool((r.get("retrieval_audit") or {}).get("rewrite_fallback")) for r in results)
    metrics["runtime_errors"] = sum("error" in r for r in results)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path, help="Per-case JSONL log; defaults to OUTPUT.log")
    parser.add_argument("--model", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--is-local", action="store_true")
    mode.add_argument("--endpoint")
    parser.add_argument("--max-chunks-per-paper", type=int, default=1)
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--rewrite-history", choices=["full", "bounded", "users"], default="bounded")
    args = parser.parse_args()
    source_bytes = args.source.read_bytes()
    source = json.loads(source_bytes)
    cases = frozen_cases(source)
    config = dict(source["config"])
    config.update(model=args.model, rewrite_model=args.model, is_local=args.is_local,
                  endpoint=args.endpoint, rewrite_endpoint=None, embedding_endpoint=None,
                  corpus_path=str(Path(__file__).resolve().parent / "corpus"),
                  retrieval_context="rewrite", rewrite_prompt="context_terms",
                  rewrite_history=args.rewrite_history, retriever=args.retriever,
                  max_chunks_per_paper=args.max_chunks_per_paper)
    report = {"config": config, "source": str(args.source),
              "source_sha256": hashlib.sha256(source_bytes).hexdigest(), "results": []}
    bot = None
    log_path = args.log or args.output.with_suffix(".log")
    if log_path.resolve() in {args.output.resolve(), args.source.resolve()}:
        parser.error("Log path must differ from source and output")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting {args.model}, cap={args.max_chunks_per_paper}; details: {log_path}", flush=True)
    try:
        bot = TABot(config)
        with log_path.open("w", encoding="utf-8") as log:
            report["results"] = run_cases(bot, cases, log)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if bot is not None:
            bot.index.close()
        report["metrics"] = summarize(report["results"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("\nSUMMARY (frozen-input retrieval replay)", flush=True)
        for kind, label in (("single_turn", "Single-turn"), ("multi_turn", "Multi-turn final-turn")):
            score = report["metrics"][kind + "_hit_rate"]
            shown = f"{score:.1%}" if score is not None else "N/A"
            print(f"  {label} hit-rate: {shown} ({report['metrics'][kind + '_count']} cases)")
        print(f"  Validation fallbacks: {report['metrics']['fallbacks']}/{len(report['results'])}")
        print(f"  Runtime errors: {report['metrics']['runtime_errors'] + int('error' in report)}")
        print("  Answer generation and memory probes: not run")
        if report.get("error"):
            print(f"  Error: {report['error']}")
        print(f"Saved {args.output}", flush=True)
    if report.get("error") or any("error" in r for r in report["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
