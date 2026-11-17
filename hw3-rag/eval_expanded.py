"""Evaluate the separate expanded ZIP without replacing instructor dev data."""
import argparse
import contextlib
import hashlib
import io
import json
import sqlite3
import zipfile
from pathlib import Path

from eval_dev import run_single_turn, run_multi_turn, run_memory_probes
from ta_bot import TABot

ROOT = Path(__file__).resolve().parent


def load_groups(path, corpus):
    with zipfile.ZipFile(path) as archive:
        datasets = {name: [json.loads(line) for line in archive.read(f"eval_set/{name}.jsonl").decode().splitlines()
                           if line.strip()]
                    for name in ("single_turn", "multi_turn", "memory_probes")}
    with sqlite3.connect(f"file:{Path(corpus).resolve() / 'corpus.db'}?mode=ro", uri=True) as db:
        paper_ids = {r[0] for r in db.execute("SELECT paper_id FROM papers")}
    seen = set()
    for name, rows in datasets.items():
        for row in rows:
            if row["id"] in seen:
                raise ValueError(f"Duplicate ID: {row['id']}")
            seen.add(row["id"])
            if name == "memory_probes":
                if row["type"] not in {"positive", "negative"} or not row["expected_fact"]:
                    raise ValueError(f"Invalid memory probe: {row['id']}")
                sessions = [row["plant_session"], row["test_session"]]
                turns = [t for s in sessions for t in s["turns"]]
                if sessions[0]["user_id"] != sessions[1]["user_id"] or sessions[0]["session_id"] == sessions[1]["session_id"]:
                    raise ValueError("Memory probes require the same user in distinct sessions")
            else:
                if not row["id"].startswith(("custom-", "coverage-")):
                    raise ValueError(f"Unknown question group: {row['id']}")
                turns = row["turns"] if name == "multi_turn" else [row]
                for turn in turns:
                    if not turn.get("gold_paper_ids") or set(turn["gold_paper_ids"]) - paper_ids:
                        raise ValueError(f"Invalid paper IDs: {row['id']}")
            if not turns or any(t.get("role", "user") != "user" for t in turns):
                raise ValueError(f"Unsupported turns: {row['id']}")
    groups = []
    # Specific conversational diagnostics first; broad templates last.
    for prefix in ("custom", "coverage"):
        for name in ("multi_turn", "single_turn"):
            groups.append((f"{prefix}_{name}", name,
                           [r for r in datasets[name] if r["id"].startswith(prefix + "-")]))
        if prefix == "custom":
            for kind in ("positive", "negative"):
                groups.append((f"memory_{kind}", "memory_probes",
                               [r for r in datasets["memory_probes"] if r["type"] == kind]))
    return groups


def evaluate_case(bot, kind, item):
    # Retain loaded models/index, but isolate every question/dialogue/probe.
    for name in ("memory", "history", "retrieval_sessions"):
        getattr(bot, name).clear()
    bot.last_memory_audit = bot.last_retrieval_audit = bot.last_memory_error = None
    records = []
    with contextlib.redirect_stdout(io.StringIO()):
        if kind == "memory_probes":
            passed, _ = run_memory_probes(bot, [item], records=records)
            score = passed
        elif kind == "multi_turn":
            score = run_multi_turn(bot, [item], session_prefix="expanded-mt", records=records)
        else:
            score = run_single_turn(bot, [item], session_prefix="expanded-st", records=records)
    record = records[0]
    record["dataset_item"] = item  # Criteria/evidence are saved for review, never sent to TABot.
    record["score"] = score
    record["answer_quality_passed"] = None  # No automatic semantic answer judge.
    return record


def has_error(record):
    return "error" in record or any("error" in t for t in record.get("turns", []))


def run_groups(bot, groups, report, output, log):
    def save():
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(output)

    for label, kind, items in groups:
        records = []
        report["groups"][label] = {"kind": kind, "planned": len(items), "results": records}
        print(f"Starting {label}: {len(items)} cases", flush=True)
        for item in items:
            record = evaluate_case(bot, kind, item)
            records.append(record)
            log.write(json.dumps({"group": label, **record}) + "\n")
            log.flush()  # Preserve each finished case even if a GPU job is interrupted.
            if has_error(record):
                break
        summary = {"completed": len(records), "runtime_errors": sum(has_error(r) for r in records)}
        if kind == "memory_probes":
            summary["passed"] = sum(r["passed"] for r in records)
            headline = f"{summary['passed']}/{len(records)} passed (literal checks)"
        else:
            summary["hit_rate"] = sum(r["score"] for r in records) / len(records) if records else None
            headline = f"{summary['hit_rate']:.1%} paper hit-rate" if records else "no cases"
        report["groups"][label]["summary"] = summary
        save()
        print(f"  {label}: {headline}; errors={summary['runtime_errors']}. Saved {output}", flush=True)
        if summary["runtime_errors"]:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "ta_bot_evaluation_set_expanded.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "results/expanded/selected-config.json")
    parser.add_argument("--config", type=Path, help="Config JSON or saved run containing config; overrides defaults")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="Override any bot config field")
    parser.add_argument("--scope", choices=["all", "custom", "coverage", "memory"], default="all")
    parser.add_argument("--limit", type=int, help="Maximum cases per group for smoke runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--is-local", action="store_true")
    mode.add_argument("--endpoint")
    mode.add_argument("--mock", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = dict(endpoint=None, model="meta-llama/Llama-3.1-8B-Instruct", corpus_path=str(ROOT / "corpus"),
                  temperature=0, seed=42, mode="baseline", retriever="hybrid", top_k=5, candidate_k=20,
                  rrf_constant=60, max_chunks_per_paper=1, retrieval_context="rewrite",
                  rewrite_model="meta-llama/Llama-3.2-3B-Instruct", rewrite_prompt="context_terms",
                  rewrite_history="bounded", embedding_model="sentence-transformers/all-mpnet-base-v2",
                  embedding_device="cuda", memory_mode="extracted", memory_prompt="few_shot",
                  memory_answer_prompt="complete", max_new_tokens=512)
    if args.config:
        supplied = json.loads(args.config.read_text())
        config.update(supplied.get("config", supplied))
    for override in args.set:
        key, value = override.split("=", 1)
        config[key] = json.loads(value)
    groups = load_groups(args.dataset, config["corpus_path"])
    groups = [(label, kind, items) for label, kind, items in groups
              if args.scope == "all" or label.startswith(args.scope + "_")]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        groups = [(label, kind, items[:args.limit]) for label, kind, items in groups]
    for label, _, items in groups:
        print(f"{label}: {len(items)}", flush=True)
    if args.validate_only:
        return
    if not (args.is_local or args.endpoint or args.mock):
        parser.error("Specify --is-local, --endpoint, or --mock")
    config.update(is_local=args.is_local, endpoint=args.endpoint)
    if args.mock:
        config.update(model="mock-model", rewrite_model="mock-model", rewrite_endpoint=None, embedding_endpoint=None)
        from mock_endpoint import start_mock_endpoint
        config["endpoint"], server = start_mock_endpoint()
    else:
        server = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.output.with_suffix(".log")
    report = {"dataset": str(args.dataset), "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
              "config": config, "mock": args.mock, "scope": args.scope, "groups": {}}
    bot = None
    try:
        bot = TABot(config)
        with log_path.open("w", encoding="utf-8") as log:
            ok = run_groups(bot, groups, report, args.output, log)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"ERROR: {report['error']}; saved {args.output}", flush=True)
        ok = False
    finally:
        if bot is not None:
            bot.index.close()
        if server is not None:
            server.shutdown()
            server.server_close()
    print(f"Detailed per-case log: {log_path}")
    print("Answers and memory probes executed for selected groups; answer correctness requires review.")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
