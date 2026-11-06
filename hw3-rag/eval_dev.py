#!/usr/bin/env python3
"""
eval_dev.py — Local dev-set evaluation for A3.

Runs your TABot against the dev eval data and reports:
  - Single-turn retrieval hit-rate (paper-level)
  - Multi-turn retrieval hit-rate
  - Memory probe pass/fail (positive probes only — no Judge)

This is a quick self-check. The real grading (Tier-2) runs on PACE-ICE
with the hidden set and the Llama Judge.

Usage
-----
    # With the mock endpoint (no GPU needed):
    python eval_dev.py --mock

    # With the real vLLM endpoint:
    python eval_dev.py --endpoint http://... --model llama-3.1-...

    # Specify corpus path (default: ./corpus)
    python eval_dev.py --mock --corpus ./my_corpus
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEV_DIR = SCRIPT_DIR / "dev_eval"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        print(f"  WARNING: {path} not found, skipping.")
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def hit_rate(predicted: list[str], gold: list[str]) -> float:
    """Paper-level hit rate: fraction of gold papers found in predicted."""
    if not gold:
        return 1.0
    gold_set = set(gold)
    return sum(1 for p in gold_set if p in predicted) / len(gold_set)


def run_single_turn(bot, data: list[dict], session_prefix: str = "eval-st", records=None) -> float:
    """Run single-turn questions, return mean hit-rate."""
    if not data:
        return 0.0
    scores = []
    for item in data:
        qid = item["id"]
        try:
            result = bot.chat(f"{session_prefix}-{qid}", "eval_user", item["question"])
            if records is not None:
                records.append({"id": qid, "question": item["question"], **result,
                                "memory_audit": bot.last_memory_audit,
                                "retrieval_audit": bot.last_retrieval_audit})
            citations = result.get("citations", [])
            hr = hit_rate(citations, item.get("gold_paper_ids", []))
            scores.append(hr)
            gold = item.get('gold_paper_ids', [])
            status = "✓" if hr == 1.0 else f"partial ({hr:.0%})" if hr > 0 else "✗"
            print(f"  {qid}: {status}  cited={citations}  gold={gold}")
        except Exception as exc:
            scores.append(0.0)
            if records is not None:
                records.append({"id": qid, "question": item["question"], "error": f"{type(exc).__name__}: {exc}",
                                "memory_audit": bot.last_memory_audit,
                                "retrieval_audit": bot.last_retrieval_audit})
            print(f"  {qid}: ERROR — {type(exc).__name__}: {exc}")
    mean = sum(scores) / len(scores) if scores else 0.0
    return mean


def run_multi_turn(bot, data: list[dict], session_prefix: str = "eval-mt", records=None) -> float:
    """Run multi-turn dialogues, return mean hit-rate on last turn."""
    if not data:
        return 0.0
    scores = []
    for item in data:
        qid = item["id"]
        turns = []
        current_question = None
        try:
            result = None
            for turn in item["turns"]:
                current_question = turn["content"]
                result = bot.chat(
                    f"{session_prefix}-{qid}", "eval_user", turn["content"]
                )
                turns.append({"question": turn["content"], **result,
                              "memory_audit": bot.last_memory_audit,
                              "retrieval_audit": bot.last_retrieval_audit})
            citations = result.get("citations", []) if result else []
            # Gold papers come from the last turn (per-turn schema)
            last_gold = (
                item["turns"][-1].get("gold_paper_ids", []) if item["turns"] else []
            )
            hr = hit_rate(citations, last_gold)
            scores.append(hr)
            gold = last_gold
            status = "✓" if hr == 1.0 else f"partial ({hr:.0%})" if hr > 0 else "✗"
            print(f"  {qid}: {status}  cited={citations}  gold={gold}")
        except Exception as exc:
            scores.append(0.0)
            turns.append({"question": current_question, "error": f"{type(exc).__name__}: {exc}",
                          "memory_audit": bot.last_memory_audit,
                          "retrieval_audit": bot.last_retrieval_audit})
            print(f"  {qid}: ERROR — {type(exc).__name__}: {exc}")
        if records is not None:
            records.append({"id": qid, "turns": turns})
    return sum(scores) / len(scores) if scores else 0.0


def run_memory_probes(bot, data: list[dict], records=None) -> tuple[int, int]:
    """Run memory probes. Returns (passed, total)."""
    if not data:
        return 0, 0
    passed = 0
    total = 0
    for item in data:
        pid = item["id"]
        probe_type = item.get("type", "positive")
        total += 1
        record = {"id": pid, "type": probe_type, "turns": [], "passed": False}

        def probe_turn(session, content, phase):
            saved = {"phase": phase, "question": content}
            try:
                result = bot.chat(session["session_id"], session["user_id"], content)
                saved.update(result)
                return result
            except Exception as exc:
                saved["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                saved.update(memory=bot.get_memory(session["user_id"]),
                             extraction_error=bot.last_memory_error,
                             memory_audit=bot.last_memory_audit,
                             retrieval_audit=bot.last_retrieval_audit)
                record["turns"].append(saved)

        try:
            plant = item["plant_session"]
            test = item["test_session"]
            expected = item.get("expected_fact", "")

            # 1. Reset memory
            bot.reset_memory(plant["user_id"])

            # 2. Plant facts in session 1
            for turn in plant.get("turns", []):
                probe_turn(plant, turn["content"], "plant")

            # 3. Inspect store
            memory = bot.get_memory(plant["user_id"])
            record["planted_memory"] = memory
            memory_text = " ".join(str(m) for m in memory).lower()

            # 4. Test in session 2
            test_turns = test.get("turns", [])
            answer = ""
            for t in test_turns:
                result = probe_turn(test, t["content"], "test")
                answer = result.get("answer", "")
            answer = answer.lower()

            if probe_type == "positive":
                in_store = expected.lower() in memory_text
                in_output = expected.lower() in answer
                ok = in_store and in_output
                detail = f"store={'✓' if in_store else '✗'} output={'✓' if in_output else '✗'}"
            else:  # negative
                not_in_store = expected.lower() not in memory_text
                not_in_output = expected.lower() not in answer
                ok = not_in_store and not_in_output
                detail = f"store={'✓' if not_in_store else '✗'} output={'✓' if not_in_output else '✗'}"

            if ok:
                passed += 1
            record["passed"] = ok
            print(f"  {pid} ({probe_type}): {'PASS' if ok else 'FAIL'} — {detail}")

        except NotImplementedError:
            record["error"] = "NotImplementedError"
            print(f"  {pid} ({probe_type}): SKIP — not yet implemented")
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  {pid} ({probe_type}): ERROR — {type(exc).__name__}: {exc}")
        if records is not None:
            records.append(record)

    return passed, total


def run_preflight(bot) -> bool:
    """Quick structural checks (replaces the old Gradescope Tier-1 gate)."""
    print("=" * 60)
    print("PREFLIGHT — structural checks")
    print("-" * 60)
    ok = True

    # T1-2: chat() shape
    try:
        result = bot.chat("preflight-s", "preflight-u", "test")
        if not isinstance(result, dict):
            print(
                f"  chat() shape:    FAIL — returned {type(result).__name__}, expected dict"
            )
            ok = False
        elif "answer" not in result or "citations" not in result:
            print(f"  chat() shape:    FAIL — missing keys. Got: {list(result.keys())}")
            ok = False
        elif not isinstance(result["answer"], str):
            print(
                f"  chat() shape:    FAIL — answer is {type(result['answer']).__name__}, expected str"
            )
            ok = False
        elif not isinstance(result["citations"], list):
            print(
                f"  chat() shape:    FAIL — citations is {type(result['citations']).__name__}, expected list"
            )
            ok = False
        else:
            print("  chat() shape:    ✓  {answer: str, citations: list}")
    except TimeoutError:
        print("  chat() shape:    ✓  (TimeoutError — acceptable)")
    except Exception as exc:
        print(f"  chat() shape:    FAIL — {type(exc).__name__}: {exc}")
        ok = False

    # T1-3: reset_memory
    try:
        bot.reset_memory("preflight-u")
        print("  reset_memory():  ✓")
    except Exception as exc:
        print(f"  reset_memory():  FAIL — {type(exc).__name__}: {exc}")
        ok = False

    # T1-5: get_memory
    try:
        mem = bot.get_memory("preflight-u")
        if not isinstance(mem, list):
            print(
                f"  get_memory():    FAIL — returned {type(mem).__name__}, expected list"
            )
            ok = False
        elif any(not isinstance(m, str) for m in mem):
            print("  get_memory():    FAIL — list contains non-str items")
            ok = False
        else:
            print(f"  get_memory():    ✓  list[str] ({len(mem)} items)")
    except Exception as exc:
        print(f"  get_memory():    FAIL — {type(exc).__name__}: {exc}")
        ok = False

    if ok:
        print("  All preflight checks passed.")
    else:
        print("  ⚠ Some checks failed — fix these before submitting.")
    print()
    return ok


def main():
    parser = argparse.ArgumentParser(description="A3 dev-set evaluation")
    parser.add_argument(
        "--mock", action="store_true", help="Use the bundled mock endpoint"
    )
    parser.add_argument("--endpoint", type=str, default=None, help="vLLM endpoint URL")
    parser.add_argument("--is-local", "--is_local", action="store_true", help="Test with a cached Hugging Face model directly (not for submission)")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Answer token limit (256 without memory, 512 with memory)")
    parser.add_argument("--memory-mode", choices=["none", "extracted"], default="extracted")
    parser.add_argument("--memory-prompt", choices=["zero_shot", "few_shot"], default="few_shot", help="Memory extraction prompt variant")
    parser.add_argument("--memory-answer-prompt", choices=["relevant", "profile", "complete"], default="complete")
    parser.add_argument("--extraction-max-tokens", type=int, default=512)
    parser.add_argument("--model", type=str, default="mock-model", help="Model name")
    parser.add_argument(
        "--corpus",
        type=str,
        default=str(SCRIPT_DIR / "corpus"),
        help="Path to corpus directory",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--baseline", action="store_true", help="Select the BM25 baseline (the default)")
    parser.add_argument("--top-k", type=int, default=8, help="Number of chunks to retrieve")
    parser.add_argument("--answer-prompt", choices=["baseline", "grounded", "teammate"], default="grounded", help="Answer evidence policy and passage formatting")
    parser.add_argument("--answer-style", choices=["default", "concise"], default="default")
    parser.add_argument("--local-reasoning-effort", choices=["low", "medium", "high"], default="low", help="Temporary local gpt-oss chat-template setting")
    parser.add_argument("--retrieval-context", choices=["current", "rewrite", "carry_forward"], default="rewrite")
    parser.add_argument("--retrieval-history-limit", type=int, default=4, help="Previous user turns or raw retrieval lists available to retrieval")
    parser.add_argument("--rewrite-model", help="Defaults to the answer model; does not change memory extraction")
    parser.add_argument("--rewrite-prompt", choices=["standalone", "bm25", "bm25_conservative", "contextual", "contextual_focused", "context_terms"], default="context_terms")
    parser.add_argument("--max-chunks-per-paper", type=int, default=2, help="Strict cap; 0 disables; may return fewer than top-k chunks")
    parser.add_argument("--context-max-terms", type=int, default=8)
    parser.add_argument("--context-max-term-chars", type=int, default=120)
    parser.add_argument("--rewrite-history", choices=["full", "bounded", "users"], default="bounded", help="Contextual resolver history; focused defaults to bounded, original to full")
    parser.add_argument("--rewrite-assistant-chars", type=int, default=600, help="Assistant excerpt character budget per turn in bounded history")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-constant", type=float, default=60)
    parser.add_argument("--min-cosine-score", type=float, default=0.38, help="Minimum dense cosine score for post-retrieval chunk gating (0 disables)")
    parser.add_argument("--min-bm25-score", type=float, default=8.5, help="Minimum weighted BM25 score backstop for exact acronym/keyword matches")
    parser.add_argument("--embedding-model", help="Required for local dense/hybrid retrieval; graded endpoint ignores model selection")
    parser.add_argument("--embedding-endpoint", help="Defaults to the generation endpoint")
    parser.add_argument("--embedding-revision", help="Local model revision or cache version tag for a served model")
    parser.add_argument("--embedding-cache-dir", default=str(SCRIPT_DIR / "results/embedding-cache"))
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--embedding-max-length", type=int, default=384, help="Local embedding token limit; also part of cache identity")
    parser.add_argument("--embedding-device", default="cpu", help="Local embedding device, e.g. cpu or cuda")
    parser.add_argument("--rewrite-endpoint", help="Optional separate endpoint serving the rewrite model")
    parser.add_argument("--rewrite-max-tokens", type=int, default=128)
    parser.add_argument("--carry-decay", type=float, default=0.8, help="Weight multiplier per older retrieval turn")
    parser.add_argument("--history-limit", type=int, default=4, help="Number of previous turns to include")
    parser.add_argument("--timeout", type=float, default=30, help="Endpoint timeout in seconds")
    parser.add_argument("--temperature", type=float, default=0.0, help="Generation temperature")
    parser.add_argument("--output", type=Path, help="Write configuration and results as JSON, replacing an existing file")
    parser.add_argument("--fail-on-errors", action="store_true", help="Save results then exit nonzero if preflight or any evaluation turn fails with an exception")
    args = parser.parse_args()
    if args.is_local and args.retriever != "bm25" and not args.embedding_model:
        parser.error("--embedding-model is required for local dense/hybrid retrieval")
    if args.is_local and (args.mock or args.endpoint):
        parser.error("--is-local cannot be combined with --mock or --endpoint")
    if args.is_local and args.model == "mock-model":
        parser.error("--is-local requires --model with a cached Hugging Face model ID")
    if args.max_new_tokens is None:
        args.max_new_tokens = 512 if args.memory_mode == "extracted" else 256
    if min(args.max_new_tokens, args.extraction_max_tokens) < 1:
        parser.error("Token limits must be positive")

    # Resolve endpoint
    server = None
    if args.is_local:
        endpoint = None
    elif args.mock:
        sys.path.insert(0, str(SCRIPT_DIR))
        from mock_endpoint import start_mock_endpoint

        endpoint, server = start_mock_endpoint()
        print(f"Mock endpoint started at {endpoint}\n")
    elif args.endpoint:
        endpoint = args.endpoint
    else:
        print("ERROR: specify --is-local, --mock, or --endpoint <url>", file=sys.stderr)
        sys.exit(1)

    config = {
        "endpoint": endpoint,
        "model": args.model,
        "corpus_path": args.corpus,
        "temperature": args.temperature,
        "seed": args.seed,
        "mode": "baseline",
        "top_k": args.top_k,
        "answer_prompt": args.answer_prompt,
        "answer_style": args.answer_style,
        "local_reasoning_effort": args.local_reasoning_effort,
        "retrieval_context": args.retrieval_context,
        "retrieval_history_limit": args.retrieval_history_limit,
        "rewrite_model": args.rewrite_model or args.model,
        "rewrite_prompt": args.rewrite_prompt,
        "max_chunks_per_paper": args.max_chunks_per_paper,
        "context_max_terms": args.context_max_terms,
        "context_max_term_chars": args.context_max_term_chars,
        "rewrite_history": args.rewrite_history,
        "rewrite_assistant_chars": args.rewrite_assistant_chars,
        "retriever": args.retriever,
        "candidate_k": args.candidate_k,
        "rrf_constant": args.rrf_constant,
        "min_cosine_score": args.min_cosine_score,
        "min_bm25_score": args.min_bm25_score,
        "embedding_model": args.embedding_model,
        "embedding_endpoint": args.embedding_endpoint,
        "embedding_revision": args.embedding_revision,
        "embedding_cache_dir": args.embedding_cache_dir,
        "embedding_batch_size": args.embedding_batch_size,
        "embedding_max_length": args.embedding_max_length,
        "embedding_device": args.embedding_device,
        "rewrite_endpoint": args.rewrite_endpoint,
        "rewrite_max_tokens": args.rewrite_max_tokens,
        "carry_decay": args.carry_decay,
        "history_limit": args.history_limit,
        "timeout": args.timeout,
        "is_local": args.is_local,
        "max_new_tokens": args.max_new_tokens,
        "memory_mode": args.memory_mode,
        "memory_prompt": args.memory_prompt,
        "memory_answer_prompt": args.memory_answer_prompt,
        "extraction_max_tokens": args.extraction_max_tokens,
    }

    # Import and instantiate
    sys.path.insert(0, str(SCRIPT_DIR))
    try:
        from ta_bot import TABot

        bot = TABot(config)
    except NotImplementedError:
        print("TABot.__init__ raises NotImplementedError — implement the stub first.")
        sys.exit(1)

    # Preflight checks
    preflight_ok = run_preflight(bot)

    # Load dev data
    st_data = load_jsonl(DEV_DIR / "single_turn.jsonl")
    mt_data = load_jsonl(DEV_DIR / "multi_turn.jsonl")
    mp_data = load_jsonl(DEV_DIR / "memory_probes.jsonl")

    # Run
    print("=" * 60)
    print("SINGLE-TURN RETRIEVAL")
    print("-" * 60)
    single_records = []
    st_hr = run_single_turn(bot, st_data, records=single_records)

    print()
    print("=" * 60)
    print("MULTI-TURN RETRIEVAL")
    print("-" * 60)
    multi_records = []
    mt_hr = run_multi_turn(bot, mt_data, records=multi_records)

    print()
    print("=" * 60)
    print("MEMORY PROBES")
    print("-" * 60)
    memory_records = []
    mp_passed, mp_total = run_memory_probes(bot, mp_data, records=memory_records)

    # Summary
    print()
    print("=" * 60)
    print("SUMMARY (dev set — not your final grade)")
    print("-" * 60)
    print(f"  Single-turn hit-rate:  {st_hr:.1%}  ({len(st_data)} questions)")
    print(f"  Multi-turn hit-rate:   {mt_hr:.1%}  ({len(mt_data)} dialogues)")
    print(f"  Memory probes:         {mp_passed}/{mp_total} passed")
    print()
    print("Note: This uses dev data only. Your grade comes from")
    print("the hidden set on PACE-ICE with the Llama Judge.")
    print("=" * 60)

    if args.output:
        results = {"config": config, "mock": args.mock, "metrics": {
            "single_turn_hit_rate": st_hr, "single_turn_count": len(st_data),
            "multi_turn_hit_rate": mt_hr, "multi_turn_count": len(mt_data),
            "memory_passed": mp_passed, "memory_total": mp_total,
        }, "single_turn_results": single_records, "multi_turn_results": multi_records,
        "memory_probe_results": memory_records}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        print(f"Saved results: {args.output}", flush=True)

    if server:
        from mock_endpoint import stop_mock_endpoint

        stop_mock_endpoint(server)

    if args.fail_on_errors:
        errors = any("error" in r for r in single_records)
        errors |= any("error" in t for r in multi_records for t in r["turns"])
        errors |= any("error" in r or any("error" in t for t in r["turns"]) for r in memory_records)
        if not preflight_ok or errors:
            print("Stopping experiment sequence: evaluation errors detected; inspect saved results.", file=sys.stderr, flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
