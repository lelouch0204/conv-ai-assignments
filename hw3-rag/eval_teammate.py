"""Development-only evaluator for A3_update.zip; archive sources stay unchanged."""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import zipfile

from eval_dev import load_jsonl, run_single_turn, run_multi_turn, run_memory_probes, run_preflight


def instrument(bot, generate=None):
    """Record calls and state; optionally replace only the inference transport."""
    original_call, original_chat = bot._call_model, bot.chat
    calls = []

    def call(messages, max_tokens=512):
        record = {"messages": copy.deepcopy(messages), "max_tokens": max_tokens}
        calls.append(record)
        try:
            record["response"] = (generate or original_call)(messages, max_tokens)
            return record["response"]
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise

    def chat(session_id, user_id, message):
        calls.clear()
        before = copy.deepcopy(bot.memory.get(user_id, {}))
        history = copy.deepcopy(bot.history.get((user_id, session_id), []))
        try:
            return original_chat(session_id, user_id, message)
        finally:
            bot.last_memory_audit = {
                "memory_before": before, "memory_after": copy.deepcopy(bot.memory.get(user_id, {})),
                "error": bot.last_memory_error,
                "note": "State snapshots; archive does not expose rule/LLM operation audits."}
            bot.last_retrieval_audit = copy.deepcopy(bot.last_retrieval_audit)
            bot.last_retrieval_audit.update(model_calls=copy.deepcopy(calls), history_before=history)

    bot.last_memory_audit = None
    bot._call_model, bot.chat = call, chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expanded-dataset", type=Path, help="Run our expanded evaluation ZIP instead of public dev")
    parser.add_argument("--limit", type=int, help="Maximum cases per expanded group, for smoke checks")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--is-local", action="store_true")
    mode.add_argument("--endpoint")
    mode.add_argument("--mock", action="store_true")
    parser.add_argument("--retrieval-context", choices=["history", "current", "rewrite"], default="history")
    parser.add_argument("--memory-mode", choices=["hybrid", "rules", "none"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5, choices=range(1, 11))
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    if args.limit is not None and (not args.expanded_dataset or args.limit < 1):
        parser.error("--limit requires --expanded-dataset and a positive value")
    root = Path(__file__).resolve().parent
    server = bot = None
    endpoint = args.endpoint or "http://unused-local-transport"
    if args.mock:
        from mock_endpoint import start_mock_endpoint
        endpoint, server = start_mock_endpoint()
    config = dict(endpoint=endpoint, model=args.model, temperature=args.temperature,
                  seed=args.seed, top_k=args.top_k, max_tokens=args.max_new_tokens,
                  timeout=args.timeout, memory_mode=args.memory_mode,
                  retrieval_context=args.retrieval_context)
    report = {"implementation": "A3_update.zip", "archive": str(args.archive),
              "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
              "config": {**config, "is_local": args.is_local}, "mock": args.mock,
              "metrics": {}, "single_turn_results": [], "multi_turn_results": [], "memory_probe_results": []}
    try:
        with tempfile.TemporaryDirectory(prefix="teammate-eval-") as directory:
            target = Path(directory)
            # Extract only named inputs, never execute setup scripts or use extractall.
            with zipfile.ZipFile(args.archive) as archive:
                for name in ["ta_bot.py", "memory_policy.py", "prompts.py", "corpus/corpus.db"]:
                    path = target / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(archive.read(name))
                for name in ["ta_bot.py", "memory_policy.py", "prompts.py", "corpus/corpus.db"]:
                    report.setdefault("source_hashes", {})[name] = hashlib.sha256(archive.read(name)).hexdigest()
            # The runner is a separate process; isolate imports from our own bot.
            sys.path.insert(0, str(target))
            spec = importlib.util.spec_from_file_location("teammate_bot", target / "ta_bot.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            config["corpus_path"] = str(target / "corpus")
            bot = module.TABot(config)
            generate = None
            if args.is_local:
                import torch
                from transformers import AutoTokenizer, AutoModelForCausalLM
                if not torch.cuda.is_available():
                    raise RuntimeError("Local evaluation requires an allocated GPU")
                tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                            torch_dtype="auto").to("cuda").eval()
                torch.manual_seed(args.seed)

                def generate(messages, max_tokens):
                    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                           return_dict=True, return_tensors="pt").to(model.device)
                    options = {"max_new_tokens": max_tokens, "do_sample": args.temperature > 0}
                    if args.temperature > 0:
                        options["temperature"] = args.temperature
                    with torch.inference_mode():
                        output = model.generate(**inputs, **options)
                    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            instrument(bot, generate)
            report["preflight_passed"] = run_preflight(bot)
            if not report["preflight_passed"]:
                raise RuntimeError("Preflight failed")
            if args.expanded_dataset:
                from eval_expanded import load_groups, run_groups
                groups = load_groups(args.expanded_dataset, config["corpus_path"])
                if args.limit:
                    groups = [(label, kind, items[:args.limit]) for label, kind, items in groups]
                report.update(dataset=str(args.expanded_dataset),
                              dataset_sha256=hashlib.sha256(args.expanded_dataset.read_bytes()).hexdigest(),
                              groups={}, scope="all")
                # Compatibility state for the shared evaluator's case isolation.
                bot.retrieval_sessions = {}
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.with_suffix(".log").open("w", encoding="utf-8") as log:
                    success = run_groups(bot, groups, report, args.output, log)
                report["metrics"] = {label: group["summary"] for label, group in report["groups"].items()}
                if not success:
                    raise RuntimeError("Expanded evaluation encountered a runtime error; diagnostics saved")
            dev_groups = [] if args.expanded_dataset else [
                ("single_turn", run_single_turn), ("multi_turn", run_multi_turn), ("memory_probe", run_memory_probes)]
            for kind, evaluate in dev_groups:
                filename = "memory_probes" if kind == "memory_probe" else kind
                data = load_jsonl(root / "dev_eval" / (filename + ".jsonl"))
                print(f"\n{filename.upper()}", flush=True)
                score = evaluate(bot, data, records=report[kind + "_results"])
                if kind == "memory_probe":
                    report["metrics"].update(memory_passed=score[0], memory_total=score[1])
                else:
                    report["metrics"].update({kind + "_hit_rate": score, kind + "_count": len(data)})
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(f"Saved {args.output}", flush=True)
                if any("error" in turn for record in report[kind + "_results"]
                       for turn in record.get("turns", [record])):
                    raise RuntimeError(f"Runtime errors in {filename}; stopping after saving diagnostics")
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if bot is not None:
            bot.db.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("\nSUMMARY (model-cited paper hit-rate; not answer quality)")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved {args.output}")
    errors = [t for group in ["single_turn_results", "multi_turn_results", "memory_probe_results"]
              for record in report[group] for t in record.get("turns", [record]) if "error" in t]
    if report.get("error") or errors:
        print(report.get("error") or f"{len(errors)} turn errors")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
