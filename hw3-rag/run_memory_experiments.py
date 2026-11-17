"""Compare recall instructions on the public probes, loading the model once."""
import argparse
import json
from pathlib import Path

from eval_dev import DEV_DIR, load_jsonl, run_memory_probes
from ta_bot import TABot, MEMORY_ANSWER_PROMPTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--is-local", action="store_true")
    backend.add_argument("--mock", action="store_true")
    backend.add_argument("--endpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", default=str(Path(__file__).resolve().parent / "corpus"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--extraction-max-tokens", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--history-limit", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-prompt", choices=["zero_shot", "few_shot"], default="few_shot")
    parser.add_argument("--variants", nargs="+", choices=list(MEMORY_ANSWER_PROMPTS), default=list(MEMORY_ANSWER_PROMPTS))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    server = None
    endpoint = args.endpoint
    if args.mock:
        from mock_endpoint import start_mock_endpoint
        endpoint, server = start_mock_endpoint()
    config = {"endpoint": endpoint, "model": args.model, "corpus_path": args.corpus,
              "temperature": 0.0, "seed": args.seed, "is_local": args.is_local,
              "memory_mode": "extracted", "memory_prompt": args.memory_prompt,
              "max_new_tokens": args.max_new_tokens, "extraction_max_tokens": args.extraction_max_tokens,
              "top_k": args.top_k, "history_limit": args.history_limit, "timeout": args.timeout}
    summary = []
    try:
        bot = TABot(config)
        data = load_jsonl(DEV_DIR / "memory_probes.jsonl")
        for variant in args.variants:
            print(f"\nRecall prompt: {variant}", flush=True)
            bot.history.clear()
            bot.memory.clear()
            bot.next_fact_id = 1
            bot.memory_answer_prompt = variant
            bot.config["memory_answer_prompt"] = variant
            if args.is_local:
                import torch
                torch.manual_seed(args.seed)
            records = []
            passed, total = run_memory_probes(bot, data, records=records)
            result = {"config": dict(bot.config), "mock": args.mock,
                      "answer_memory_instruction": MEMORY_ANSWER_PROMPTS[variant],
                      "metrics": {"memory_passed": passed, "memory_total": total},
                      "memory_probe_results": records}
            path = args.output_dir / f"{variant}.json"
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            summary.append({"variant": variant, "passed": passed, "total": total,
                            "result": str(path)})
            print(f"Saved {path}: {passed}/{total}", flush=True)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("\nThese are public development probes, not held-out generalization results.", flush=True)
    finally:
        if server:
            from mock_endpoint import stop_mock_endpoint
            stop_mock_endpoint(server)


if __name__ == "__main__":
    main()
