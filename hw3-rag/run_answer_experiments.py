"""Prepare a fixed question manifest, or run one bounded answer-quality variant."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path

from eval_dev import load_jsonl, run_preflight
from eval_expanded import load_groups, run_groups, has_error
from ta_bot import TABot

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "concise": {"answer_style": "concise"},
    "cap2": {"max_chunks_per_paper": 2},
    "control": {},
    "20b": {"model": "openai/gpt-oss-20b", "max_new_tokens": 4096,
            "extraction_max_tokens": 4096, "local_reasoning_effort": "low"},
}


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if not isinstance(saved.get("config"), dict) or not isinstance(saved.get("groups"), list):
            raise ValueError(f"Invalid existing manifest: {path}")
        print(f"Reusing frozen manifest: {path}", flush=True)
        return
    config = dict(model="meta-llama/Llama-3.1-8B-Instruct", endpoint=None,
                  corpus_path=str(ROOT / "corpus"), temperature=0, seed=42,
                  mode="baseline", retriever="hybrid", top_k=10, candidate_k=20,
                  rrf_constant=60, max_chunks_per_paper=1, retrieval_context="rewrite",
                  retrieval_history_limit=4, history_limit=4,
                  rewrite_model="meta-llama/Llama-3.2-3B-Instruct",
                  rewrite_prompt="context_terms", rewrite_history="bounded",
                  rewrite_assistant_chars=600, rewrite_max_tokens=128,
                  embedding_model="sentence-transformers/all-mpnet-base-v2",
                  embedding_device="cuda", embedding_cache_dir=str(ROOT / "results/embedding-cache"),
                  memory_mode="extracted", memory_prompt="few_shot", memory_answer_prompt="complete",
                  answer_prompt="baseline", answer_style="default",
                  max_new_tokens=512, extraction_max_tokens=512, timeout=30)
    groups = [("dev_" + kind, kind, load_jsonl(ROOT / "dev_eval" / f"{kind}.jsonl"))
              for kind in ("single_turn", "multi_turn", "memory_probes")]
    dataset = ROOT / "ta_bot_evaluation_set_expanded.zip"
    # Fixed file order, selected before observing any experimental outputs.
    groups += [(label, kind, items[:2]) for label, kind, items in load_groups(dataset, config["corpus_path"])]
    manifest = {"config": config, "groups": groups,
                "expanded_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
                "selection": "All public dev cases; first two cases of each expanded group in file order"}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen {sum(len(g[2]) for g in groups)} cases in {path}", flush=True)


def completed_run(path, manifest, digest, variant, config, mock):
    """Skip only matching, complete, error-free results; low scores are complete."""
    if not path.exists():
        return False
    try:
        report = json.loads(path.read_text())
        if (report.get("error") or report.get("manifest_sha256") != digest
                or report.get("variant") != variant or report.get("mock") != mock):
            return False
        saved_config = dict(report.get("config", {}))
        expected_config = dict(config)
        if mock:
            for key in ("endpoint", "model", "rewrite_model"):
                saved_config.pop(key, None)
                expected_config.pop(key, None)
        if saved_config != expected_config:
            return False
        for label, kind, items in manifest["groups"]:
            group = report.get("groups", {}).get(label, {})
            records = group.get("results", [])
            if (group.get("kind") != kind or not group.get("summary")
                    or [r["id"] for r in records] != [item["id"] for item in items]
                    or any(has_error(r) for r in records)):
                return False
        return True
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--mock", action="store_true", help="Plumbing checks only; no real answer quality")
    parser.add_argument("--resume", action="store_true", help="Skip completed matching variants; retry incomplete or failed variants")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.output_dir)
        return
    if not args.variant:
        parser.error("Specify --prepare or --variant")
    raw = (args.output_dir / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    config = {**manifest["config"], **VARIANTS[args.variant], "is_local": not args.mock}
    if args.variant == "20b":
        config["local_generation_debug_dir"] = str(args.output_dir / "20b-diagnostics")
    output = args.output_dir / f"{args.variant}.json"
    log_path = output.with_suffix(".log")
    report = {"config": config, "mock": args.mock, "groups": {},
              "manifest_sha256": hashlib.sha256(raw).hexdigest(), "variant": args.variant}
    if args.resume and completed_run(output, manifest, report["manifest_sha256"], args.variant, config, args.mock):
        print(f"Skipping completed {args.variant}: {output}", flush=True)
        return
    bot = server = None
    ok = False
    print(f"Starting {args.variant}; details: {log_path}", flush=True)
    try:
        if args.mock:
            from mock_endpoint import start_mock_endpoint
            config["endpoint"], server = start_mock_endpoint()
            config.update(model="mock-model", rewrite_model="mock-model")
        bot = TABot(config)
        with log_path.open("w") as log:
            # The 20B path must produce a terminated final channel, including
            # valid extraction JSON, before spending time on the full run.
            if args.variant == "20b" and not args.mock:
                report["compatibility_stage"] = "answer generation"
                bot._generate([{"role": "user", "content": "Reply briefly: what is two plus two?"}])
                report["compatibility_stage"] = "memory extraction"
                bot._extract_memory("compatibility", "My preferred name is Alex.")
                if bot.last_memory_error:
                    raise RuntimeError(f"20B extraction compatibility check: {bot.last_memory_error}")
                report["compatibility_check"] = "complete final answer and valid memory JSON"
            with contextlib.redirect_stdout(log):
                preflight = run_preflight(bot)
            if not preflight:
                raise RuntimeError("Structural preflight failed; see log")
            ok = run_groups(bot, manifest["groups"], report, output, log)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], flush=True)
    finally:
        if bot is not None:
            bot.index.close()
        if server is not None:
            server.shutdown()
            server.server_close()
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Saved {output}", flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
