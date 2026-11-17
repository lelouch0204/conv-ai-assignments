"""Validate trace.jsonl, print p50/p95 waterfall stats, and optionally plot the stacked waterfall."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from voice_kit import (
    read_trace,
    record_problems,
    summarize_stages,
    summarize_time_to_first_audio,
)


def plot_waterfall(stages: dict[str, dict[str, float]], output_path: Path) -> None:
    """Render a stacked median waterfall bar chart with values labeled on every bar."""
    import matplotlib.pyplot as plt

    ordered = [
        ("asr", "ASR (asr_final - end_of_user_speech)"),
        ("llm_start", "LLM start (llm_first_token - asr_final)"),
        ("speech_start", "Speech start (tts_first_audio - llm_first_token)"),
    ]

    fig, ax = plt.subplots(figsize=(8, 3.4))
    left = 0.0
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    for (key, label), color in zip(ordered, colors):
        val = stages[key]["p50_milliseconds"]
        ax.barh(["Median (p50) TTFA"], [val], left=left, label=label, color=color, height=0.45)
        ax.text(
            left + val / 2.0,
            0,
            f"{val:.0f} ms",
            va="center",
            ha="center",
            color="white",
            fontweight="bold",
            fontsize=10,
        )
        left += val

    ttfa_p50 = stages["time_to_first_audio"]["p50_milliseconds"]
    ax.axvline(1500, color="red", linestyle="--", linewidth=1, label="1500 ms target")
    ax.axvline(800, color="green", linestyle=":", linewidth=1, label="800 ms bonus")
    ax.set_xlabel("Milliseconds from end_of_user_speech")
    ax.set_title(f"Voice Agent Latency Waterfall (p50 TTFA = {ttfa_p50:.1f} ms)")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and summarize trace.jsonl.")
    parser.add_argument("--trace", type=Path, required=True, help="Path to trace.jsonl")
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Optional output PNG path for the stacked median waterfall figure.",
    )
    args = parser.parse_args(argv)

    records = read_trace(args.trace)
    total = len(records)
    bad = 0
    for record in records:
        problems = record_problems(record)
        if problems:
            bad += 1
            for problem in problems:
                print(f"{record.get('turn_id', '?')}: {problem}", file=sys.stderr)

    valid_records = [r for r in records if not record_problems(r)]
    print(f"Turns counted: {len(valid_records)} of {total}")
    if not valid_records:
        return 1

    ttfa = summarize_time_to_first_audio(valid_records)
    stages = summarize_stages(valid_records)

    print("\n| Stage | p50 (ms) | p95 (ms) |")
    print("|---|---|---|")
    print(f"| **TTFA, all turns** | {ttfa['p50_milliseconds']:.1f} | {ttfa['p95_milliseconds']:.1f} |")
    for key, title in (
        ("asr", "ASR: `asr_final` minus `end_of_user_speech`"),
        ("llm_start", "LLM start: `llm_first_token` minus `asr_final`"),
        ("speech_start", "Speech start: `tts_first_audio` minus `llm_first_token`"),
        ("llm_remaining", "Not on TTFA path: `llm_complete` minus `llm_first_token`"),
    ):
        print(
            f"| {title} | {stages[key]['p50_milliseconds']:.1f} | {stages[key]['p95_milliseconds']:.1f} |"
        )

    if args.plot is not None:
        plot_waterfall(stages, args.plot)
        print(f"\nSaved waterfall figure to {args.plot}")

    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
