"""Validate trace.jsonl, print p50/p95 waterfall stats, and render publication-grade waterfall figures."""

from __future__ import annotations

import argparse
import html
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from voice_kit import (
    read_trace,
    record_problems,
    summarize_stages,
    summarize_time_to_first_audio,
)

# Colorblind-safe Okabe-Ito palette
COLOR_ASR = "#0072B2"
COLOR_LLM_START = "#E69F00"
COLOR_SPEECH_START = "#009E73"
COLOR_LLM_REMAINING = "#7F8C8D"
COLOR_TTFA = "#2C3E50"


@dataclass(frozen=True)
class WaterfallData:
    label: str
    valid_count: int
    total_count: int
    ttfa_p50: float
    ttfa_p95: float
    asr_p50: float
    asr_p95: float
    llm_start_p50: float
    llm_start_p95: float
    speech_start_p50: float
    speech_start_p95: float
    llm_rem_p50: float
    llm_rem_p95: float


def load_waterfall_data(trace_path: Path, label: str = "") -> tuple[WaterfallData | None, list[str]]:
    """Read and validate trace.jsonl, returning WaterfallData and any problem lines."""
    records = read_trace(trace_path)
    problem_lines: list[str] = []
    valid_records: list[dict] = []

    for record in records:
        problems = record_problems(record)
        if problems:
            for problem in problems:
                problem_lines.append(f"{record.get('turn_id', '?')}: {problem}")
        else:
            valid_records.append(record)

    if not valid_records:
        return None, problem_lines

    ttfa = summarize_time_to_first_audio(valid_records)
    stages = summarize_stages(valid_records)

    data = WaterfallData(
        label=label or str(trace_path),
        valid_count=len(valid_records),
        total_count=len(records),
        ttfa_p50=ttfa["p50_milliseconds"],
        ttfa_p95=ttfa["p95_milliseconds"],
        asr_p50=stages["asr"]["p50_milliseconds"],
        asr_p95=stages["asr"]["p95_milliseconds"],
        llm_start_p50=stages["llm_start"]["p50_milliseconds"],
        llm_start_p95=stages["llm_start"]["p95_milliseconds"],
        speech_start_p50=stages["speech_start"]["p50_milliseconds"],
        speech_start_p95=stages["speech_start"]["p95_milliseconds"],
        llm_rem_p50=stages["llm_remaining"]["p50_milliseconds"],
        llm_rem_p95=stages["llm_remaining"]["p95_milliseconds"],
    )
    return data, problem_lines


def _nice_axis_max(value: float) -> tuple[float, float]:
    """Return (axis_max, tick_step) for clean millisecond gridlines."""
    if value <= 0:
        return 100.0, 20.0
    raw_step = value / 5.0
    mag = 10 ** math.floor(math.log10(raw_step))
    for mult in (1, 2, 5, 10):
        step = mult * mag
        if value / step <= 6:
            axis_max = math.ceil(value * 1.22 / step) * step
            return float(axis_max), float(step)
    return float(value * 1.25), float(raw_step)


def _waterfall_bars(data: WaterfallData) -> list[tuple[str, float, float, str, bool]]:
    """Return (row_label, start_ms, dur_ms, color, is_hatched) for the 5-row Gantt waterfall."""
    t_asr_end = data.asr_p50
    t_llm_start_end = t_asr_end + data.llm_start_p50
    return [
        ("ASR (end_of_speech -> asr_final)", 0.0, data.asr_p50, COLOR_ASR, False),
        ("LLM start (asr_final -> llm_first_token)", t_asr_end, data.llm_start_p50, COLOR_LLM_START, False),
        ("Speech start (llm_first_token -> tts_first_audio)", t_llm_start_end, data.speech_start_p50, COLOR_SPEECH_START, False),
        ("LLM remaining (overlapped, off TTFA path)", t_llm_start_end, data.llm_rem_p50, COLOR_LLM_REMAINING, True),
        ("TTFA (p50, end_of_speech -> tts_first_audio)", 0.0, data.ttfa_p50, COLOR_TTFA, False),
    ]


def render_svg_waterfall(data: WaterfallData, output_path: Path, title: str | None = None) -> None:
    """Render a zero-dependency vector SVG staggered waterfall chart."""
    bars = _waterfall_bars(data)
    max_x_data = max(start + dur for _, start, dur, _, _ in bars)
    axis_max, tick_step = _nice_axis_max(max_x_data)

    width = 920
    margin_left = 305
    margin_right = 120
    margin_top = 74
    margin_bottom = 56
    plot_w = width - margin_left - margin_right
    row_h = 42
    row_gap = 10
    plot_h = len(bars) * row_h + (len(bars) - 1) * row_gap
    height = margin_top + plot_h + margin_bottom

    def x_px(ms: float) -> float:
        return margin_left + (ms / axis_max) * plot_w

    chart_title = title or "Voice Agent Latency Waterfall (Median / p50 Stages)"
    subtitle = (
        f"Turns counted: {data.valid_count} of {data.total_count}  |  "
        f"p50 TTFA: {data.ttfa_p50:.1f} ms  |  p95 TTFA: {data.ttfa_p95:.1f} ms"
    )

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Inter,Arial,sans-serif;">',
        "<defs>",
        '  <pattern id="hatch" width="8" height="8" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">',
        f'    <rect width="8" height="8" fill="{COLOR_LLM_REMAINING}" fill-opacity="0.35"/>',
        f'    <line x1="0" y1="0" x2="0" y2="8" stroke="{COLOR_LLM_REMAINING}" stroke-width="2.5"/>',
        "  </pattern>",
        "</defs>",
        f'<text x="{margin_left}" y="28" font-size="17" font-weight="700" fill="#111827">{html.escape(chart_title)}</text>',
        f'<text x="{margin_left}" y="49" font-size="12" fill="#4B5563">{html.escape(subtitle)}</text>',
    ]

    # Gridlines and x-axis ticks
    tick = 0.0
    while tick <= axis_max + 1e-6:
        tx = x_px(tick)
        lines.append(
            f'<line x1="{tx:.1f}" y1="{margin_top - 6}" x2="{tx:.1f}" y2="{margin_top + plot_h + 4}" '
            'stroke="#E5E7EB" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{tx:.1f}" y="{margin_top + plot_h + 20}" text-anchor="middle" '
            f'font-size="11" fill="#6B7280">{tick:.0f}</text>'
        )
        tick += tick_step

    # Reference marker at exact p50 TTFA
    ttfa_x = x_px(data.ttfa_p50)
    lines.append(
        f'<line x1="{ttfa_x:.1f}" y1="{margin_top - 6}" x2="{ttfa_x:.1f}" y2="{margin_top + plot_h}" '
        'stroke="#2C3E50" stroke-width="1.5" stroke-dasharray="4,3"/>'
    )

    # Optional 800 ms / 1500 ms markers if within axis
    for target_ms, target_label, target_col in (
        (800.0, "800 ms bonus", "#059669"),
        (1500.0, "1500 ms target", "#DC2626"),
    ):
        if target_ms <= axis_max:
            rx = x_px(target_ms)
            lines.append(
                f'<line x1="{rx:.1f}" y1="{margin_top - 6}" x2="{rx:.1f}" y2="{margin_top + plot_h}" '
                f'stroke="{target_col}" stroke-width="1.2" stroke-dasharray="3,3"/>'
            )
            lines.append(
                f'<text x="{rx + 4:.1f}" y="{margin_top + 10}" font-size="10" fill="{target_col}">{target_label}</text>'
            )

    # Bars and labels
    for idx, (row_label, start_ms, dur_ms, color, is_hatched) in enumerate(bars):
        y = margin_top + idx * (row_h + row_gap)
        bx = x_px(start_ms)
        bw = max(2.0, (dur_ms / axis_max) * plot_w)

        # Separator line above TTFA summary row
        if idx == len(bars) - 1:
            sep_y = y - row_gap / 2.0
            lines.append(
                f'<line x1="{margin_left}" y1="{sep_y:.1f}" x2="{width - margin_right}" y2="{sep_y:.1f}" '
                'stroke="#D1D5DB" stroke-width="1"/>'
            )

        # Y-axis label
        font_w = "700" if idx == len(bars) - 1 else "500"
        lines.append(
            f'<text x="{margin_left - 12}" y="{y + row_h / 2 + 4:.1f}" text-anchor="end" '
            f'font-size="12" font-weight="{font_w}" fill="#1F2937">{html.escape(row_label)}</text>'
        )

        # Bar rect
        fill_attr = "url(#hatch)" if is_hatched else color
        stroke_attr = f' stroke="{color}" stroke-width="1.5"' if is_hatched else ""
        lines.append(
            f'<rect x="{bx:.1f}" y="{y}" width="{bw:.1f}" height="{row_h}" rx="4" '
            f'fill="{fill_attr}"{stroke_attr}/>'
        )

        # Direct value + percentage label
        if is_hatched:
            val_text = f"{dur_ms:.1f} ms (off path)"
        elif idx == len(bars) - 1:
            val_text = f"{dur_ms:.1f} ms"
        else:
            pct = (dur_ms / data.ttfa_p50 * 100.0) if data.ttfa_p50 > 0 else 0.0
            val_text = f"{dur_ms:.1f} ms ({pct:.0f}%)"

        text_y = y + row_h / 2 + 4
        if bw >= 92 and not is_hatched:
            lines.append(
                f'<text x="{bx + bw / 2:.1f}" y="{text_y:.1f}" text-anchor="middle" '
                f'font-size="11.5" font-weight="700" fill="#FFFFFF">{html.escape(val_text)}</text>'
            )
        else:
            lines.append(
                f'<text x="{bx + bw + 8:.1f}" y="{text_y:.1f}" text-anchor="start" '
                f'font-size="11.5" font-weight="600" fill="#1F2937">{html.escape(val_text)}</text>'
            )

    # X-axis line & title
    axis_y = margin_top + plot_h
    lines.append(
        f'<line x1="{margin_left}" y1="{axis_y}" x2="{width - margin_right}" y2="{axis_y}" stroke="#9CA3AF" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        'font-size="12" font-weight="600" fill="#374151">Time from end_of_user_speech (ms)</text>'
    )
    lines.append("</svg>")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_svg_comparison(runs: list[WaterfallData], output_path: Path, title: str | None = None) -> None:
    """Render a zero-dependency SVG stacked bar comparison across multiple runs."""
    max_x_data = max(r.ttfa_p50 for r in runs)
    axis_max, tick_step = _nice_axis_max(max_x_data)

    width = 900
    margin_left = 260
    margin_right = 130
    margin_top = 86
    margin_bottom = 58
    plot_w = width - margin_left - margin_right
    row_h = 40
    row_gap = 16
    plot_h = len(runs) * row_h + (len(runs) - 1) * row_gap
    height = margin_top + plot_h + margin_bottom

    def x_px(ms: float) -> float:
        return margin_left + (ms / axis_max) * plot_w

    chart_title = title or "Latency Waterfall Comparison (Median / p50 Stage Breakdown)"
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:Inter,Arial,sans-serif;">',
        f'<text x="{margin_left}" y="28" font-size="17" font-weight="700" fill="#111827">{html.escape(chart_title)}</text>',
    ]

    # Legend
    legend_items = [
        ("ASR", COLOR_ASR),
        ("LLM start", COLOR_LLM_START),
        ("Speech start", COLOR_SPEECH_START),
    ]
    lx = margin_left
    for name, color in legend_items:
        lines.append(f'<rect x="{lx}" y="44" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 18}" y="54" font-size="11.5" fill="#374151">{html.escape(name)}</text>')
        lx += 110

    tick = 0.0
    while tick <= axis_max + 1e-6:
        tx = x_px(tick)
        lines.append(
            f'<line x1="{tx:.1f}" y1="{margin_top - 6}" x2="{tx:.1f}" y2="{margin_top + plot_h + 4}" '
            'stroke="#E5E7EB" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{tx:.1f}" y="{margin_top + plot_h + 20}" text-anchor="middle" '
            f'font-size="11" fill="#6B7280">{tick:.0f}</text>'
        )
        tick += tick_step

    for idx, run in enumerate(runs):
        y = margin_top + idx * (row_h + row_gap)
        lines.append(
            f'<text x="{margin_left - 12}" y="{y + row_h / 2 + 4:.1f}" text-anchor="end" '
            f'font-size="12" font-weight="600" fill="#1F2937">{html.escape(run.label)}</text>'
        )

        cursor_ms = 0.0
        for dur_ms, color in (
            (run.asr_p50, COLOR_ASR),
            (run.llm_start_p50, COLOR_LLM_START),
            (run.speech_start_p50, COLOR_SPEECH_START),
        ):
            bx = x_px(cursor_ms)
            bw = max(2.0, (dur_ms / axis_max) * plot_w)
            lines.append(f'<rect x="{bx:.1f}" y="{y}" width="{bw:.1f}" height="{row_h}" fill="{color}"/>')
            if bw >= 44:
                lines.append(
                    f'<text x="{bx + bw / 2:.1f}" y="{y + row_h / 2 + 4:.1f}" text-anchor="middle" '
                    f'font-size="10.5" font-weight="700" fill="#FFFFFF">{dur_ms:.0f}</text>'
                )
            cursor_ms += dur_ms

        end_x = x_px(cursor_ms)
        lines.append(
            f'<text x="{end_x + 8:.1f}" y="{y + row_h / 2 + 4:.1f}" font-size="11.5" '
            f'font-weight="700" fill="#111827">p50 TTFA: {run.ttfa_p50:.1f} ms</text>'
        )

    axis_y = margin_top + plot_h
    lines.append(
        f'<line x1="{margin_left}" y1="{axis_y}" x2="{width - margin_right}" y2="{axis_y}" stroke="#9CA3AF" stroke-width="1.2"/>'
    )
    lines.append(
        f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        'font-size="12" font-weight="600" fill="#374151">Median Stage Durations (ms)</text>'
    )
    lines.append("</svg>")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_matplotlib_waterfall(data: WaterfallData, output_path: Path, title: str | None = None) -> None:
    """Render a high-DPI PNG or vector PDF waterfall using matplotlib."""
    import matplotlib.pyplot as plt

    bars = _waterfall_bars(data)
    y_positions = list(range(len(bars) - 1, -1, -1))
    max_x = max(start + dur for _, start, dur, _, _ in bars)
    axis_max, _ = _nice_axis_max(max_x)

    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    for y, (_, start_ms, dur_ms, color, is_hatched) in zip(y_positions, bars):
        if is_hatched:
            ax.barh(
                y,
                dur_ms,
                left=start_ms,
                height=0.56,
                color="none",
                edgecolor=color,
                hatch="///",
                linewidth=1.4,
            )
            ax.text(
                start_ms + dur_ms + axis_max * 0.012,
                y,
                f"{dur_ms:.1f} ms (off path)",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#374151",
            )
        else:
            ax.barh(y, dur_ms, left=start_ms, height=0.56, color=color, edgecolor="none")
            pct = (dur_ms / data.ttfa_p50 * 100.0) if data.ttfa_p50 > 0 else 0.0
            label = f"{dur_ms:.1f} ms" if y == 0 else f"{dur_ms:.1f} ms ({pct:.0f}%)"
            if dur_ms / axis_max >= 0.16:
                ax.text(
                    start_ms + dur_ms / 2.0,
                    y,
                    label,
                    va="center",
                    ha="center",
                    fontsize=9,
                    fontweight="bold",
                    color="white",
                )
            else:
                ax.text(
                    start_ms + dur_ms + axis_max * 0.012,
                    y,
                    label,
                    va="center",
                    ha="left",
                    fontsize=9,
                    fontweight="bold",
                    color="#1F2937",
                )

    ax.axhline(0.5, color="#D1D5DB", linewidth=1.0)
    ax.axvline(data.ttfa_p50, color=COLOR_TTFA, linestyle="--", linewidth=1.2)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([b[0] for b in bars], fontsize=9.5)
    ax.set_xlim(0, axis_max)
    ax.set_xlabel("Time from end_of_user_speech (ms)", fontsize=10, fontweight="bold")
    ax.set_title(
        f"{title or 'Voice Agent Latency Waterfall (Median / p50 Stages)'}\n"
        f"Turns: {data.valid_count} of {data.total_count}  |  p50 TTFA: {data.ttfa_p50:.1f} ms  |  p95 TTFA: {data.ttfa_p95:.1f} ms",
        fontsize=11,
        fontweight="bold",
        loc="left",
    )
    ax.grid(axis="x", linestyle="-", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def print_markdown_table(data: WaterfallData) -> None:
    """Print the exact Markdown table expected by report_template.md."""
    print(f"Turns counted: {data.valid_count} of {data.total_count}\n")
    print("| Stage | p50 (ms) | p95 (ms) |")
    print("|---|---|---|")
    print(f"| **TTFA, all turns** | {data.ttfa_p50:.1f} | {data.ttfa_p95:.1f} |")
    print(f"| ASR: `asr_final` minus `end_of_user_speech` | {data.asr_p50:.1f} | {data.asr_p95:.1f} |")
    print(f"| LLM start: `llm_first_token` minus `asr_final` | {data.llm_start_p50:.1f} | {data.llm_start_p95:.1f} |")
    print(f"| Speech start: `tts_first_audio` minus `llm_first_token` | {data.speech_start_p50:.1f} | {data.speech_start_p95:.1f} |")
    print(f"| Not on TTFA path: `llm_complete` minus `llm_first_token` | {data.llm_rem_p50:.1f} | {data.llm_rem_p95:.1f} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate trace.jsonl, print p50/p95 table, and plot latency waterfalls."
    )
    parser.add_argument("--trace", type=Path, help="Path to a single trace.jsonl")
    parser.add_argument(
        "--compare",
        nargs="+",
        metavar="LABEL=PATH",
        help="Compare multiple runs, e.g. --compare '8B inline=run_output/7129450/trace.jsonl' ...",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Output figure path (.svg works with zero extra deps; .png/.pdf use matplotlib).",
    )
    parser.add_argument("--title", type=str, default=None, help="Optional chart title.")
    args = parser.parse_args(argv)

    if not args.trace and not args.compare:
        parser.error("Provide --trace or --compare.")

    if args.compare:
        runs: list[WaterfallData] = []
        for item in args.compare:
            if "=" in item:
                label, raw_path = item.split("=", 1)
            else:
                label, raw_path = item, item
            data, problems = load_waterfall_data(Path(raw_path), label=label)
            for line in problems:
                print(f"[{label}] {line}", file=sys.stderr)
            if data is not None:
                runs.append(data)
                print(f"=== {label} ===")
                print_markdown_table(data)
                print()
        if not runs:
            return 1
        if args.plot is not None:
            render_svg_comparison(runs, args.plot, title=args.title)
            print(f"Saved comparison figure to {args.plot}")
        return 0

    data, problems = load_waterfall_data(args.trace)
    for line in problems:
        print(line, file=sys.stderr)

    if data is None:
        return 1

    print_markdown_table(data)

    if args.plot is not None:
        if args.plot.suffix.lower() == ".svg":
            render_svg_waterfall(data, args.plot, title=args.title)
        else:
            try:
                render_matplotlib_waterfall(data, args.plot, title=args.title)
            except ModuleNotFoundError:
                svg_fallback = args.plot.with_suffix(".svg")
                render_svg_waterfall(data, svg_fallback, title=args.title)
                print(
                    f"matplotlib not installed; wrote vector SVG instead to {svg_fallback}",
                    file=sys.stderr,
                )
                return 1 if problems else 0
        print(f"\nSaved waterfall figure to {args.plot}")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
