"""CLI entrypoint for the Assignment 4 voice agent."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent.config import (
    DEFAULT_ASR_MODEL,
    DEFAULT_LLM_MODEL,
    AgentConfig,
)
from agent.pipeline import VoiceAgentPipeline


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Assignment 4 voice agent over a directory of WAV recordings."
    )
    parser.add_argument(
        "--recordings-directory",
        type=Path,
        required=True,
        help="Directory containing 16 kHz mono 16-bit WAV files.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        required=True,
        help="Directory where trace.jsonl and tts/*.wav will be written.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help="Hugging Face / vLLM model name.",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL for the local LLM server.",
    )
    parser.add_argument(
        "--asr-model",
        type=str,
        default=DEFAULT_ASR_MODEL,
        help="faster-whisper model name or local path.",
    )
    parser.add_argument(
        "--asr-device",
        type=str,
        default="auto",
        help="ASR device: auto, cuda, or cpu.",
    )
    parser.add_argument(
        "--tts-model",
        type=Path,
        default=None,
        help="Optional explicit path to Piper .onnx voice file.",
    )
    parser.add_argument(
        "--kb-path",
        type=Path,
        default=Path("toy_kb/knowledge_base.json"),
        help="Path to toy_kb/knowledge_base.json.",
    )
    parser.add_argument(
        "--agent-mode",
        choices=("inline_state", "tool_calling"),
        default="inline_state",
        help="State/KB handling mode: inline_state (low latency) or tool_calling.",
    )
    parser.add_argument(
        "--cpu-count",
        type=int,
        default=0,
        help="Number of CPUs allocated to this job (0 = auto from sched_getaffinity).",
    )
    parser.add_argument(
        "--tts-threads",
        type=int,
        default=0,
        help="ONNX Runtime thread cap for TTS (0 = min(cpu_count, 4)).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed passed to LLM server.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Optional reasoning_effort for reasoning models (e.g. low).",
    )
    parser.add_argument(
        "--reset-per-turn",
        action="store_true",
        help="Reset conversation state before every recording (useful for standalone WER runs).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = AgentConfig(
        recordings_directory=args.recordings_directory,
        output_directory=args.output_directory,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        asr_model=args.asr_model,
        asr_device=args.asr_device,
        tts_model_path=args.tts_model,
        kb_path=args.kb_path,
        agent_mode=args.agent_mode,
        cpu_count=args.cpu_count,
        tts_threads=args.tts_threads,
        seed=args.seed,
        reasoning_effort=args.reasoning_effort,
        reset_per_turn=args.reset_per_turn,
    )
    pipeline = VoiceAgentPipeline(config)
    pipeline.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
