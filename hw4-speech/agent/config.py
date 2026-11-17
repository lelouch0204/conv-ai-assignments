"""Configuration for the Assignment 4 voice agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HF_CACHE = Path("/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache")
DEFAULT_LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_ASR_MODEL = "Systran/faster-whisper-small.en"
DEFAULT_PIPER_VOICE_REL = (
    "hub/models--rhasspy--piper-voices/snapshots/*/en/en_US/lessac/medium/"
    "en_US-lessac-medium.onnx"
)


def available_cpu_count() -> int:
    """Return the number of CPUs assigned to this process."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def resolve_hf_home() -> Path:
    """Return the Hugging Face cache directory from HF_HOME or the PACE-ICE default."""
    env_home = os.environ.get("HF_HOME")
    return Path(env_home) if env_home else DEFAULT_HF_CACHE


def resolve_piper_model_path(hf_home: Path | None = None) -> Path:
    """Locate the Piper en_US lessac medium ONNX model inside the HF cache."""
    cache_root = hf_home or resolve_hf_home()
    matches = sorted(cache_root.glob(DEFAULT_PIPER_VOICE_REL))
    if not matches:
        raise FileNotFoundError(
            f"Could not find Piper voice matching {DEFAULT_PIPER_VOICE_REL} under {cache_root}. "
            "Pass --tts-model explicitly or set HF_HOME."
        )
    return matches[0]


def resolve_whisper_model_path(model_name_or_path: str, hf_home: Path | None = None) -> str:
    """Resolve a faster-whisper HF repo ID to a local snapshot path when offline."""
    candidate = Path(model_name_or_path)
    if candidate.exists():
        return str(candidate)

    cache_root = hf_home or resolve_hf_home()
    repo_dir_name = "models--" + model_name_or_path.replace("/", "--")
    snapshots = sorted((cache_root / "hub" / repo_dir_name / "snapshots").glob("*"))
    if snapshots:
        return str(snapshots[0])
    return model_name_or_path


@dataclass
class AgentConfig:
    """Runtime settings for the voice agent; model names and URLs are never hard-coded."""

    recordings_directory: Path
    output_directory: Path
    llm_model: str = DEFAULT_LLM_MODEL
    llm_base_url: str = "http://127.0.0.1:8000/v1"
    llm_api_key: str = "EMPTY"
    asr_model: str = DEFAULT_ASR_MODEL
    asr_device: str = "auto"
    asr_compute_type: str = "float16"
    tts_model_path: Path | None = None
    kb_path: Path = Path("toy_kb/knowledge_base.json")
    agent_mode: str = "inline_state"
    cpu_count: int = 0
    tts_threads: int = 0
    seed: int = 42
    temperature: float = 0.2
    max_tokens: int = 220
    max_history_turns: int = 8
    reset_per_turn: bool = False
    dialogue_prefix_delimiter: str = "__"
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        if self.cpu_count <= 0:
            self.cpu_count = available_cpu_count()
        if self.tts_threads <= 0:
            self.tts_threads = min(self.cpu_count, 4)
        if self.agent_mode not in ("inline_state", "tool_calling"):
            raise ValueError(
                f"agent_mode must be 'inline_state' or 'tool_calling', got {self.agent_mode!r}"
            )

    def resolved_tts_model_path(self) -> Path:
        """Return the explicit TTS model path or discover it from HF_HOME."""
        return self.tts_model_path or resolve_piper_model_path()

    def resolved_asr_model(self) -> str:
        """Return a local snapshot path for the ASR model if available."""
        return resolve_whisper_model_path(self.asr_model)
