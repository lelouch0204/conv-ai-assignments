"""Local ASR engine powered by faster-whisper."""

from __future__ import annotations

import numpy as np

from .config import AgentConfig


class ASREngine:
    """Wraps faster-whisper for low-latency offline transcription."""

    def __init__(self, config: AgentConfig) -> None:
        from faster_whisper import WhisperModel

        model_ref = config.resolved_asr_model()
        device = config.asr_device
        compute_type = config.asr_compute_type

        if device == "auto":
            try:
                import ctranslate2

                has_cuda = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                has_cuda = False
            device = "cuda" if has_cuda else "cpu"
            if device == "cpu" and compute_type == "float16":
                compute_type = "int8"

        self.device = device
        self.compute_type = compute_type
        self.model = WhisperModel(
            model_ref,
            device=device,
            compute_type=compute_type,
            cpu_threads=config.cpu_count,
            local_files_only=True,
        )

    def warmup(self) -> None:
        """Run one short dummy transcription so model kernels are warm before turn 1."""
        silence = np.zeros(8000, dtype=np.float32)
        segments, _ = self.model.transcribe(
            silence,
            language="en",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        # Exhaust generator to force execution.
        for _ in segments:
            pass

    def transcribe(self, pcm_bytes: bytes) -> str:
        """Transcribe 16 kHz mono 16-bit little-endian PCM bytes into text."""
        if not pcm_bytes:
            return ""

        usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if usable_len == 0:
            return ""

        audio = np.frombuffer(pcm_bytes[:usable_len], dtype="<i2").astype(np.float32)
        audio *= 1.0 / 32768.0

        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        return text.strip()
