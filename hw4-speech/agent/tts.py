"""Local streaming TTS engine powered by Piper."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from voice_kit.audio import DEFAULT_ENERGY_THRESHOLD, root_mean_square

from .config import AgentConfig


def load_piper_voice(model_path: Path, num_threads: int) -> object:
    """Load PiperVoice with ONNX Runtime thread count set explicitly to avoid cgroup affinity errors."""
    import onnxruntime as ort
    from piper import PiperVoice

    ort.set_default_logger_severity(3)
    orig_session_options = ort.SessionOptions

    def _bounded_session_options(*args: object, **kwargs: object) -> ort.SessionOptions:
        opts = orig_session_options(*args, **kwargs)
        opts.intra_op_num_threads = max(1, num_threads)
        opts.inter_op_num_threads = 1
        return opts

    ort.SessionOptions = _bounded_session_options  # type: ignore[misc]
    try:
        return PiperVoice.load(str(model_path), use_cuda=False)
    finally:
        ort.SessionOptions = orig_session_options  # type: ignore[misc]


class TTSEngine:
    """Wraps PiperVoice and streams non-silent PCM chunks to CaptureSink."""

    def __init__(self, config: AgentConfig) -> None:
        model_path = config.resolved_tts_model_path()
        self.voice = load_piper_voice(model_path, config.tts_threads)
        self.sample_rate_hz: int = int(self.voice.config.sample_rate)
        self._tts_threads = config.tts_threads

    def _synthesize_chunks(self, text: str) -> Iterable[bytes]:
        """Yield raw 16-bit mono PCM chunks across piper-tts versions."""
        if hasattr(self.voice, "synthesize_stream_raw"):
            yield from self.voice.synthesize_stream_raw(text)
            return

        for item in self.voice.synthesize(text):
            if isinstance(item, (bytes, bytearray)):
                yield bytes(item)
            elif hasattr(item, "audio_int16_bytes"):
                yield item.audio_int16_bytes

    def warmup(self) -> None:
        """Synthesize one short utterance before the first timed turn."""
        for _ in self._synthesize_chunks("Ready."):
            pass

    def synthesize_to_sink(
        self,
        text: str,
        sink_write: Callable[[bytes], None],
        trim_leading_silence: bool = True,
    ) -> None:
        """Synthesize text and write PCM chunks to sink_write, skipping leading silence."""
        cleaned = text.strip()
        if not cleaned:
            return

        audible_started = not trim_leading_silence
        for chunk in self._synthesize_chunks(cleaned):
            if not chunk:
                continue
            if not audible_started:
                if root_mean_square(chunk) < DEFAULT_ENERGY_THRESHOLD:
                    continue
                audible_started = True
            sink_write(chunk)
