"""End-to-end streaming voice agent pipeline integrated with voice_kit."""

from __future__ import annotations

import queue
import re
import threading
from typing import Any

from voice_kit import ASR_FINAL, LLM_COMPLETE, LLM_FIRST_TOKEN, ReplaySession

from .asr import ASREngine
from .config import AgentConfig
from .llm import LLMClient
from .prompts import build_system_prompt
from .state import SessionState
from .tools import ToolExecutor, load_kb
from .tts import TTSEngine

# Sentence boundary: '.', '!', '?', or '\n' not immediately between digits (e.g., 3.5).
_SENTENCE_END_RE = re.compile(r"(?<!\d)[.!?](?=\s|$)|\n")
_CLAUSE_END_RE = re.compile(r"[,;:]\s")


class ClauseChunker:
    """Splits streamed LLM text into low-latency speakable clauses and sentences."""

    def __init__(self, min_first_clause_chars: int = 24) -> None:
        self.min_first_clause_chars = min_first_clause_chars
        self._buffer = ""
        self._first_emitted = False

    def feed(self, delta: str) -> list[str]:
        """Accept a text delta and return any ready-to-speak chunks."""
        self._buffer += delta
        chunks: list[str] = []

        while True:
            match = _SENTENCE_END_RE.search(self._buffer)
            if match:
                end_idx = match.end()
                piece = self._buffer[:end_idx].strip()
                self._buffer = self._buffer[end_idx:].lstrip()
                if piece:
                    chunks.append(piece)
                    self._first_emitted = True
                continue

            if not self._first_emitted and len(self._buffer) >= self.min_first_clause_chars:
                clause_match = _CLAUSE_END_RE.search(
                    self._buffer, pos=self.min_first_clause_chars // 2
                )
                if clause_match:
                    end_idx = clause_match.end()
                    piece = self._buffer[:end_idx].strip()
                    self._buffer = self._buffer[end_idx:].lstrip()
                    if piece:
                        chunks.append(piece)
                        self._first_emitted = True
                    continue

            break

        return chunks

    def flush(self) -> str | None:
        """Return any remaining buffered text at end of stream."""
        piece = self._buffer.strip()
        self._buffer = ""
        return piece or None


def dialogue_group_of(filename: str, delimiter: str) -> str | None:
    """Return the dialogue prefix if filename contains delimiter, else None."""
    if delimiter and delimiter in filename:
        return filename.split(delimiter, 1)[0]
    return None


class VoiceAgentPipeline:
    """Coordinates ASR, streaming LLM, streaming TTS, and voice_kit tracing."""

    def __init__(
        self,
        config: AgentConfig,
        asr: ASREngine | None = None,
        llm: LLMClient | None = None,
        tts: TTSEngine | None = None,
    ) -> None:
        self.config = config
        self.kb = load_kb(config.kb_path)
        self.state = SessionState(max_history_turns=config.max_history_turns)
        self.asr = asr or ASREngine(config)
        self.llm = llm or LLMClient(config)
        self.tts = tts or TTSEngine(config)

    def warmup(self) -> None:
        """Warm up ASR, LLM, and TTS before the first timed turn."""
        self.asr.warmup()
        self.tts.warmup()
        self.llm.warmup()

    def run(self) -> None:
        """Warm up, replay all recordings in order, and write trace.jsonl."""
        self.warmup()

        recordings = sorted(self.config.recordings_directory.glob("*.wav"))
        session = ReplaySession(
            recordings,
            self.config.output_directory,
            sink_sample_rate_hz=self.tts.sample_rate_hz,
        )

        last_group: str | None = None

        for turn in session.turns():
            if self.config.reset_per_turn:
                self.state.reset()
            else:
                group = dialogue_group_of(
                    turn.recording.wav_path.name,
                    self.config.dialogue_prefix_delimiter,
                )
                if group is not None and group != last_group:
                    self.state.reset()
                last_group = group

            try:
                self._run_turn(turn)
            finally:
                turn.finish()

    def _run_turn(self, turn: Any) -> None:
        received_audio = bytearray()
        turn.start(on_chunk=received_audio.extend)
        turn.end_of_speech_reached.wait()

        transcript = self.asr.transcribe(bytes(received_audio))
        turn.stamp(ASR_FINAL)
        turn.extras["transcript"] = transcript

        if not transcript:
            reply = "Sorry, I did not catch that. Could you repeat it?"
            turn.stamp(LLM_FIRST_TOKEN)
            turn.stamp(LLM_COMPLETE)
            turn.extras["reply"] = reply
            self.tts.synthesize_to_sink(reply, turn.sink.write)
            return

        system_prompt = build_system_prompt(
            self.kb, self.state, self.config.agent_mode
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *self.state.history,
            {"role": "user", "content": transcript},
        ]

        tts_queue: queue.Queue[str | None] = queue.Queue()
        tts_errors: list[BaseException] = []

        def tts_worker() -> None:
            try:
                while True:
                    chunk_text = tts_queue.get()
                    if chunk_text is None:
                        break
                    self.tts.synthesize_to_sink(chunk_text, turn.sink.write)
            except BaseException as exc:  # noqa: BLE001
                tts_errors.append(exc)

        worker = threading.Thread(target=tts_worker, daemon=True)
        worker.start()

        chunker = ClauseChunker()
        tool_executor = (
            ToolExecutor(self.kb, self.state)
            if self.config.agent_mode == "tool_calling"
            else None
        )

        def on_spoken_delta(delta: str) -> None:
            for piece in chunker.feed(delta):
                tts_queue.put(piece)

        try:
            result = self.llm.generate_reply(
                messages=messages,
                on_first_token=lambda ts: turn.stamp(LLM_FIRST_TOKEN, ts),
                on_spoken_delta=on_spoken_delta,
                on_complete=lambda ts: turn.stamp(LLM_COMPLETE, ts),
                tool_executor=tool_executor,
            )
            tail = chunker.flush()
            if tail:
                tts_queue.put(tail)
        finally:
            tts_queue.put(None)
            worker.join()

        if tts_errors:
            raise tts_errors[0]

        if result.first_reasoning_token_ns is not None:
            turn.extras["first_reasoning_token_nanoseconds"] = (
                result.first_reasoning_token_ns
            )

        spoken_reply = result.spoken_reply
        if not spoken_reply:
            spoken_reply = "Sorry, could you say that again?"
            self.tts.synthesize_to_sink(spoken_reply, turn.sink.write)
        turn.extras["reply"] = spoken_reply

        if result.state_update is not None:
            self.state.apply_state_update(result.state_update)
        self.state.add_turn(transcript, spoken_reply)
