"""Unit and mock-session integration tests for the Assignment 4 voice agent."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from agent.config import AgentConfig
from agent.llm import LLMResult, _pending_delimiter_suffix
from agent.pipeline import ClauseChunker, VoiceAgentPipeline, dialogue_group_of
from agent.prompts import build_system_prompt, format_compact_kb, split_spoken_and_state
from agent.state import SessionState
from agent.tools import ToolExecutor, find_matching_rooms, load_kb, normalize_hour
from voice_kit import read_trace, record_problems
from voice_kit.audio import SAMPLE_RATE_HZ, write_wav

KB_PATH = Path(__file__).resolve().parents[1] / "toy_kb" / "knowledge_base.json"


def _sine_pcm16(duration_sec: float, freq_hz: float = 440.0, amp: int = 4000) -> bytes:
    num_samples = int(SAMPLE_RATE_HZ * duration_sec)
    samples = [
        int(amp * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE_HZ))
        for i in range(num_samples)
    ]
    return struct.pack(f"<{num_samples}h", *samples)


class TestStateAndTools(unittest.TestCase):
    def test_timer_and_reminder_lifecycle(self) -> None:
        state = SessionState()
        state.set_timer("tea", 600)
        self.assertIn("tea", state.timers)
        self.assertGreater(state.timers["tea"].remaining_seconds(), 590)

        state.extend_timer("tea", delta_seconds=0, absolute_seconds=900)
        self.assertEqual(state.timers["tea"].duration_seconds, 900)

        state.add_reminder("water the plants", "6:00 PM")
        self.assertEqual(len(state.reminders), 1)

        cancelled = state.cancel_timer("tea")
        self.assertIsNotNone(cancelled)
        self.assertEqual(len(state.timers), 0)

    def test_room_search_and_booking(self) -> None:
        kb = load_kb(KB_PATH)
        state = SessionState()
        executor = ToolExecutor(kb, state)

        res = find_matching_rooms(
            kb, state, min_capacity="5", feature="projector", day="thursday", hour="2pm"
        )
        names = {r["name"] for r in res["exact_matches"]}
        self.assertIn("Cedar Room", names)

        booked = json.loads(
            executor.execute(
                "book_room",
                {
                    "room_id": "cedar",
                    "day": "thursday",
                    "hour": "14:00",
                    "guest_name": "Sam",
                },
            )
        )
        self.assertEqual(booked["status"], "booked")
        self.assertTrue(state.is_slot_booked("cedar", "thursday", "14:00"))

        # Second booking for the same slot must fail cleanly.
        again = json.loads(
            executor.execute(
                "book_room",
                {
                    "room_id": "cedar",
                    "day": "thursday",
                    "hour": "14:00",
                    "guest_name": "Alex",
                },
            )
        )
        self.assertEqual(again["status"], "unavailable")

    def test_normalize_hour(self) -> None:
        self.assertEqual(normalize_hour("2pm"), "14:00")
        self.assertEqual(normalize_hour("noon"), "12:00")
        self.assertEqual(normalize_hour("11:00"), "11:00")


class TestPromptsAndChunker(unittest.TestCase):
    def test_split_spoken_and_state(self) -> None:
        raw = 'Ten minutes for the tea.\n||STATE|| {"action":"set_timer","label":"tea","duration_seconds":600}'
        spoken, state_dict = split_spoken_and_state(raw)
        self.assertEqual(spoken, "Ten minutes for the tea.")
        self.assertEqual(state_dict["action"], "set_timer")

    def test_pending_delimiter_suffix(self) -> None:
        self.assertEqual(_pending_delimiter_suffix("hello |"), 1)
        self.assertEqual(_pending_delimiter_suffix("hello ||STA"), 5)
        self.assertEqual(_pending_delimiter_suffix("hello world"), 0)

    def test_clause_chunker_preserves_decimals(self) -> None:
        chunker = ClauseChunker(min_first_clause_chars=20)
        out = chunker.feed("The fee is 3.5 dollars. ")
        self.assertEqual(out, ["The fee is 3.5 dollars."])
        out2 = chunker.feed("Next sentence")
        self.assertEqual(out2, [])
        self.assertEqual(chunker.flush(), "Next sentence")

    def test_compact_kb_prompt(self) -> None:
        kb = load_kb(KB_PATH)
        state = SessionState()
        prompt = build_system_prompt(kb, state, "inline_state")
        self.assertIn("Hartwell Community Center", prompt)
        self.assertIn("Cedar Room", prompt)
        self.assertIn("||STATE||", format_compact_kb(kb, state) + prompt)

    def test_dialogue_group_of(self) -> None:
        self.assertEqual(dialogue_group_of("dlg01__turn01.wav", "__"), "dlg01")
        self.assertIsNone(dialogue_group_of("utterance_001.wav", "__"))


class _FakeASR:
    def warmup(self) -> None:
        pass

    def transcribe(self, pcm_bytes: bytes) -> str:
        return "Start a ten minute timer for tea."


class _FakeTTS:
    sample_rate_hz = 22050

    def warmup(self) -> None:
        pass

    def synthesize_to_sink(self, text: str, sink_write) -> None:
        # Emit loud 22.05 kHz PCM so CaptureSink stamps TTS_FIRST_AUDIO immediately.
        num_samples = 1100
        samples = [
            int(5000 * math.sin(2.0 * math.pi * 440.0 * i / self.sample_rate_hz))
            for i in range(num_samples)
        ]
        sink_write(struct.pack(f"<{num_samples}h", *samples))


class _FakeLLM:
    def warmup(self) -> None:
        pass

    def generate_reply(
        self,
        messages,
        on_first_token,
        on_spoken_delta,
        on_complete,
        tool_executor=None,
    ) -> LLMResult:
        from voice_kit import now_nanoseconds

        on_first_token(now_nanoseconds())
        reply = "Ten minutes for the tea, starting now."
        on_spoken_delta(reply)
        on_complete(now_nanoseconds())
        return LLMResult(
            spoken_reply=reply,
            state_update={"action": "set_timer", "label": "tea", "duration_seconds": 600},
        )


class TestMockPipeline(unittest.TestCase):
    def test_end_to_end_replay_session_trace_valid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rec_dir = tmp_path / "recordings"
            out_dir = tmp_path / "out"
            rec_dir.mkdir()

            # 0.2s speech + 0.1s trailing silence
            pcm = _sine_pcm16(0.2) + (b"\x00\x00" * int(SAMPLE_RATE_HZ * 0.1))
            for idx in (1, 2):
                wav_path = rec_dir / f"dlg01__turn0{idx}.wav"
                write_wav(wav_path, pcm, SAMPLE_RATE_HZ)
                wav_path.with_suffix(".json").write_text(
                    json.dumps({"scenario_node": "timer.set", "speech_end_seconds": 0.2}),
                    encoding="utf-8",
                )

            config = AgentConfig(
                recordings_directory=rec_dir,
                output_directory=out_dir,
                kb_path=KB_PATH,
                cpu_count=2,
            )
            pipeline = VoiceAgentPipeline(
                config, asr=_FakeASR(), llm=_FakeLLM(), tts=_FakeTTS()
            )
            pipeline.run()

            records = read_trace(out_dir / "trace.jsonl")
            self.assertEqual(len(records), 2)
            for rec in records:
                self.assertEqual(record_problems(rec), [])
            self.assertIn("tea", pipeline.state.timers)


if __name__ == "__main__":
    unittest.main()
