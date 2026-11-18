"""Synthesize a 30+ turn 16 kHz mono WAV smoke-test suite across all 3 task families."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agent.config import available_cpu_count, resolve_piper_model_path
from agent.tts import load_piper_voice
from voice_kit.audio import SAMPLE_RATE_HZ, write_wav

# 52 turns across 15 multi-turn dialogues: original 32 + Gwangyeop 20.
TEST_DIALOGUES: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "dlg01_timer",
        [
            ("timer.set", "Start a ten minute timer for the tea."),
            ("timer.extend", "Actually make it fifteen minutes."),
            ("timer.remaining", "How long is left on the tea timer?"),
            ("timer.cancel", "Cancel the tea timer."),
        ],
    ),
    (
        "dlg02_multi_timer",
        [
            ("timer.set", "Set a five minute timer for pasta."),
            ("timer.set_second", "Also set a two minute timer for garlic bread."),
            ("timer.list", "What timers do I have running?"),
        ],
    ),
    (
        "dlg03_reminder_missing",
        [
            ("reminder.missing_time", "Remind me to water the plants."),
            ("reminder.provide_time", "Six in the evening."),
            ("reminder.list", "What reminders do I have?"),
        ],
    ),
    (
        "dlg04_timer_missing",
        [
            ("timer.missing_duration", "Start a timer for laundry."),
            ("timer.provide_duration", "Thirty minutes."),
        ],
    ),
    (
        "dlg05_lookup_hours",
        [
            ("lookup.cafe_hours", "What time does the Corner Cup cafe close on Saturdays?"),
            ("lookup.makerspace", "When is the makerspace open and what floor is it on?"),
            ("lookup.sunday_hours", "What are the community center hours on Sunday?"),
        ],
    ),
    (
        "dlg06_lookup_services",
        [
            ("lookup.printing", "Where can I print, and how much is it?"),
            ("lookup.lockers", "Do you have day lockers and what do they cost?"),
            ("lookup.guests", "Can I bring a guest with me?"),
        ],
    ),
    (
        "dlg07_lookup_unknown",
        [
            ("lookup.unknown_pool", "Is there a swimming pool at the center?"),
            ("lookup.unknown_parking", "How much does underground parking cost?"),
            ("lookup.laminating", "Okay, where can I laminate a page and how much is it?"),
        ],
    ),
    (
        "dlg08_booking_match",
        [
            ("booking.start", "I need a room on Thursday afternoon."),
            ("booking.capacity", "Five people."),
            ("booking.feature", "We need a projector."),
            ("booking.confirm", "Yes, book it under the name Sam."),
        ],
    ),
    (
        "dlg09_booking_conflict",
        [
            ("booking.impossible", "Can I get a room for fifteen people with a whiteboard?"),
            ("booking.accept_alt", "Maple Hall is fine, Wednesday at two in the afternoon."),
            ("booking.confirm", "Yes, under the name Alex."),
        ],
    ),
    (
        "dlg10_booking_change",
        [
            ("booking.start", "I want a quiet room for two people on Monday at noon."),
            ("booking.change_cap", "Actually make it three people instead."),
            ("booking.pick_day", "Tuesday at eleven in the morning works."),
            ("booking.confirm", "Yes, book it for Jordan."),
        ],
    ),
    # Gwangyeop: 5 additional dialogues, 20 utterances.
    (
        "gwang01_timer",
        [
            ("timer.set", "Set a twelve minute timer for the rice."),
            ("timer.extend", "Add three more minutes to the rice timer."),
            ("timer.remaining", "How much time is left on it?"),
            ("timer.cancel", "Cancel the rice timer."),
        ],
    ),
    (
        "gwang02_timers",
        [
            ("timer.set", "Start an eight minute timer for the vegetables."),
            ("timer.set_second", "Also start a twenty minute timer for the chicken."),
            ("timer.list", "What timers are running right now?"),
            ("timer.cancel", "Cancel only the vegetable timer."),
        ],
    ),
    (
        "gwang03_reminder",
        [
            ("reminder.missing_time", "Remind me to call the dentist."),
            ("reminder.provide_time", "At nine tomorrow morning."),
            ("reminder.list", "What reminders do I have?"),
            ("reminder.cancel", "Cancel the reminder to call the dentist."),
        ],
    ),
    (
        "gwang04_lookup",
        [
            ("lookup.location", "Where is the quiet lounge?"),
            ("lookup.policy", "Are phone calls allowed there?"),
            ("lookup.laptop_loan", "How long can I borrow a laptop, and what is the late fee?"),
            ("lookup.unknown_yoga", "Does the center offer yoga classes?"),
        ],
    ),
    (
        "gwang05_booking",
        [
            ("booking.start", "I need a room for six people with a whiteboard on Monday at one in the afternoon."),
            ("booking.change_capacity", "Actually, we need space for eight people instead."),
            ("booking.change_day", "Tuesday at one in the afternoon would work."),
            ("booking.confirm", "Yes, please book it under the name Lee."),
        ],
    ),
]


def resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample 16-bit mono PCM from src_rate to dst_rate using linear interpolation."""
    if src_rate == dst_rate:
        return pcm_bytes
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32)
    if samples.size == 0:
        return b""
    dst_len = max(1, int(round(samples.size * dst_rate / src_rate)))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(dst_x, src_x, samples)
    return np.clip(np.round(resampled), -32768, 32767).astype("<i2").tobytes()


def synthesize_text(voice: object, text: str) -> bytes:
    """Collect raw PCM16 bytes from PiperVoice across piper-tts versions."""
    chunks: list[bytes] = []
    if hasattr(voice, "synthesize_stream_raw"):
        chunks.extend(voice.synthesize_stream_raw(text))
    else:
        for item in voice.synthesize(text):
            if isinstance(item, (bytes, bytearray)):
                chunks.append(bytes(item))
            elif hasattr(item, "audio_int16_bytes"):
                chunks.append(item.audio_int16_bytes)
    return b"".join(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 16 kHz mono test WAVs and sidecars."
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("synthetic_recordings"),
        help="Target directory for WAVs, JSON sidecars, and references.json.",
    )
    parser.add_argument(
        "--tts-model",
        type=Path,
        default=None,
        help="Optional explicit path to Piper .onnx voice.",
    )
    parser.add_argument(
        "--trailing-silence-seconds",
        type=float,
        default=0.4,
        help="Silence appended after speech so speech_end_seconds < file duration.",
    )
    args = parser.parse_args(argv)

    model_path = args.tts_model or resolve_piper_model_path()
    voice = load_piper_voice(model_path, min(available_cpu_count(), 4))
    src_rate = int(voice.config.sample_rate)

    args.output_directory.mkdir(parents=True, exist_ok=True)
    references: dict[str, str] = {}
    silence_bytes = b"\x00\x00" * int(round(args.trailing_silence_seconds * SAMPLE_RATE_HZ))

    for dlg_name, turns in TEST_DIALOGUES:
        for idx, (scenario_node, text) in enumerate(turns, start=1):
            filename = f"{dlg_name}__turn{idx:02d}.wav"
            raw_pcm = synthesize_text(voice, text)
            pcm_16k = resample_pcm16(raw_pcm, src_rate, SAMPLE_RATE_HZ)
            speech_end_seconds = len(pcm_16k) / (SAMPLE_RATE_HZ * 2)

            wav_path = args.output_directory / filename
            write_wav(wav_path, pcm_16k + silence_bytes, SAMPLE_RATE_HZ)

            sidecar = {
                "scenario_node": scenario_node,
                "speech_end_seconds": round(speech_end_seconds, 4),
            }
            wav_path.with_suffix(".json").write_text(
                json.dumps(sidecar, indent=2) + "\n", encoding="utf-8"
            )
            references[filename] = text

    refs_path = args.output_directory / "references.json"
    refs_path.write_text(json.dumps(references, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(references)} WAV files in {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
