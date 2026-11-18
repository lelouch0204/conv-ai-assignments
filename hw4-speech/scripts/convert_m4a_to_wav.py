"""Convert .m4a recordings to 16 kHz, mono, 16-bit PCM .wav files and validate with voice_kit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from faster_whisper.audio import decode_audio

from voice_kit.audio import SAMPLE_RATE_HZ, detect_speech_end_seconds, write_wav
from voice_kit.source import load_recording

TRAILING_SILENCE_BYTES = b"\x00\x00" * int(0.3 * SAMPLE_RATE_HZ)


def convert_file(m4a_path: Path) -> Path:
    """Decode one .m4a file to 16 kHz mono 16-bit WAV and verify with voice_kit."""
    audio = decode_audio(str(m4a_path), sampling_rate=SAMPLE_RATE_HZ)
    pcm_bytes = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2").tobytes()
    duration_seconds = len(pcm_bytes) / (SAMPLE_RATE_HZ * 2)

    needs_silence = False
    try:
        speech_end = detect_speech_end_seconds(pcm_bytes)
        if speech_end >= duration_seconds - 1e-6:
            needs_silence = True
    except ValueError:
        needs_silence = True

    if needs_silence:
        pcm_bytes += TRAILING_SILENCE_BYTES

    wav_path = m4a_path.with_suffix(".wav")
    write_wav(wav_path, pcm_bytes, SAMPLE_RATE_HZ)

    rec = load_recording(wav_path)
    total_duration = len(rec.pcm_bytes) / (SAMPLE_RATE_HZ * 2)
    print(
        f"Converted {m4a_path.name} -> {wav_path.name} "
        f"(duration={total_duration:.2f}s, speech_end={rec.speech_end_seconds:.2f}s)"
    )
    return wav_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert .m4a files to 16 kHz mono WAVs.")
    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="Directory containing .m4a recordings.",
    )
    args = parser.parse_args(argv)

    m4a_files = sorted(args.directory.glob("*.m4a"))
    if not m4a_files:
        print(f"No .m4a files found in {args.directory}")
        return 1

    for m4a_path in m4a_files:
        convert_file(m4a_path)

    print(f"Successfully converted {len(m4a_files)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
