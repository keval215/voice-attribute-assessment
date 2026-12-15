"""Unit tests for Phase 1: audio decoding, Silero VAD speech extraction, and quality gating."""
from __future__ import annotations

import io
import subprocess
import wave

import numpy as np
import pytest

import app.audio as audio_mod
from app.audio import (
    MAX_SPEECH_SECONDS,
    TARGET_SR,
    AudioDecodeError,
    assess_quality,
    extract_speech,
    load_audio,
)


def _make_wav_bytes(samples: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _transcode_via_ffmpeg(wav_bytes: bytes, args: list[str]) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", *args, "pipe:1"],
        input=wav_bytes,
        capture_output=True,
        check=True,
    )
    return proc.stdout


@pytest.mark.parametrize(
    "ffmpeg_args",
    [
        ["-f", "wav", "-ar", "16000", "-ac", "1"],
        ["-f", "wav", "-ar", "8000", "-ac", "1"],
        ["-f", "mp3", "-acodec", "libmp3lame", "-b:a", "64k"],
        ["-f", "ogg", "-acodec", "libopus", "-b:a", "32k"],
        ["-f", "webm", "-acodec", "libopus", "-b:a", "32k"],
        ["-f", "mp4", "-acodec", "aac", "-movflags", "frag_keyframe+empty_moov"],
    ],
)
def test_load_audio_decodes_multiple_formats(ffmpeg_args: list[str]) -> None:
    t = np.linspace(0, 1.5, int(1.5 * TARGET_SR), endpoint=False, dtype=np.float32)
    sine = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    wav_bytes = _make_wav_bytes(sine, TARGET_SR)
    encoded = _transcode_via_ffmpeg(wav_bytes, ffmpeg_args)

    decoded, sr = load_audio(encoded)
    assert sr == TARGET_SR
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    assert decoded.size >= int(1.4 * TARGET_SR)


def test_load_audio_rejects_empty_and_garbage() -> None:
    with pytest.raises(AudioDecodeError):
        load_audio(b"")
    with pytest.raises(AudioDecodeError):
        load_audio(b"not an audio file at all 1234567890")


def test_load_audio_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=0.01)

    monkeypatch.setattr(audio_mod.subprocess, "run", _raise_timeout)
    with pytest.raises(AudioDecodeError, match="timed out"):
        load_audio(b"RIFF....WAVE", timeout_s=0.01)


def test_silence_is_insufficient() -> None:
    silence = np.zeros(3 * TARGET_SR, dtype=np.float32)
    speech, metrics = extract_speech(silence, TARGET_SR)
    assert speech.size == 0
    assert metrics.quality == "insufficient"
    assert metrics.speech_duration_s < 1.0


def test_quality_rules_and_8s_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # Helper to monkeypatch Silero VAD timestamps deterministically for boundary checks.
    def _patch_segments(segments: list[dict[str, int]]):
        monkeypatch.setattr(
            audio_mod,
            "get_speech_timestamps",
            lambda *args, **kwargs: segments,
        )

    # 1. < 1.0 s speech -> insufficient
    wave_short = np.zeros(3 * TARGET_SR, dtype=np.float32)
    wave_short[0 : int(0.8 * TARGET_SR)] = 0.2
    _patch_segments([{"start": 0, "end": int(0.8 * TARGET_SR)}])
    q, m = assess_quality(wave_short, TARGET_SR)
    assert q == "insufficient"
    assert m.speech_duration_s == pytest.approx(0.8, abs=0.01)

    # 2. 1.5 s speech (< 2.5 s) -> degraded
    wave_15 = np.zeros(3 * TARGET_SR, dtype=np.float32)
    wave_15[0 : int(1.5 * TARGET_SR)] = 0.2
    _patch_segments([{"start": 0, "end": int(1.5 * TARGET_SR)}])
    q, m = assess_quality(wave_15, TARGET_SR)
    assert q == "degraded"
    assert m.speech_duration_s == pytest.approx(1.5, abs=0.01)

    # 3. >= 2.5 s speech, low SNR (< 10 dB) -> degraded
    rng = np.random.default_rng(42)
    wave_noisy = (0.15 * rng.standard_normal(5 * TARGET_SR)).astype(np.float32)
    # Speech region amplitude ~0.25 -> speech power ~ noise + 0.0625, SNR < 5 dB
    wave_noisy[: 3 * TARGET_SR] += (0.20 * np.sin(2 * np.pi * 200 * np.arange(3 * TARGET_SR) / TARGET_SR)).astype(
        np.float32
    )
    _patch_segments([{"start": 0, "end": 3 * TARGET_SR}])
    q, m = assess_quality(wave_noisy, TARGET_SR)
    assert q == "degraded"
    assert m.snr_db is not None and m.snr_db < 10.0

    # 4. >= 2.5 s speech, clipping > 1% -> degraded
    wave_clip = np.zeros(4 * TARGET_SR, dtype=np.float32)
    wave_clip[: 3 * TARGET_SR] = 0.2
    # Set 2% of total samples to >= 0.99
    clip_count = int(0.02 * wave_clip.size)
    wave_clip[:clip_count] = 1.0
    _patch_segments([{"start": 0, "end": 3 * TARGET_SR}])
    q, m = assess_quality(wave_clip, TARGET_SR)
    assert q == "degraded"
    assert m.clipping_ratio > 0.01

    # 5. >= 2.5 s clean speech, > 8 s capped to 8.0 s -> good
    wave_long = np.zeros(12 * TARGET_SR, dtype=np.float32)
    wave_long[: 10 * TARGET_SR] = 0.2
    _patch_segments([{"start": 0, "end": 10 * TARGET_SR}])
    speech, m = extract_speech(wave_long, TARGET_SR)
    assert m.quality == "good"
    assert m.speech_duration_s == pytest.approx(10.0, abs=0.01)
    assert speech.size == int(MAX_SPEECH_SECONDS * TARGET_SR)
