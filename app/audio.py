"""Audio loading, Silero VAD speech extraction, and quality assessment."""
from __future__ import annotations

from dataclasses import dataclass
import math
import subprocess
import threading
from typing import Literal

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

TARGET_SR = 16000
MAX_SPEECH_SECONDS = 8.0
MIN_SPEECH_SECONDS = 1.0
DEGRADED_SPEECH_SECONDS = 2.5
MIN_SNR_DB = 10.0
MAX_CLIPPING_RATIO = 0.01
CLIPPING_THRESHOLD = 0.99
FFMPEG_TIMEOUT_SECONDS = 10.0

QualityLabel = Literal["good", "degraded", "insufficient"]


class AudioDecodeError(Exception):
    """Raised when raw audio bytes cannot be decoded into a valid waveform."""


@dataclass(frozen=True)
class QualityMetrics:
    quality: QualityLabel
    total_duration_s: float
    speech_duration_s: float
    snr_db: float | None
    clipping_ratio: float
    speech_segments: int


_vad_model = None
_vad_load_lock = threading.Lock()
_vad_infer_lock = threading.Lock()


def load_vad_model():
    """Load and cache the bundled Silero VAD model (thread-safe singleton)."""
    global _vad_model
    if _vad_model is None:
        with _vad_load_lock:
            if _vad_model is None:
                _vad_model = load_silero_vad(onnx=True)
    return _vad_model


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    timeout_s: float = FFMPEG_TIMEOUT_SECONDS,
) -> tuple[np.ndarray, int]:
    """Decode any audio container/codec via ffmpeg stdin/stdout pipes only.

    Returns a mono float32 waveform at ``target_sr`` Hz. Never writes temp files.
    Raises ``AudioDecodeError`` on empty input, timeout, or decode failure.
    """
    if not raw or not isinstance(raw, (bytes, bytearray)):
        raise AudioDecodeError("Empty or invalid audio payload.")

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-t",
        "30",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=bytes(raw),
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError(f"ffmpeg decode timed out after {timeout_s:.1f}s.") from exc
    except OSError as exc:
        raise AudioDecodeError(f"Failed to invoke ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise AudioDecodeError(f"ffmpeg failed (exit {proc.returncode}): {err_msg or 'unknown error'}")

    pcm_bytes = proc.stdout
    if not pcm_bytes or len(pcm_bytes) % 4 != 0:
        raise AudioDecodeError("Decoded PCM stream is empty or misaligned.")

    wave = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    if wave.size == 0:
        raise AudioDecodeError("Decoded waveform has zero samples.")
    if not np.all(np.isfinite(wave)):
        raise AudioDecodeError("Decoded waveform contains NaN or Inf values.")

    return wave, target_sr


def _compute_vad_and_quality(
    wave: np.ndarray,
    sr: int,
    max_speech_s: float = MAX_SPEECH_SECONDS,
) -> tuple[np.ndarray, QualityMetrics]:
    if sr <= 0 or wave.size == 0:
        metrics = QualityMetrics(
            quality="insufficient",
            total_duration_s=0.0,
            speech_duration_s=0.0,
            snr_db=None,
            clipping_ratio=0.0,
            speech_segments=0,
        )
        return np.empty(0, dtype=np.float32), metrics

    wave_f32 = np.asarray(wave, dtype=np.float32)
    if wave_f32.ndim > 1:
        wave_f32 = np.mean(wave_f32, axis=-1, dtype=np.float32)

    total_samples = int(wave_f32.size)
    total_duration_s = total_samples / float(sr)
    clipping_ratio = float(np.mean(np.abs(wave_f32) >= CLIPPING_THRESHOLD))

    vad_sr = sr
    vad_tensor = torch.from_numpy(np.clip(wave_f32, -1.0, 1.0))
    if sr not in (8000, 16000):
        import torchaudio.functional as AF

        vad_sr = TARGET_SR
        vad_tensor = AF.resample(vad_tensor.unsqueeze(0), sr, vad_sr).squeeze(0)

    vad_model = load_vad_model()
    with _vad_infer_lock:
        segments = get_speech_timestamps(
            vad_tensor,
            vad_model,
            threshold=0.35,
            sampling_rate=vad_sr,
            min_speech_duration_ms=150,
            min_silence_duration_ms=300,
            speech_pad_ms=150,
            return_seconds=False,
        )

    if vad_sr != sr and segments:
        scale = sr / float(vad_sr)
        segments = [
            {
                "start": max(0, min(total_samples, int(round(seg["start"] * scale)))),
                "end": max(0, min(total_samples, int(round(seg["end"] * scale)))),
            }
            for seg in segments
        ]

    speech_mask = np.zeros(total_samples, dtype=bool)
    speech_chunks: list[np.ndarray] = []
    speech_samples_total = 0

    for seg in segments:
        start = max(0, int(seg["start"]))
        end = min(total_samples, int(seg["end"]))
        if end <= start:
            continue
        speech_mask[start:end] = True
        speech_chunks.append(wave_f32[start:end])
        speech_samples_total += end - start

    speech_duration_s = speech_samples_total / float(sr)

    if speech_chunks:
        speech_wave = np.concatenate(speech_chunks).astype(np.float32, copy=False)
        max_samples = int(round(max_speech_s * sr))
        if max_samples > 0 and speech_wave.size > max_samples:
            speech_wave = speech_wave[:max_samples]
    else:
        speech_wave = np.empty(0, dtype=np.float32)

    # Estimate SNR from speech-frame vs non-speech-frame energy.
    snr_db: float | None = None
    if speech_samples_total > 0:
        speech_power = float(np.mean(np.square(wave_f32[speech_mask], dtype=np.float64)))
        non_speech_mask = ~speech_mask
        if np.any(non_speech_mask):
            noise_power = float(np.mean(np.square(wave_f32[non_speech_mask], dtype=np.float64)))
            if noise_power <= 1e-12:
                snr_db = 60.0 if speech_power > 1e-12 else 0.0
            else:
                signal_power = max(speech_power - noise_power, 1e-12)
                snr_db = float(max(-60.0, min(60.0, 10.0 * math.log10(signal_power / noise_power))))
        else:
            # Entire clip is speech (no non-speech frames to estimate background noise from).
            snr_db = None

    if speech_duration_s < MIN_SPEECH_SECONDS:
        quality: QualityLabel = "insufficient"
    elif (
        speech_duration_s < DEGRADED_SPEECH_SECONDS
        or (snr_db is not None and snr_db < MIN_SNR_DB)
        or clipping_ratio > MAX_CLIPPING_RATIO
    ):
        quality = "degraded"
    else:
        quality = "good"

    metrics = QualityMetrics(
        quality=quality,
        total_duration_s=round(total_duration_s, 4),
        speech_duration_s=round(speech_duration_s, 4),
        snr_db=round(snr_db, 2) if snr_db is not None else None,
        clipping_ratio=round(clipping_ratio, 6),
        speech_segments=len(speech_chunks),
    )
    return speech_wave, metrics


def extract_speech(
    wave: np.ndarray,
    sr: int = TARGET_SR,
    max_speech_s: float = MAX_SPEECH_SECONDS,
) -> tuple[np.ndarray, QualityMetrics]:
    """Run Silero VAD, return speech-only waveform (capped at ``max_speech_s``) and quality metrics."""
    return _compute_vad_and_quality(wave, sr, max_speech_s=max_speech_s)


def assess_quality(
    wave: np.ndarray,
    sr: int = TARGET_SR,
) -> tuple[QualityLabel, QualityMetrics]:
    """Assess audio quality ('good' | 'degraded' | 'insufficient') and return quality metrics."""
    _, metrics = _compute_vad_and_quality(wave, sr, max_speech_s=MAX_SPEECH_SECONDS)
    return metrics.quality, metrics
