"""Unit and latency tests for Predictor (language hybrid + gender SVM)."""
from __future__ import annotations

from pathlib import Path
import shutil
import statistics
import subprocess
import time

import numpy as np
import pytest

from app.audio import QualityMetrics, TARGET_SR, extract_speech, load_audio
from app.inference import (
    DEGRADED_CONFIDENCE_MULTIPLIER,
    GENDER_CONFIDENCE_THRESHOLD,
    LANGUAGE_ALLOWLIST,
    LANGUAGE_CONFIDENCE_THRESHOLD,
    Predictor,
)


def _make_stub_predictor() -> Predictor:
    """Create a lightweight Predictor instance without loading weights."""
    stub = Predictor.__new__(Predictor)
    stub.language_codes = [*LANGUAGE_ALLOWLIST, "nn", "ja"]
    stub._init_allowlist(stub.language_codes)
    return stub


def test_no_model_whisper_en_rule_and_degraded_multiplier() -> None:
    stub = _make_stub_predictor()
    gender_probs = np.array([0.1, 0.9], dtype=np.float32)

    # Even if VoxLingua prefers 'hi', Whisper P(en) >= 0.5 selects 'en' with confidence P(en).
    lang_probs = np.zeros(len(stub.language_codes), dtype=np.float32)
    lang_probs[stub.language_codes.index("hi")] = 0.90
    lang_probs[stub.language_codes.index("en")] = 0.10

    good = stub.apply_thresholds(gender_probs, lang_probs, "good", en_prob=0.82)
    assert good["language"].prediction == "en"
    assert good["language"].confidence == pytest.approx(0.82, abs=1e-4)
    assert good["gender"].prediction == "male"
    assert good["gender"].confidence == pytest.approx(0.90, abs=1e-4)

    # Degraded quality scales Whisper P(en) and gender confidence by 0.85.
    degraded = stub.apply_thresholds(gender_probs, lang_probs, "degraded", en_prob=0.80)
    assert degraded["language"].prediction == "en"
    assert degraded["language"].confidence == pytest.approx(0.80 * DEGRADED_CONFIDENCE_MULTIPLIER, abs=1e-4)
    assert degraded["gender"].prediction == "male"
    assert degraded["gender"].confidence == pytest.approx(0.90 * DEGRADED_CONFIDENCE_MULTIPLIER, abs=1e-4)

    # P(en) < 0.5 falls back to VoxLingua + allowlist.
    fallback = stub.apply_thresholds(gender_probs, lang_probs, "good", en_prob=0.49)
    assert fallback["language"].prediction == "hi"
    assert fallback["language"].confidence == pytest.approx(0.90, abs=1e-4)


def test_no_model_hindi_urdu_merge_and_allowlist_rules() -> None:
    stub = _make_stub_predictor()
    gender_probs = np.array([0.85, 0.15], dtype=np.float32)

    # Neither 'hi' (0.30) nor 'ur' (0.28) alone reaches 0.50, and 'ta' is 0.42.
    # Merging ur -> hi produces hi = 0.58 >= 0.50 and reports 'hi'.
    lang_probs = np.zeros(len(stub.language_codes), dtype=np.float32)
    lang_probs[stub.language_codes.index("hi")] = 0.30
    lang_probs[stub.language_codes.index("ur")] = 0.28
    lang_probs[stub.language_codes.index("ta")] = 0.42

    attrs = stub.apply_thresholds(gender_probs, lang_probs, "good", en_prob=0.10)
    assert attrs["language"].prediction == "hi"
    assert attrs["language"].confidence == pytest.approx(0.58, abs=1e-4)
    assert attrs["gender"].prediction == "female"

    # Degraded multiplier (0.58 * 0.85 = 0.493 < 0.50) pushes merged 'hi' below threshold -> unknown.
    degraded = stub.apply_thresholds(gender_probs, lang_probs, "degraded", en_prob=0.10)
    assert degraded["language"].prediction == "unknown"
    assert degraded["language"].confidence == pytest.approx(0.58 * DEGRADED_CONFIDENCE_MULTIPLIER, abs=1e-4)

    # Pure Urdu (0.75) also merges into 'hi' and reports 'hi'.
    ur_only = np.zeros(len(stub.language_codes), dtype=np.float32)
    ur_only[stub.language_codes.index("ur")] = 0.75
    ur_only[stub.language_codes.index("en")] = 0.25
    ur_res = stub.apply_thresholds(gender_probs, ur_only, "good", en_prob=0.05)
    assert ur_res["language"].prediction == "hi"
    assert ur_res["language"].confidence == pytest.approx(0.75, abs=1e-4)


def test_no_model_insufficient_and_allowlist_mass_gate() -> None:
    stub = _make_stub_predictor()
    gender_probs = np.array([0.1, 0.9], dtype=np.float32)
    lang_probs = np.zeros(len(stub.language_codes), dtype=np.float32)
    lang_probs[stub.language_codes.index("nn")] = 0.80
    lang_probs[stub.language_codes.index("hi")] = 0.15
    lang_probs[stub.language_codes.index("en")] = 0.05

    # Original allowlist mass = 0.20 < 0.30 -> unknown (0.0) when en_prob < 0.5.
    low_mass = stub.apply_thresholds(gender_probs, lang_probs, "good", en_prob=0.10)
    assert low_mass["language"].prediction == "unknown"
    assert low_mass["language"].confidence == 0.0

    # Insufficient quality -> everything unknown (0.0).
    insuff = stub.apply_thresholds(gender_probs, lang_probs, "insufficient", en_prob=0.99)
    assert insuff["gender"].prediction == "unknown"
    assert insuff["gender"].confidence == 0.0
    assert insuff["language"].prediction == "unknown"
    assert insuff["language"].confidence == 0.0
    assert insuff["age_bracket"].prediction == "unknown"
    assert insuff["age_bracket"].confidence == 0.0


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    try:
        return Predictor()
    except Exception as exc:  # pragma: no cover - skip if offline/weights unavailable
        pytest.skip(f"Model weights unavailable: {exc}")


def _synthesize_5s_tts_wav(tmp_path: Path) -> bytes | None:
    if shutil.which("powershell") is None:
        return None
    out_wav = tmp_path / "tts_5s.wav"
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{out_wav}'); "
        "$s.Speak('Hello, this is a five second English voice test for caller attribute inference.'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        timeout=15,
    )
    if proc.returncode != 0 or not out_wav.is_file():
        return None
    return out_wav.read_bytes()


def test_real_model_allowlist_renormalization(predictor: Predictor) -> None:
    lang_probs = np.zeros(len(predictor.language_codes), dtype=np.float32)
    lang_probs[predictor.language_codes.index("nn")] = 0.60
    lang_probs[predictor.language_codes.index("hi")] = 0.32
    lang_probs[predictor.language_codes.index("en")] = 0.08

    gender_probs = np.array([0.1, 0.9], dtype=np.float32)
    attrs = predictor.apply_thresholds(gender_probs, lang_probs, "good", en_prob=0.10)
    assert attrs["language"].prediction == "hi"
    assert attrs["language"].confidence == pytest.approx(0.8, abs=1e-4)


def test_tts_clip_prediction_and_5s_latency(predictor: Predictor, tmp_path: Path) -> None:
    wav_bytes = _synthesize_5s_tts_wav(tmp_path)
    if wav_bytes is None:
        pytest.skip("Windows System.Speech TTS unavailable in this environment")

    wave, sr = load_audio(wav_bytes)
    speech_wave, metrics = extract_speech(wave, sr)
    assert metrics.quality in {"good", "degraded"}

    result = predictor.predict_detailed(speech_wave, metrics, raw_wave=wave)
    attrs = result.attributes
    assert attrs["gender"].prediction in {"male", "female"}
    assert attrs["gender"].confidence >= GENDER_CONFIDENCE_THRESHOLD
    assert attrs["language"].prediction == "en"
    assert attrs["language"].confidence >= LANGUAGE_CONFIDENCE_THRESHOLD
    assert attrs["age_bracket"].prediction == "unknown"
    assert attrs["age_bracket"].confidence == 0.0
    assert result.en_prob >= 0.5

    five_sec = np.resize(speech_wave, 5 * TARGET_SR).astype(np.float32, copy=False)
    five_sec_metrics = QualityMetrics(
        quality="good",
        total_duration_s=5.0,
        speech_duration_s=5.0,
        snr_db=40.0,
        clipping_ratio=0.0,
        speech_segments=1,
    )

    lid_times: list[float] = []
    gender_times: list[float] = []
    whisper_times: list[float] = []
    wall_times: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        r = predictor.predict_detailed(five_sec, five_sec_metrics, raw_wave=five_sec)
        wall_times.append((time.perf_counter() - t0) * 1000.0)
        lid_times.append(r.lid_ms)
        gender_times.append(r.gender_ms)
        whisper_times.append(r.whisper_ms)

    print(
        f"\n[5s clip median latency] whisper={statistics.median(whisper_times):.1f} ms | "
        f"language={statistics.median(lid_times):.1f} ms | "
        f"gender={statistics.median(gender_times):.1f} ms | "
        f"wall={statistics.median(wall_times):.1f} ms"
    )
