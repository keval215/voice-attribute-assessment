"""API tests and 20-request latency benchmark for Phase 3 (app/main.py)."""
from __future__ import annotations

import io
from pathlib import Path
import shutil
import statistics
import subprocess
import time
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.audio import TARGET_SR
from app.main import MAX_UPLOAD_BYTES, app

EXPECTED_TOP_KEYS = {
    "contact_id",
    "gender",
    "age_bracket",
    "language",
    "processing_ms",
    "audio_quality",
}
EXPECTED_ATTR_KEYS = {"prediction", "confidence"}


def _make_wav_bytes(samples: np.ndarray, sr: int = TARGET_SR) -> bytes:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _synthesize_5s_tts_wav(tmp_path: Path) -> bytes | None:
    if shutil.which("powershell") is None:
        return None
    out_wav = tmp_path / "tts_5s.wav"
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{out_wav}'); "
        "$s.Speak('Hello, this is a five second English voice test for the caller attribute API.'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", script],
        capture_output=True,
        timeout=15,
    )
    if proc.returncode != 0 or not out_wav.is_file():
        return None

    # Pad or trim to exactly 5.0 seconds at 16 kHz mono WAV.
    with wave.open(str(out_wav), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    if nch > 1:
        raw = raw.reshape(-1, nch).mean(axis=1).astype(np.int16)
    if sr != TARGET_SR:
        # Resample via ffmpeg pipe for exact 16 kHz 5.0 s clip.
        p = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                str(TARGET_SR),
                "-t",
                "5",
                "-f",
                "wav",
                "pipe:1",
            ],
            input=out_wav.read_bytes(),
            capture_output=True,
            check=True,
        )
        return p.stdout
    target_len = 5 * TARGET_SR
    if raw.size < target_len:
        raw = np.pad(raw, (0, target_len - raw.size))
    else:
        raw = raw[:target_len]
    return _make_wav_bytes(raw.astype(np.float32) / 32768.0, TARGET_SR)


def _assert_contract_shape(body: dict) -> None:
    assert set(body.keys()) == EXPECTED_TOP_KEYS
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}
    assert isinstance(body["processing_ms"], int) and body["processing_ms"] >= 0
    for key in ("gender", "age_bracket", "language"):
        assert set(body[key].keys()) == EXPECTED_ATTR_KEYS
        assert isinstance(body[key]["prediction"], str)
        assert isinstance(body[key]["confidence"], (int, float))


@pytest.fixture(scope="module")
def client() -> TestClient:
    try:
        with TestClient(app) as c:
            yield c
    except Exception as exc:  # pragma: no cover - skip if offline/weights unavailable
        pytest.skip(f"App startup failed (model weights unavailable?): {exc}")


def test_healthz_not_ready_before_lifespan() -> None:
    # Without entering the TestClient context manager, lifespan has not run.
    app.state.ready = False
    app.state.predictor = None
    unstarted = TestClient(app)
    res = unstarted.get("/healthz")
    assert res.status_code == 503
    assert res.json() == {"ok": False}


def test_index_serves_ui(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "Record" in html
    assert "Upload file" in html
    assert "Live" in html
    assert "Speak for 5+ seconds in a quiet place for best results." in html


def test_healthz_ok_after_startup(client: TestClient) -> None:
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json() == {"ok": True}


def test_analyze_silence_returns_insufficient_and_contract(client: TestClient) -> None:
    wav_bytes = _make_wav_bytes(np.zeros(2 * TARGET_SR, dtype=np.float32))
    res = client.post("/analyze", files={"audio": ("silence.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "insufficient"
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_garbage_returns_200_insufficient(client: TestClient) -> None:
    res = client.post(
        "/analyze",
        files={"audio": ("garbage.bin", b"not-valid-audio-bytes-!@#$%^&*()", "application/octet-stream")},
    )
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "insufficient"
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}


def test_analyze_oversize_returns_413(client: TestClient) -> None:
    oversize = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    res = client.post("/analyze", files={"audio": ("big.wav", oversize, "audio/wav")})
    assert res.status_code == 413


def test_analyze_short_0_5s_clip_returns_insufficient(client: TestClient) -> None:
    t = np.linspace(0, 0.5, int(0.5 * TARGET_SR), endpoint=False, dtype=np.float32)
    clip = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    wav_bytes = _make_wav_bytes(clip)
    res = client.post("/analyze", files={"audio": ("short.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "insufficient"


def test_analyze_noisy_clip_is_not_good(client: TestClient) -> None:
    rng = np.random.default_rng(7)
    noisy = np.clip(0.35 * rng.standard_normal(4 * TARGET_SR), -1.0, 1.0).astype(np.float32)
    wav_bytes = _make_wav_bytes(noisy)
    res = client.post("/analyze", files={"audio": ("noisy.wav", wav_bytes, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] != "good"


def test_analyze_sample_wav_if_present(client: TestClient) -> None:
    sample_path = Path("samples/sample.wav")
    if not sample_path.is_file():
        pytest.skip("samples/sample.wav not present")
    with sample_path.open("rb") as fh:
        res = client.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)


def test_analyze_unexpected_exception_logs_class_name_only(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    import app.main as main_mod

    def _boom(_raw: bytes):
        raise RuntimeError("sensitive_secret_filename_or_payload")

    monkeypatch.setattr(main_mod, "load_audio", _boom)

    records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    handler = _CaptureHandler()
    logger = logging.getLogger("voice_attr.api")
    logger.addHandler(handler)
    try:
        res = client.post("/analyze", files={"audio": ("secret.wav", b"RIFF1234", "audio/wav")})
    finally:
        logger.removeHandler(handler)

    assert res.status_code == 200
    body = res.json()
    _assert_contract_shape(body)
    assert body["audio_quality"] == "insufficient"
    assert len(records) == 1
    assert '"error":"RuntimeError"' in records[0]
    assert "sensitive_secret_filename_or_payload" not in records[0]
    assert "secret.wav" not in records[0]


def test_analyze_5s_clip_latency_20_requests(client: TestClient, tmp_path: Path) -> None:
    wav_bytes = _synthesize_5s_tts_wav(tmp_path)
    if wav_bytes is None:
        pytest.skip("Windows System.Speech TTS unavailable for 5s latency benchmark")

    proc_ms_list: list[int] = []
    wall_ms_list: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        res = client.post("/analyze", files={"audio": ("speech_5s.wav", wav_bytes, "audio/wav")})
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert res.status_code == 200
        body = res.json()
        _assert_contract_shape(body)
        assert body["audio_quality"] in {"good", "degraded"}
        assert body["language"]["prediction"] == "en"
        proc_ms_list.append(body["processing_ms"])
        wall_ms_list.append(wall_ms)

    med_proc = statistics.median(proc_ms_list)
    med_wall = statistics.median(wall_ms_list)
    p95_proc = sorted(proc_ms_list)[int(0.95 * len(proc_ms_list)) - 1]
    print(
        f"\n[20 requests, 5s clip] median processing_ms={med_proc:.1f} ms | "
        f"p95 processing_ms={p95_proc} ms | median client wall={med_wall:.1f} ms"
    )
