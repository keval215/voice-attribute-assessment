"""Unit and integration tests for Phase 4: WebSocket streaming (app/streaming.py)."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import time
import wave

from fastapi.testclient import TestClient
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from app.audio import TARGET_SR
from app.main import app
import app.streaming as streaming_mod
from app.streaming import MAX_FRAME_BYTES, _RingBuffer

EXPECTED_WS_KEYS = {
    "contact_id",
    "gender",
    "age_bracket",
    "language",
    "processing_ms",
    "audio_quality",
    "partial",
}


def _make_pcm16_frames(samples: np.ndarray, chunk_samples: int = 8000) -> list[bytes]:
    pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    raw = pcm16.tobytes()
    step = chunk_samples * 2
    return [raw[i : i + step] for i in range(0, len(raw), step)]


def _synthesize_tts_pcm16(tmp_path: Path) -> np.ndarray | None:
    if shutil.which("powershell") is None:
        return None
    out_wav = tmp_path / "ws_tts.wav"
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{out_wav}'); "
        "$s.Speak('Hello, testing streaming voice attribute detection over WebSocket.'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, timeout=15)
    if proc.returncode != 0 or not out_wav.is_file():
        return None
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
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ],
        input=out_wav.read_bytes(),
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0


@pytest.fixture(scope="module")
def client() -> TestClient:
    try:
        with TestClient(app) as c:
            yield c
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"App startup failed: {exc}")


def test_ring_buffer_wraparound_and_clear() -> None:
    rb = _RingBuffer(max_samples=10)
    rb.append(np.arange(6, dtype=np.float32))
    rb.append(np.arange(6, 14, dtype=np.float32))
    assert rb.length == 10
    assert np.array_equal(rb.snapshot(), np.arange(4, 14, dtype=np.float32))
    rb.clear()
    assert rb.length == 0
    assert rb.snapshot().size == 0


def test_ws_streaming_frames_and_stop(client: TestClient, tmp_path: Path) -> None:
    tts_wave = _synthesize_tts_pcm16(tmp_path)
    if tts_wave is None:
        # Fall back to synthetic 3.2 s waveform so WS protocol + partials still get tested.
        t = np.linspace(0, 3.2, int(3.2 * TARGET_SR), endpoint=False, dtype=np.float32)
        wave_in = 0.1 * np.sin(2 * np.pi * 220.0 * t)
    else:
        wave_in = tts_wave

    # Send 0.5 s chunks (16 KB each < 64 KB) with pauses so >=1 partial window completes before "stop".
    frames = _make_pcm16_frames(wave_in, chunk_samples=TARGET_SR // 2)
    messages: list[dict] = []

    with client.websocket_connect("/ws/analyze") as ws:
        for i, frame in enumerate(frames):
            ws.send_bytes(frame)
            # Every 1 s (2 chunks), allow background inference task to run and emit partial.
            if (i + 1) % 2 == 0:
                time.sleep(0.45)
        ws.send_text("stop")

        while True:
            try:
                messages.append(ws.receive_json())
            except WebSocketDisconnect:
                break

    assert len(messages) >= 2
    for msg in messages:
        assert set(msg.keys()) == EXPECTED_WS_KEYS
        assert msg["audio_quality"] in {"good", "degraded", "insufficient"}

    partials = [m for m in messages if m["partial"] is True]
    finals = [m for m in messages if m["partial"] is False]
    assert len(partials) >= 1
    assert len(finals) == 1
    assert messages[-1]["partial"] is False

    if tts_wave is not None:
        assert finals[0]["audio_quality"] in {"good", "degraded"}
        assert finals[0]["language"]["prediction"] == "en"


def test_ws_rejects_oversize_frame(client: TestClient) -> None:
    oversize_frame = b"\x00" * (MAX_FRAME_BYTES + 2)
    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(oversize_frame)
        err = ws.receive_json()
        assert "error" in err
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1009


def test_ws_enforces_connection_time_limit(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(streaming_mod, "MAX_CONNECTION_SECONDS", 0.2)
    frame = b"\x00" * (TARGET_SR // 2 * 2)  # 0.5 s silence (< 64 KB)

    messages: list[dict] = []
    with client.websocket_connect("/ws/analyze") as ws:
        ws.send_bytes(frame)
        # Wait past the 0.2 s limit without sending "stop".
        while True:
            try:
                messages.append(ws.receive_json())
            except WebSocketDisconnect:
                break

    assert len(messages) >= 1
    assert messages[-1]["partial"] is False
    assert set(messages[-1].keys()) == EXPECTED_WS_KEYS
