"""Bonus Phase 4: WebSocket streaming endpoint (WS /ws/analyze)."""
from __future__ import annotations

import asyncio
from collections import deque
import time
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
import numpy as np

from app.audio import TARGET_SR, QualityMetrics, extract_speech
from app.inference import PredictionResult, Predictor
from app.models import AnalyzeResponse

RING_BUFFER_SECONDS = 8.0
RING_BUFFER_MAX_SAMPLES = int(RING_BUFFER_SECONDS * TARGET_SR)
TRIGGER_INTERVAL_SECONDS = 1.0
TRIGGER_INTERVAL_SAMPLES = int(TRIGGER_INTERVAL_SECONDS * TARGET_SR)
SPEECH_CAP_SECONDS = 6.0
SMOOTHING_WINDOWS = 3
MAX_CONNECTION_SECONDS = 60.0
MAX_FRAME_BYTES = 64 * 1024  # 64 KB

router = APIRouter()


class _RingBuffer:
    """Fixed-capacity in-memory float32 ring buffer (never persisted)."""

    def __init__(self, max_samples: int = RING_BUFFER_MAX_SAMPLES) -> None:
        self._max_samples = max_samples
        self._buf = np.zeros(max_samples, dtype=np.float32)
        self._write_pos = 0
        self._length = 0

    @property
    def length(self) -> int:
        return self._length

    def append(self, samples: np.ndarray) -> None:
        n = int(samples.size)
        if n <= 0:
            return
        if n >= self._max_samples:
            self._buf[:] = samples[-self._max_samples :]
            self._write_pos = 0
            self._length = self._max_samples
            return

        end_pos = self._write_pos + n
        if end_pos <= self._max_samples:
            self._buf[self._write_pos : end_pos] = samples
        else:
            first = self._max_samples - self._write_pos
            self._buf[self._write_pos :] = samples[:first]
            self._buf[: n - first] = samples[first:]
        self._write_pos = end_pos % self._max_samples
        self._length = min(self._max_samples, self._length + n)

    def snapshot(self) -> np.ndarray:
        if self._length == 0:
            return np.empty(0, dtype=np.float32)
        if self._length < self._max_samples:
            return self._buf[: self._length].copy()
        if self._write_pos == 0:
            return self._buf.copy()
        return np.concatenate((self._buf[self._write_pos :], self._buf[: self._write_pos])).astype(
            np.float32,
            copy=False,
        )

    def clear(self) -> None:
        self._buf.fill(0.0)
        self._buf = np.empty(0, dtype=np.float32)
        self._write_pos = 0
        self._length = 0


def _infer_window(predictor: Predictor, wave: np.ndarray) -> tuple[PredictionResult, QualityMetrics]:
    speech_wave = None
    whisper_future = None
    try:
        whisper_future = predictor.submit_whisper(wave)
        speech_wave, metrics = extract_speech(wave, TARGET_SR, max_speech_s=SPEECH_CAP_SECONDS)
        result = predictor.predict_detailed(
            speech_wave,
            metrics,
            raw_wave=wave,
            whisper_future=whisper_future,
        )
        return result, metrics
    except Exception:
        if whisper_future is not None:
            try:
                whisper_future.result()
            except Exception:
                pass
        raise
    finally:
        whisper_future = None
        speech_wave = None
        wave = None


def _build_ws_payload(
    contact_id: str,
    attrs: dict,
    processing_ms: int,
    quality: str,
    partial: bool,
) -> dict:
    body = AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
    ).model_dump()
    body["partial"] = partial
    return body


@router.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket) -> None:
    await websocket.accept()
    predictor: Predictor | None = getattr(websocket.app.state, "predictor", None)
    contact_id = str(uuid.uuid4())

    if predictor is None:
        payload = AnalyzeResponse(contact_id=contact_id, audio_quality="insufficient").model_dump()
        payload["partial"] = False
        await websocket.send_json(payload)
        await websocket.close(code=1013)
        return

    ring_buf = _RingBuffer(RING_BUFFER_MAX_SAMPLES)
    gender_history: deque[np.ndarray] = deque(maxlen=SMOOTHING_WINDOWS)
    lang_history: deque[np.ndarray] = deque(maxlen=SMOOTHING_WINDOWS)
    en_prob_history: deque[float] = deque(maxlen=SMOOTHING_WINDOWS)
    send_lock = asyncio.Lock()

    loop = asyncio.get_running_loop()
    deadline = loop.time() + MAX_CONNECTION_SECONDS
    samples_since_trigger = 0
    total_samples_received = 0
    last_inferred_samples = 0
    last_quality = "insufficient"
    last_attrs = None
    inflight_task: asyncio.Task | None = None
    stopped = False
    disconnected = False
    oversize_rejected = False

    async def _run_and_send(snapshot: np.ndarray, snapshot_total_samples: int, is_partial: bool) -> None:
        nonlocal last_inferred_samples, last_quality, last_attrs
        t0 = time.perf_counter()
        try:
            result, metrics = await run_in_threadpool(_infer_window, predictor, snapshot)
        finally:
            snapshot = None

        processing_ms = int((time.perf_counter() - t0) * 1000)

        async with send_lock:
            if is_partial and stopped:
                return

            last_inferred_samples = max(last_inferred_samples, snapshot_total_samples)
            last_quality = metrics.quality

            if metrics.quality != "insufficient":
                gender_history.append(result.gender_probs)
                lang_history.append(result.language_probs)
                en_prob_history.append(result.en_prob)
                avg_gender = np.mean(list(gender_history), axis=0)
                avg_lang = np.mean(list(lang_history), axis=0)
                avg_en = float(np.mean(list(en_prob_history)))
                attrs = predictor.apply_thresholds(
                    avg_gender,
                    avg_lang,
                    metrics.quality,
                    en_prob=avg_en,
                )
            else:
                attrs = predictor.apply_thresholds(
                    result.gender_probs,
                    result.language_probs,
                    "insufficient",
                    en_prob=0.0,
                )

            last_attrs = attrs
            payload = _build_ws_payload(
                contact_id=contact_id,
                attrs=attrs,
                processing_ms=processing_ms,
                quality=metrics.quality,
                partial=is_partial,
            )
            await websocket.send_json(payload)

    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                stopped = True
                break

            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=remaining)
            except asyncio.TimeoutError:
                stopped = True
                break
            except WebSocketDisconnect:
                disconnected = True
                stopped = True
                break

            if msg.get("type") == "websocket.disconnect":
                disconnected = True
                stopped = True
                break

            raw_bytes: bytes | None = msg.get("bytes")
            text: str | None = msg.get("text")
            frame_size = (
                len(raw_bytes)
                if raw_bytes is not None
                else len(text.encode("utf-8")) if text is not None else 0
            )
            if frame_size > MAX_FRAME_BYTES:
                oversize_rejected = True
                stopped = True
                try:
                    await websocket.send_json({"error": "Frame exceeds 64 KB limit."})
                    await websocket.close(code=1009, reason="Frame exceeds 64 KB limit.")
                except Exception:
                    pass
                break

            if text is not None:
                if text.strip().lower() == "stop":
                    stopped = True
                    break
                continue

            if raw_bytes:
                usable = len(raw_bytes) - (len(raw_bytes) % 2)
                if usable > 0:
                    pcm = np.frombuffer(raw_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
                    ring_buf.append(pcm)
                    n_samples = int(pcm.size)
                    samples_since_trigger += n_samples
                    total_samples_received += n_samples

                    if samples_since_trigger >= TRIGGER_INTERVAL_SAMPLES:
                        samples_since_trigger = 0
                        # Skip window if previous inference is still running (no queue).
                        if inflight_task is None or inflight_task.done():
                            snapshot = ring_buf.snapshot()
                            snap_total = total_samples_received
                            inflight_task = asyncio.create_task(
                                _run_and_send(snapshot, snap_total, is_partial=True)
                            )

        if inflight_task is not None:
            try:
                await inflight_task
            except Exception:
                pass

        if not oversize_rejected:
            try:
                if ring_buf.length == 0:
                    payload = AnalyzeResponse(
                        contact_id=contact_id,
                        audio_quality="insufficient",
                        processing_ms=0,
                    ).model_dump()
                    payload["partial"] = False
                    await websocket.send_json(payload)
                elif total_samples_received > last_inferred_samples or last_attrs is None:
                    await _run_and_send(ring_buf.snapshot(), total_samples_received, is_partial=False)
                else:
                    async with send_lock:
                        payload = _build_ws_payload(
                            contact_id=contact_id,
                            attrs=last_attrs,
                            processing_ms=0,
                            quality=last_quality,
                            partial=False,
                        )
                        await websocket.send_json(payload)
            except Exception:
                pass

            if not disconnected:
                try:
                    await websocket.close(code=1000)
                except Exception:
                    pass
    finally:
        stopped = True
        if inflight_task is not None and not inflight_task.done():
            inflight_task.cancel()
            try:
                await inflight_task
            except BaseException:
                pass
        ring_buf.clear()
        gender_history.clear()
        lang_history.clear()
        en_prob_history.clear()
