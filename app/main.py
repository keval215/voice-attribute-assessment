"""FastAPI service for caller attribute inference (gender and spoken language ID).

Privacy: uploaded audio bytes and decoded waveforms exist only in RAM for the
duration of a single request, are never persisted to disk, and are never logged.
All buffer references are explicitly cleared in ``finally`` blocks.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import sys
import time
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from app.audio import (
    AudioDecodeError,
    extract_speech,
    load_audio,
    load_vad_model,
)
from app.inference import Predictor
from app.models import AnalyzeResponse, Attribute
from app.streaming import router as streaming_router

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
READ_CHUNK_BYTES = 256 * 1024
SPEECH_CAP_SECONDS = 6.0
INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"

_logger = logging.getLogger("voice_attr.api")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_handler)
_logger.setLevel(logging.INFO)
_logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    app.state.predictor = None
    load_vad_model()
    app.state.predictor = Predictor()
    app.state.ready = True
    try:
        yield
    finally:
        app.state.ready = False
        app.state.predictor = None


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)
app.include_router(streaming_router)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/healthz")
async def healthz(request: Request):
    ready = bool(
        getattr(request.app.state, "ready", False)
        and getattr(request.app.state, "predictor", None) is not None
    )
    if not ready:
        return JSONResponse(status_code=503, content={"ok": False})
    return {"ok": True}


def _unknown_attributes() -> dict[str, Attribute]:
    return {
        "gender": Attribute(),
        "age_bracket": Attribute(),
        "language": Attribute(),
    }


def _analyze_sync(
    predictor: Predictor,
    raw: bytes,
) -> tuple[dict[str, Attribute], str, dict[str, float], str | None]:
    decode_ms = 0.0
    vad_ms = 0.0
    lid_ms = 0.0
    gender_ms = 0.0
    whisper_ms = 0.0
    wave = None
    speech_wave = None
    whisper_future = None

    try:
        t_dec0 = time.perf_counter()
        wave, sr = load_audio(raw)
        decode_ms = (time.perf_counter() - t_dec0) * 1000.0

        # Launch Whisper language detection immediately on raw audio in parallel with VAD.
        whisper_future = predictor.submit_whisper(wave)

        t_vad0 = time.perf_counter()
        speech_wave, metrics = extract_speech(wave, sr, max_speech_s=SPEECH_CAP_SECONDS)
        vad_ms = (time.perf_counter() - t_vad0) * 1000.0

        result = predictor.predict_detailed(
            speech_wave,
            metrics,
            raw_wave=wave,
            whisper_future=whisper_future,
        )
        lid_ms = result.lid_ms
        gender_ms = result.gender_ms
        whisper_ms = result.whisper_ms
        return (
            result.attributes,
            metrics.quality,
            {
                "decode": round(decode_ms, 2),
                "vad": round(vad_ms, 2),
                "whisper": round(whisper_ms, 2),
                "lid": round(lid_ms, 2),
                "gender": round(gender_ms, 2),
            },
            None,
        )
    except AudioDecodeError:
        return (
            _unknown_attributes(),
            "insufficient",
            {
                "decode": round(decode_ms, 2),
                "vad": round(vad_ms, 2),
                "whisper": 0.0,
                "lid": 0.0,
                "gender": 0.0,
            },
            None,
        )
    except Exception as exc:
        if whisper_future is not None:
            try:
                whisper_future.result()
            except Exception:
                pass
        return (
            _unknown_attributes(),
            "insufficient",
            {
                "decode": round(decode_ms, 2),
                "vad": round(vad_ms, 2),
                "whisper": round(whisper_ms, 2),
                "lid": round(lid_ms, 2),
                "gender": round(gender_ms, 2),
            },
            type(exc).__name__,
        )
    finally:
        whisper_future = None
        wave = None
        speech_wave = None


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, audio: UploadFile = File(...)) -> AnalyzeResponse:
    t0 = time.perf_counter()
    request_id = str(uuid.uuid4())
    buf = bytearray()
    raw: bytes | None = None
    quality = "insufficient"
    attrs = _unknown_attributes()
    timings = {"decode": 0.0, "vad": 0.0, "lid": 0.0, "gender": 0.0}
    error_type: str | None = None

    try:
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit.")
            except ValueError:
                pass

        while True:
            chunk = await audio.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            if len(buf) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Upload exceeds 10 MB limit.")
            buf.extend(chunk)

        raw = bytes(buf)
        buf.clear()

        predictor: Predictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            attrs = _unknown_attributes()
            quality = "insufficient"
        else:
            attrs, quality, timings, error_type = await run_in_threadpool(_analyze_sync, predictor, raw)

        total_ms = int((time.perf_counter() - t0) * 1000)
        timings_log = {**timings, "total": total_ms}
        log_payload: dict[str, object] = {
            "id": request_id,
            "quality": quality,
            "timings_ms": timings_log,
        }
        if error_type is not None:
            log_payload["error"] = error_type
        _logger.info(json.dumps(log_payload, separators=(",", ":")))

        return AnalyzeResponse(
            contact_id=request_id,
            gender=attrs["gender"],
            age_bracket=attrs["age_bracket"],
            language=attrs["language"],
            processing_ms=total_ms,
            audio_quality=quality,
        )
    finally:
        buf.clear()
        raw = None
        await audio.close()
