# Caller Attribute Inference — Dialflo Engineering Assessment

Thanks for taking the time. This is a **hands-on, AI-assisted build**.

---

## Background

To personalize a voice AI call, our agents need to infer **caller attributes from audio alone**, with no prior data about the contact. Your task is a backend service that takes caller audio and returns an estimated attribute, with a confidence score.

## Your task

**Pick ONE** of these to implement well:

1. **Gender** — `male | female | unknown`
2. **Age bracket** — `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language / accent** — best-effort language or accent of the speaker

Build a service around the attribute you chose:

- **Task 1 — Audio ingestion.** Accept audio over HTTP (`multipart` upload is fine). Handle real-world conditions: noisy environments, compressed codecs.
- **Task 2 — Inference.** Estimate your chosen attribute from the audio. Any approach: a pretrained model, acoustic feature extraction, or a hybrid pipeline. Reason about your choice.
- **Task 3 — API.** Expose a clean `POST /analyze` returning the contract below, with a confidence score and an `audio_quality` flag. Low-latency enough for real-time calls.
- **Task 4 — A simple UI.** A small page where someone can **record or upload audio and see the prediction + confidence**. Wire it front-to-back. Keep it minimal — function over polish.
- **Task 5 — Reliability & ops.** Fail gracefully, add basic logging/timing, and containerize (`docker compose up` should work with only public model weights).

### API contract

`POST /analyze` — multipart audio upload. Return the attribute you implemented; leave the others as `"unknown"`.

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.87 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.63 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.5 },
  "processing_ms": 142,
  "audio_quality": "good|degraded|insufficient"
}
```

## Constraints & considerations

**Time:** up to **6 hours**\
· **AI:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) routed through a key we give you (see [SETUP.md](https://github.com/digicrowapp/voice-attribute-assessment/blob/main/SETUP.md)).\
Use it however you'd actually work.

- **Real-world audio** — calls have background, road, and environmental noise. Degrade gracefully and surface `audio_quality` rather than silently returning garbage.
- **Latency** — aim for end-to-end inference under **500ms** on a 5-second chunk.
- **Privacy** — treat audio as PII; don't persist it beyond the request. Note how you ensure that.
- **Portability** — runs via `docker compose up` with no external deps beyond public model weights.

## Bonus

- **Real-time streaming** — a WebSocket endpoint emitting progressive predictions as chunks arrive.
- **A second attribute** — add one of the other two.
- **Eval harness** — a script that runs your model against a public dataset (e.g. Mozilla Common Voice) and prints accuracy + confidence calibration.

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.

## What's here

```
app/
  main.py        FastAPI skeleton — POST /analyze returning the contract (stubbed)
  inference.py   predict() — IMPLEMENT your chosen attribute here
  audio.py       audio loading/decoding helpers (stubs)
tests/
  test_analyze.py  a stub test to extend
samples/
  README.md      how to grab a sample audio clip (we don't ship audio)
Dockerfile, docker-compose.yml, requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # on :8000
# then POST an audio file to /analyze, and build your UI against it
```

## Suggested tools

`pyannote.audio` · `SpeechBrain` · `openSMILE` · `librosa` · `Whisper` · `FastAPI` · `ffmpeg` · Mozilla Common Voice · VoxCeleb — but use anything you like.

## A note

**Use the provided key** (see `SETUP.md`) for your AI usage.

Good luck, and have fun with it.

---

## Implementation

Implemented attributes: **gender** (`male | female | unknown`) and **language** (spoken language ISO code from a 17-language allowlist, or `unknown`). `age_bracket` is always `"unknown"`. Includes the bonus **WebSocket streaming** endpoint (`WS /ws/analyze`) and a plain HTML+JS UI at `/`.

### Architecture

1. Client sends audio via `POST /analyze` (multipart upload <= 10 MB) or `WS /ws/analyze` (16 kHz mono PCM16 frames <= 64 KB).
2. `ffmpeg` decodes uploaded containers (`wav`, `mp3`, `webm/opus`, `ogg`, `m4a`, `8 kHz` phone WAV) over `stdin`/`stdout` pipes to 16 kHz mono `float32` (capped at 30 s).
3. Immediately after decode, `faster-whisper-tiny` starts language detection on the raw audio (up to 10 s) in parallel with Silero VAD (ONNX, `threshold=0.35`, `min_speech_duration_ms=150`, `min_silence_duration_ms=300`, `speech_pad_ms=150`).
4. `Predictor` runs Whisper tiny (`int8`, 3 CPU threads), VoxLingua107 (up to 4 s speech, 3 torch threads), and VoxCeleb speaker embeddings -> SVM (first 3 s speech) concurrently in a 3-worker pool.
5. Language uses Whisper `P(en) >= 0.5` first, otherwise VoxLingua107 with Hindi+Urdu merged into `hi`, allowlist mass gating (`< 0.30` -> `unknown`), `0.85x` degraded scaling, and abstain thresholds.
6. WebSocket streaming keeps an 8 s in-memory ring buffer, runs VAD + `Predictor` every ~1 s (skipping if busy), and averages probabilities (`gender_probs`, `language_probs`, `en_prob`) over the last 3 valid windows.

**Why the language hybrid?** `Systran/faster-whisper-tiny` is strong at recognizing English (including accented and conversational English) directly from raw audio without waiting on VAD, whereas `VoxLingua107` covers Indian and regional languages (`hi`, `bn`, `ta`, `te`, `mr`, `gu`, `kn`, `ml`, `pa`, `ur`, `as`, `ne`, etc.) much better than Whisper tiny. Combining Whisper's `P(en) >= 0.5` gate with VoxLingua107's allowlist fallback—and running Whisper in parallel with VAD + ECAPA—captures both strengths while staying under the CPU latency budget.

### Approach and alternatives considered

- **Gender (`spkrec-ecapa-voxceleb` + SVM):** Chosen because it is small, fast on CPU, Apache-2.0 licensed, and provides a signed margin for confidence calibration (`sigmoid(2 * margin)`). Alternatives rejected:
  - *Pitch (F0) threshold:* cheap, but degrades sharply under background noise and narrowband telephone audio.
  - *Fine-tuned wav2vec2:* ~1.2 GB footprint and non-commercial license.
  - *Cloud or audio-LLM APIs:* sends caller audio off-machine, adds network latency, and violates the public-weights-only constraint.
- **Language (Whisper-tiny English gate + VoxLingua107 allowlist):** Chosen to balance English recall against Indian-language coverage on CPU. In a small comparison on 7 recorded clips (6 English, 1 Hindi, single speaker — *a small single-speaker sanity check, not a benchmark*):
  - *VoxLingua107 alone:* 2/6 English; *Whisper tiny:* 4/6 English; *Whisper base:* 5/6 English (~450 ms, too slow alongside the other models); *Anuvani-LID:* 1/6 English (always selects an Indian language).
  - Whisper predicted Urdu on the Hindi clip while VoxLingua predicted Hindi, motivating the `ur -> hi` probability merge.
- **Classifiers over ASR + text:** Acoustic classifiers run faster on CPU and avoid generating or holding a transcript.
- **Abstaining (`"unknown"`):** Closed-set classifiers always pick a class, so low-confidence or low-allowlist-mass predictions return `"unknown"` rather than a forced guess.
- **Evaluation limits:** Not evaluated on 8 kHz phone audio, Gujarati, or Hinglish; no eval harness was built.

### How to run

**Docker Compose (recommended, offline weights baked into image):**
```bash
docker compose up --build
```
The container runs as a non-root user with `read_only: true`, `tmpfs` mounted at `/tmp`, `HF_HUB_OFFLINE=1`, and a Python `urllib` healthcheck on `/healthz` (`start_period: 90s`).

**Local run:**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python scripts/download_models.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000/` for the browser UI (`Record`, `Upload file`, and `Live`).

**Tests:**
```bash
pytest -v tests/
```

### API & WebSocket contract

- `GET /` — serves `app/static/index.html`.
- `GET /healthz` — returns `200 {"ok": true}` once VAD and both models are loaded (`503 {"ok": false}` during startup).
- `POST /analyze` — multipart field `audio` (max 10 MB; larger uploads return `413`). Bad/corrupt uploads return HTTP `200` with `audio_quality: "insufficient"` and all attributes `"unknown"` (`0.0`):
  ```json
  {
    "contact_id": "uuid",
    "gender":      { "prediction": "male|female|unknown", "confidence": 0.90 },
    "age_bracket": { "prediction": "unknown", "confidence": 0.0 },
    "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.99 },
    "processing_ms": 356,
    "audio_quality": "good|degraded|insufficient"
  }
  ```
- `WS /ws/analyze` — client sends binary frames (<= 64 KB) of 16 kHz mono PCM16 (`int16` LE) and text `"stop"` to finish (60 s max connection). Server emits the same JSON contract plus `"partial": true` every ~1 s of new audio and `"partial": false` on `"stop"` or disconnect.

### Models & licenses

| Component | Source | License | Purpose |
|---|---|---|---|
| Silero VAD | [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) (bundled ONNX) | MIT | Voice activity detection & speech/noise energy segmentation |
| Whisper tiny (EN gate) | [`Systran/faster-whisper-tiny`](https://huggingface.co/Systran/faster-whisper-tiny) (`int8`) | MIT | Fast English probability (`P(en)`) detection on raw audio |
| Language ID | [`speechbrain/lang-id-voxlingua107-ecapa`](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) | Apache-2.0 | Spoken language fallback classification (ISO code only) |
| Speaker embedding | [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 | 192-d speaker embedding extraction |
| Gender classifier | [`griko/gender_cls_svm_ecapa_voxceleb`](https://huggingface.co/griko/gender_cls_svm_ecapa_voxceleb) | Apache-2.0 | `StandardScaler` + SVM (`scikit-learn==1.5.2`) |

### Quality rules & thresholds

- **Audio quality (`audio_quality`)** (judged on full decoded clip up to 30 s):
  - `insufficient`: decode failure or `< 1.0 s` of detected speech -> all attributes `"unknown"` (`0.0`).
  - `degraded`: `< 2.5 s` of speech, or estimated SNR `< 10 dB` (speech-frame vs non-speech-frame energy), or clipping `> 1%` of samples (`|x| >= 0.99`) -> raw confidences multiplied by `0.85` before thresholding.
  - `good`: otherwise.
- **Inference thresholds (`app/inference.py`)**:
  - Gender confidence = `sigmoid(2 * svm_margin)`; returns `"unknown"` if `< 0.65`.
  - Language ID hybrid: if Whisper `P(en) >= 0.5`, returns `"en"` with confidence `P(en)` (`x0.85` if `degraded`). Otherwise merges `"ur"` probability into `"hi"` on `LANGUAGE_ALLOWLIST` (`en, hi, bn, ta, te, mr, gu, kn, ml, pa, ur, as, ne, es, fr, de, ar`). If original probability mass on the allowlist is `< 0.30`, returns `"unknown"` (`0.0`); otherwise returns `"unknown"` if renormalized confidence `< 0.50`.

### Measured latency (real HTTP against running `uvicorn` on CPU)

Measured over 20 warm `POST /analyze` requests against `uvicorn app.main:app` over TCP (`127.0.0.1`) using a 5.0 s 16 kHz WAV speech clip (`HF_HUB_OFFLINE=1`, `torch` 3 threads, Whisper `int8` 3 threads, VoxLingua cap lowered from 6 s to 4 s):

| Stage / Metric | Median | p95 | Notes |
|---|---|---|---|
| `decode` (`ffmpeg` pipe) | 33.8 ms | 35.9 ms | In-memory `stdin`/`stdout` decode to 16 kHz f32le |
| `vad` (Silero VAD ONNX) | 42.6 ms | 45.7 ms | Runs in parallel with Whisper |
| `whisper` (`faster-whisper-tiny`) | 322.6 ms | 341.7 ms | Runs on raw audio (<= 10 s) starting right after decode |
| `lid` (VoxLingua107, <= 4.0 s) | 301.8 ms | 322.9 ms | Parallel ECAPA-TDNN |
| `gender` (VoxCeleb + SVM, <= 3.0 s) | 330.5 ms | 345.0 ms | Parallel ECAPA-TDNN + SVM |
| Server `processing_ms` | **409.0 ms** | **429.0 ms** | Full request end-to-end inside FastAPI |
| Real HTTP RTT | **412.7 ms** | **431.6 ms** | Over TCP via `httpx.Client` |

### Privacy guarantee

- Uploaded audio and WebSocket PCM16 frames stay strictly in RAM (`bytearray` / NumPy ring buffer) and are never written to disk by application code; `ffmpeg` runs with `pipe:0`/`pipe:1` only.
- Request handlers and WebSocket connections clear buffer and waveform references in `finally` blocks; structured JSON logs emit only `id`, `quality`, stage timings, and (on unexpected errors) exception class name — never audio bytes or filenames.
- The browser UI does not log audio or persist recordings in `localStorage`, `sessionStorage`, or `IndexedDB`, and stops microphone tracks immediately when recording/streaming ends.
- Note: Starlette's `UploadFile` (`SpooledTemporaryFile`) holds uploads <= 1 MB in memory and may spool larger multipart uploads (1–10 MB) to the OS temp directory (`TMPDIR=/tmp`); in `docker-compose.yml`, `/tmp` is mounted as an in-memory `tmpfs` and deleted when `audio.close()` runs in the `finally` block.

### Known limits

- **8 kHz phone audio**: narrowband telephony removes > 4 kHz spectral detail and lowers both language ID and speaker-embedding accuracy compared to 16 kHz wideband audio.
- **Short clips & accented English**: language ID accuracy drops on utterances shorter than ~2–3 s and may confuse heavily accented English with closely related regional languages.
- **Hindi / Urdu merge**: acoustically overlapping Hindi and Urdu probabilities are merged before argmax and both are reported as `"hi"`.
- **Perceived binary gender**: the VoxCeleb SVM classifier models binary perceived voice characteristics (`male` | `female`) and uses `"unknown"` (`confidence < 0.65`) as an abstain option rather than a comprehensive model of speaker identity.

