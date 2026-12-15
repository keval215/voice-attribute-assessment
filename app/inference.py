"""Caller attribute inference (gender and spoken language ID) using CPU-only models."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time

from faster_whisper import WhisperModel
from huggingface_hub import hf_hub_download, snapshot_download
import joblib
import numpy as np
import pandas as pd
from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy
import torch

from app.audio import QualityMetrics, TARGET_SR
from app.models import Attribute

TORCH_NUM_THREADS = 3
WHISPER_CPU_THREADS = 3
GENDER_CONFIDENCE_THRESHOLD = 0.65
LANGUAGE_CONFIDENCE_THRESHOLD = 0.5
WHISPER_EN_THRESHOLD = 0.5
DEGRADED_CONFIDENCE_MULTIPLIER = 0.85
ALLOWLIST_MIN_MASS = 0.30
MAX_LID_SECONDS = 4.0
MAX_GENDER_SECONDS = 3.0
MAX_RAW_WHISPER_SECONDS = 10.0
LANGUAGE_ALLOWLIST: tuple[str, ...] = (
    "en",
    "hi",
    "bn",
    "ta",
    "te",
    "mr",
    "gu",
    "kn",
    "ml",
    "pa",
    "ur",
    "as",
    "ne",
    "es",
    "fr",
    "de",
    "ar",
)

LANG_ID_REPO = "speechbrain/lang-id-voxlingua107-ecapa"
SPK_EMB_REPO = "speechbrain/spkrec-ecapa-voxceleb"
GENDER_SVM_REPO = "griko/gender_cls_svm_ecapa_voxceleb"
WHISPER_TINY_REPO = "Systran/faster-whisper-tiny"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "models_cache"


def _sigmoid(x: float) -> float:
    clamped = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


def _strip_language_suffix(label: str) -> str:
    return label.split(":", 1)[0].strip()


@dataclass(frozen=True)
class PredictionResult:
    attributes: dict[str, Attribute]
    lid_ms: float
    gender_ms: float
    whisper_ms: float
    gender_probs: np.ndarray  # [prob_female, prob_male]
    language_probs: np.ndarray  # shape (107,)
    en_prob: float


class Predictor:
    """Load Whisper tiny, language ID, and speaker-embedding + SVM gender models once."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        torch.set_num_threads(TORCH_NUM_THREADS)

        root_cache = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        lang_dir = root_cache / "lang_id"
        spk_dir = root_cache / "spkrec"
        gender_dir = root_cache / "gender_svm"
        whisper_dir = root_cache / "whisper_tiny"
        lang_dir.mkdir(parents=True, exist_ok=True)
        spk_dir.mkdir(parents=True, exist_ok=True)
        gender_dir.mkdir(parents=True, exist_ok=True)
        whisper_dir.mkdir(parents=True, exist_ok=True)

        if not (whisper_dir / "model.bin").is_file():
            snapshot_download(repo_id=WHISPER_TINY_REPO, local_dir=str(whisper_dir))

        self.whisper_model = WhisperModel(
            str(whisper_dir),
            device="cpu",
            compute_type="int8",
            cpu_threads=WHISPER_CPU_THREADS,
        )

        self.lid_model = EncoderClassifier.from_hparams(
            source=LANG_ID_REPO,
            savedir=str(lang_dir),
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": "cpu"},
        )
        self.spk_model = EncoderClassifier.from_hparams(
            source=SPK_EMB_REPO,
            savedir=str(spk_dir),
            local_strategy=LocalStrategy.COPY,
            run_opts={"device": "cpu"},
        )

        scaler_file = gender_dir / "scaler.joblib"
        svm_file = gender_dir / "svm_model.joblib"
        if not scaler_file.is_file():
            hf_hub_download(
                repo_id=GENDER_SVM_REPO,
                filename="scaler.joblib",
                local_dir=str(gender_dir),
            )
        if not svm_file.is_file():
            hf_hub_download(
                repo_id=GENDER_SVM_REPO,
                filename="svm_model.joblib",
                local_dir=str(gender_dir),
            )

        self.gender_scaler = joblib.load(scaler_file)
        self.gender_svm = joblib.load(svm_file)
        self._gender_feature_names = list(self.gender_scaler.feature_names_in_)

        ind2lab = self.lid_model.hparams.label_encoder.ind2lab
        self.language_codes: list[str] = [
            _strip_language_suffix(str(ind2lab[i])) for i in range(len(ind2lab))
        ]
        self._init_allowlist(self.language_codes)
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="predictor")

        self._warmup()

    def _init_allowlist(self, language_codes: list[str]) -> None:
        code_to_idx = {code: idx for idx, code in enumerate(language_codes)}
        allowed_codes = [code for code in LANGUAGE_ALLOWLIST if code in code_to_idx]
        if not allowed_codes:
            allowed_codes = list(language_codes)
        self._allowed_lang_codes: list[str] = allowed_codes
        self._allowed_lang_indices: np.ndarray = np.array(
            [code_to_idx[code] for code in allowed_codes],
            dtype=np.int64,
        )
        self._hi_idx: int | None = code_to_idx.get("hi")
        self._ur_idx: int | None = code_to_idx.get("ur")

    def _warmup(self) -> None:
        silence_np = np.zeros(TARGET_SR, dtype=np.float32)
        silence = torch.from_numpy(silence_np).unsqueeze(0)
        self.whisper_model.detect_language(silence_np)
        with torch.inference_mode():
            self.lid_model.classify_batch(silence)
            emb = self.spk_model.encode_batch(silence).squeeze(1).cpu().numpy()
        df = pd.DataFrame(emb, columns=self._gender_feature_names)
        self.gender_svm.decision_function(self.gender_scaler.transform(df))

    def apply_thresholds(
        self,
        gender_probs: np.ndarray,
        language_probs: np.ndarray,
        quality: str,
        en_prob: float = 0.0,
    ) -> dict[str, Attribute]:
        """Convert raw class probabilities, Whisper P(en), and quality into Attributes."""
        if quality == "insufficient":
            return {
                "gender": Attribute(prediction="unknown", confidence=0.0),
                "age_bracket": Attribute(prediction="unknown", confidence=0.0),
                "language": Attribute(prediction="unknown", confidence=0.0),
            }

        multiplier = DEGRADED_CONFIDENCE_MULTIPLIER if quality == "degraded" else 1.0

        # gender_probs is ordered [female, male]
        gender_idx = int(np.argmax(gender_probs))
        gender_label = "male" if gender_idx == 1 else "female"
        gender_conf = float(gender_probs[gender_idx]) * multiplier
        if gender_conf < GENDER_CONFIDENCE_THRESHOLD:
            gender_label = "unknown"

        en_p = float(en_prob)
        if en_p >= WHISPER_EN_THRESHOLD:
            lang_label = "en"
            lang_conf = en_p * multiplier
        else:
            merged_probs = np.array(language_probs, dtype=np.float64, copy=True)
            if self._hi_idx is not None and self._ur_idx is not None:
                merged_probs[self._hi_idx] += merged_probs[self._ur_idx]
                merged_probs[self._ur_idx] = 0.0

            allowed_probs = merged_probs[self._allowed_lang_indices]
            allowlist_mass = float(np.sum(allowed_probs))
            if allowlist_mass < ALLOWLIST_MIN_MASS:
                lang_label = "unknown"
                lang_conf = 0.0
            else:
                renorm_probs = allowed_probs / allowlist_mass
                lang_pos = int(np.argmax(renorm_probs))
                lang_label = self._allowed_lang_codes[lang_pos]
                lang_conf = float(renorm_probs[lang_pos]) * multiplier
                if lang_conf < LANGUAGE_CONFIDENCE_THRESHOLD:
                    lang_label = "unknown"

        return {
            "gender": Attribute(prediction=gender_label, confidence=round(gender_conf, 4)),
            "age_bracket": Attribute(prediction="unknown", confidence=0.0),
            "language": Attribute(prediction=lang_label, confidence=round(lang_conf, 4)),
        }

    def _run_whisper(self, raw_wave: np.ndarray | None) -> tuple[float, float]:
        if raw_wave is None or raw_wave.size == 0:
            return 0.0, 0.0
        t0 = time.perf_counter()
        max_samples = int(round(MAX_RAW_WHISPER_SECONDS * TARGET_SR))
        audio_f32 = np.ascontiguousarray(raw_wave[:max_samples], dtype=np.float32)
        _, _, all_probs = self.whisper_model.detect_language(audio_f32)
        en_prob = float(dict(all_probs).get("en", 0.0))
        return en_prob, (time.perf_counter() - t0) * 1000.0

    def submit_whisper(self, raw_wave: np.ndarray | None) -> Future[tuple[float, float]]:
        """Submit Whisper language detection on raw decoded audio (up to 10 s)."""
        return self._executor.submit(self._run_whisper, raw_wave)

    def _run_lid(self, wav_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_log_probs, _, _, _ = self.lid_model.classify_batch(wav_tensor)
            lang_probs = torch.exp(out_log_probs.squeeze(0)).cpu().numpy().astype(np.float32, copy=False)
        return lang_probs, (time.perf_counter() - t0) * 1000.0

    def _run_gender(self, wav_tensor: torch.Tensor) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        with torch.inference_mode():
            emb = self.spk_model.encode_batch(wav_tensor).squeeze(1).cpu().numpy()
        df = pd.DataFrame(emb, columns=self._gender_feature_names)
        scaled = self.gender_scaler.transform(df)
        margin = float(self.gender_svm.decision_function(scaled)[0])
        # Binary SVC with classes_ == [0, 1] -> 0: female, 1: male.
        prob_male = _sigmoid(2.0 * margin)
        prob_female = 1.0 - prob_male
        return np.array([prob_female, prob_male], dtype=np.float32), (time.perf_counter() - t0) * 1000.0

    def predict_detailed(
        self,
        speech_wave: np.ndarray,
        metrics: QualityMetrics | str,
        raw_wave: np.ndarray | None = None,
        whisper_future: Future[tuple[float, float]] | None = None,
    ) -> PredictionResult:
        """Run Whisper detect_language (on raw audio), VoxLingua, and gender in parallel."""
        quality = metrics.quality if isinstance(metrics, QualityMetrics) else str(metrics)

        if quality == "insufficient" or speech_wave is None or speech_wave.size == 0:
            whisper_ms = 0.0
            if whisper_future is not None:
                try:
                    _, whisper_ms = whisper_future.result()
                except Exception:
                    pass
            return PredictionResult(
                attributes={
                    "gender": Attribute(prediction="unknown", confidence=0.0),
                    "age_bracket": Attribute(prediction="unknown", confidence=0.0),
                    "language": Attribute(prediction="unknown", confidence=0.0),
                },
                lid_ms=0.0,
                gender_ms=0.0,
                whisper_ms=whisper_ms,
                gender_probs=np.array([0.5, 0.5], dtype=np.float32),
                language_probs=np.zeros(len(self.language_codes), dtype=np.float32),
                en_prob=0.0,
            )

        wave_f32 = np.ascontiguousarray(speech_wave, dtype=np.float32)
        lid_max_samples = int(round(MAX_LID_SECONDS * TARGET_SR))
        gender_max_samples = int(round(MAX_GENDER_SECONDS * TARGET_SR))
        lid_tensor = torch.from_numpy(wave_f32[:lid_max_samples]).unsqueeze(0)
        gender_tensor = torch.from_numpy(wave_f32[:gender_max_samples]).unsqueeze(0)

        if whisper_future is None:
            whisper_input = raw_wave if raw_wave is not None else wave_f32
            whisper_future = self.submit_whisper(whisper_input)
        lid_future = self._executor.submit(self._run_lid, lid_tensor)
        gender_future = self._executor.submit(self._run_gender, gender_tensor)

        en_prob, whisper_ms = whisper_future.result()
        lang_probs, lid_ms = lid_future.result()
        gender_probs, gender_ms = gender_future.result()

        attributes = self.apply_thresholds(gender_probs, lang_probs, quality, en_prob=en_prob)
        return PredictionResult(
            attributes=attributes,
            lid_ms=lid_ms,
            gender_ms=gender_ms,
            whisper_ms=whisper_ms,
            gender_probs=gender_probs,
            language_probs=lang_probs,
            en_prob=en_prob,
        )

    def predict(
        self,
        speech_wave: np.ndarray,
        metrics: QualityMetrics | str,
        raw_wave: np.ndarray | None = None,
    ) -> dict[str, Attribute]:
        """Return 'gender', 'age_bracket' (always unknown), and 'language' Attributes."""
        return self.predict_detailed(speech_wave, metrics, raw_wave=raw_wave).attributes
