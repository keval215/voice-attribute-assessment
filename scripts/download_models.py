"""Pre-download all model weights into models_cache/ for offline/Docker builds."""
from __future__ import annotations

from pathlib import Path
import sys

from huggingface_hub import snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.audio import load_vad_model  # noqa: E402
from app.inference import DEFAULT_CACHE_DIR, WHISPER_TINY_REPO, Predictor  # noqa: E402


def main() -> None:
    whisper_dir = DEFAULT_CACHE_DIR / "whisper_tiny"
    whisper_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=WHISPER_TINY_REPO, local_dir=str(whisper_dir))
    load_vad_model()
    Predictor()
    print("Downloaded and warmed up Silero VAD, faster-whisper-tiny, VoxLingua107, VoxCeleb ECAPA, and gender SVM.")


if __name__ == "__main__":
    main()
