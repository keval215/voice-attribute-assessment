FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchaudio==2.11.1+cpu && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY scripts ./scripts

RUN python scripts/download_models.py && python -m compileall -q app && rm -rf /root/.cache/huggingface && useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app

USER appuser

ENV HF_HUB_OFFLINE=1 HOME=/tmp HF_HOME=/tmp/hf_cache TORCH_HOME=/tmp/torch_cache

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
