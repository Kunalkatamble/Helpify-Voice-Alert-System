FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HELPIFY_FP16_WEIGHTS=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir \
    "fastapi>=0.110" \
    "uvicorn>=0.29" \
    "python-multipart>=0.0.9" \
    "numpy==2.5.5" \
    "scipy==1.18.1" \
    "scikit-learn==1.9.1" \
    "joblib==1.6.0" \
    "safetensors>=0.4" \
    "soundfile>=0.12" \
    "huggingface_hub>=0.23"

COPY --chown=user:user src ./src
COPY --chown=user:user web ./web
COPY --chown=user:user models ./models
COPY --chown=user:user data ./data
RUN mkdir -p /app/logs && chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HF_HOME=/home/user/.cache/huggingface

# Pre-cache WavLM weights at image build time so cold starts stay fast
RUN python -c "import sys; sys.path.insert(0, 'src'); from wavlm_engine import _find_cached_wavlm_files; _find_cached_wavlm_files()"

EXPOSE 7860
CMD ["sh", "-c", "python src/server.py --host 0.0.0.0 --port ${PORT:-7860}"]
