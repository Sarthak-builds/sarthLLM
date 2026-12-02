# syntax=docker/dockerfile:1
# SarthLLM dashboard + playground API in one CPU image.
#   docker build -t sarthllm .
#   docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" -e HF_TOKEN sarthllm
# Weights are never baked into the image (they are 0.5 GB each and private): mount ./artifacts, or set
# HF_TOKEN so the base model downloads from the private Hub repo on the first request.

# ---- stage 1: build the web app ----
FROM node:22-slim AS web
WORKDIR /repo
COPY package.json package-lock.json ./
COPY apps/web/package.json apps/web/
RUN npm ci
COPY apps/web apps/web
RUN npm run web:build

# ---- stage 2: runtime ----
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface
WORKDIR /app

# CPU-only torch keeps the image at ~1 GB instead of ~5 GB (no CUDA libraries).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# dependencies first, so editing app code does not reinstall them
COPY pyproject.toml README.md ./
COPY src src
RUN pip install .

COPY configs configs
COPY scripts scripts
COPY --from=web /repo/apps/web/dist apps/web/dist
COPY apps/web/src/data/project.json apps/web/src/data/project.json

# run as a normal user; artifacts/ is where weights are mounted
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/artifacts /home/app/.cache/huggingface \
    && chown -R app:app /app/artifacts /home/app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"
CMD ["python", "scripts/serve_frontend.py", "--host", "0.0.0.0", "--port", "8000"]
