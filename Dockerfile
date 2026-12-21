# Compass STT inference server.
#
#   docker build -t compass-stt .                                   # CUDA 12.4 (default)
#   docker build -t compass-stt:cpu --build-arg BASE=python:3.12-slim --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#
#   docker run --gpus all -p 8000:8000 -v /models:/models:ro \
#       -e COMPASS_MODEL=/models/best.pt -e COMPASS_API_KEYS=change-me compass-stt
#
# The model checkpoint is mounted at run time, not baked into the image.
ARG BASE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
FROM ${BASE}

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
ARG TORCH_VERSION=2.6.0
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ca-certificates curl \
    $( [ -x /usr/local/bin/python3 ] || echo python3 python3-pip python3-venv ) \
 && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch first: the largest layer, and it changes least often
RUN pip install "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" --index-url ${TORCH_INDEX}

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY compass_stt ./compass_stt
RUN pip install ".[server]"

RUN useradd --create-home --uid 10001 compass
USER compass

ENV COMPASS_MODEL=/models/best.pt \
    COMPASS_MAX_CONCURRENCY=1 \
    COMPASS_MAX_QUEUE=16 \
    COMPASS_LOG_LEVEL=INFO
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/readyz || exit 1

CMD ["compass-stt-serve", "--host", "0.0.0.0", "--port", "8000"]
