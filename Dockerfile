# chatterbox-tts Docker image with GPU support
# Build: docker build -t chatterbox-tts .
# Run (CPU): docker run -p 8000:8000 -e CHATTERBOX_DEVICE=cpu -e HF_TOKEN=your_token chatterbox-tts
# Run (GPU): docker run --gpus all -p 8000:8000 -e HF_TOKEN=your_token chatterbox-tts
# Note: HF_TOKEN is required to download the model from HuggingFace

FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    git \
    libsndfile1 \
    ffmpeg \
    build-essential \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Upgrade pip to avoid resolver bugs
RUN pip install --upgrade pip setuptools wheel

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY chatterbox_tts/ chatterbox_tts/

# Install the package and dependencies (includes chatterbox-tts from PyPI)
RUN pip install --no-cache-dir .

# Note: Chatterbox models are auto-downloaded on first use from HuggingFace
# No manual download step required

EXPOSE 8000

# Environment variables for configuration
# HF_TOKEN: HuggingFace token (required for model download)
# CHATTERBOX_DEVICE: auto, cpu, cuda (default: auto)
# CHATTERBOX_MODEL: turbo, multilingual (default: turbo)
ENV CHATTERBOX_DEVICE=auto
ENV CHATTERBOX_MODEL=turbo
# HF_TOKEN should be passed at runtime, not baked into image

# Default command: start server on all interfaces
CMD chatterbox-tts serve --host 0.0.0.0 --port 8000 --device $CHATTERBOX_DEVICE --model $CHATTERBOX_MODEL
