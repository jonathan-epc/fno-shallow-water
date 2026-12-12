# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# git is required to install the pinned neuraloperator commit from GitHub;
# libgomp1 is required by PyTorch on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU PyTorch wheels by default for a portable, lightweight image.
# Override with --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 for GPU builds.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip && \
    pip install --index-url "${TORCH_INDEX_URL}" torch

# Copy package metadata and source
COPY pyproject.toml README.md LICENSE config.yml ./
COPY src/ ./src/

RUN pip install ".[web]"

EXPOSE 8000

# Default to the unified `fno-sw` CLI (train, tune, transfer, plot, process, serve).
# Example: docker run --rm fno-shallow-water --help
# Demo UI: docker run --rm -p 8000:8000 fno-shallow-water serve --host 0.0.0.0 --port 8000
ENTRYPOINT ["fno-sw"]
CMD ["--help"]
