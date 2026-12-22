# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib

# git is required to install the pinned neuraloperator commit from GitHub;
# libgomp1 is required by PyTorch on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for clean file ownership on mounted output volumes (checkpoints/, img/, studies/).
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "${GID}" appuser && \
    useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash appuser

WORKDIR /app

# Install CPU PyTorch wheels by default for a portable image.
# For GPU builds, override TORCH_INDEX_URL (e.g. https://download.pytorch.org/whl/cu124)
# and optionally TORCH_SPEC.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_SPEC=torch==2.15.0
RUN pip install --upgrade pip && \
    pip install --index-url "${TORCH_INDEX_URL}" "${TORCH_SPEC}"

# Install Python dependencies before copying src/ to preserve Docker layer caching across code edits.
# Default installs the core SciML/CFD stack only; pass --build-arg INSTALL_EXTRAS="[web]" for `fno-sw serve`.
ARG INSTALL_EXTRAS=""
COPY pyproject.toml README.md LICENSE ./
RUN mkdir -p src && \
    touch src/config.py src/simulation_data_processor.py && \
    pip install ".${INSTALL_EXTRAS}"

# Copy project configuration and source, then install in editable mode so PROJECT_ROOT/config.yml
# and mounted data/checkpoints/models_store resolve cleanly under /app.
COPY --chown=appuser:appuser config.yml ./
COPY --chown=appuser:appuser src/ ./src/
RUN pip install --no-deps -e . && \
    mkdir -p data checkpoints studies img log && \
    chown -R appuser:appuser /app

USER appuser

# Default to the unified `fno-sw` CLI (train, tune, transfer, plot, process, serve).
ENTRYPOINT ["fno-sw"]
CMD ["--help"]
