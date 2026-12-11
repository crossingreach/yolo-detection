# SPDX-License-Identifier: AGPL-3.0-only
# Standalone HTTP service. Source location: README.md and GET /source.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS builder
ENV YOLO_CONFIG_DIR=/opt/ultralytics-config \
    YOLO_OFFLINE=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_MODEL_PATH=/app/models/yolov8n.onnx \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libxcb1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY requirements-build.txt .
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements-build.txt
# Analytics are fixed at import: persist settings in an EARLIER process.
RUN mkdir -p /opt/ultralytics-config && yolo settings sync=False hub=False
COPY check_telemetry_off.py download_model.py model_integrity.py ./
# Verifies the pinned weights, exports, and records the export's SHA-256 in /app/models/yolov8n.onnx.sha256.
RUN python download_model.py

FROM builder AS telemetry-check
RUN python check_telemetry_off.py

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ORT_DISABLE_TELEMETRY=1 \
    YOLO_OFFLINE=1 \
    YOLO_MODEL_PATH=/app/models/yolov8n.onnx \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY requirements.txt requirements.txt
RUN pip install --require-hashes --no-deps -r requirements.txt
# The model and its build-time hash record (the export is not byte-reproducible across hosts).
COPY --from=telemetry-check /app/models /app/models
COPY LICENSE README.md main.py model_integrity.py check_model.py ./
# verify_model against the record, then one synthetic blank-image inference (output shape).
RUN python check_model.py

FROM base AS test
COPY requirements-test.txt .
RUN pip install --require-hashes --no-deps -r requirements-test.txt
COPY tests ./tests
COPY Dockerfile Dockerfile.gpu download_model.py ./
COPY requirements.txt requirements-gpu.txt requirements-test.txt locks/
# Ultralytics' sample photo from the pinned builder wheel: the real-model positive-detection test.
COPY --from=builder /usr/local/lib/python3.12/site-packages/ultralytics/assets/bus.jpg tests/fixtures/bus.jpg
USER app
RUN python -m pytest -q -p no:cacheprovider tests

FROM base AS runtime
USER app
EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1", "--no-server-header", "--no-access-log"]
