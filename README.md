# yolo-detection

A standalone HTTP service that detects people in uploaded images using Ultralytics YOLOv8n and ONNX Runtime.
It returns person confidence scores and bounding boxes. Callers communicate over HTTP.

## License and source

This program is licensed under GNU Affero General Public License v3.0 only; see `LICENSE`.
Ultralytics' code and YOLOv8n weights are AGPL licensed. Credit belongs to the upstream authors:
<https://docs.ultralytics.com/models/yolov8/>.

Set `YOLO_SOURCE_URL` to the corresponding source for the deployed version. `GET /source` returns
`{"source": "<configured URL>", "license": "AGPL-3.0-only"}`. Operators must make the corresponding
source available to network users as required by AGPL section 13. This software comes without warranty.

## Build and run

Run from this directory:

```sh
docker build -t yolo-detection .
docker run --rm -p 8001:8001 -e YOLO_SOURCE_URL=https://example.org/source yolo-detection
docker build --target test .
docker build --target telemetry-check .
```

For NVIDIA GPUs, build with `-f Dockerfile.gpu` and run with `--gpus all`. That image installs hash-pinned
ONNX Runtime GPU and NVIDIA CUDA/cuDNN wheels; it requires a compatible NVIDIA host driver and container toolkit.
When the driver library is not available in the container, it logs a warning and runs on the CPU.
Both images run as `app`, uid 10001. Inference uses only the baked-in ONNX model: no runtime downloads.

## API and configuration

- `POST /detect`: multipart image file in the `image` field. Returns
  `{"persons_detected": bool, "confidence": float, "detections": [{"class": "person", "confidence": float, "bbox": [x1, y1, x2, y2]}]}`.
- `GET /health`: reports `status` and `model` after startup.
- `GET /source`: source URL and license identifier.

`YOLO_CONFIDENCE_THRESHOLD` defaults to `0.5`; `YOLO_NMS_THRESHOLD` defaults to `0.45`.
`YOLO_MODEL_PATH` defaults to `/app/models/yolov8n.onnx`. The build records the exported model's SHA-256 next to
it (`yolov8n.onnx.sha256`); startup refuses a missing model, a missing or empty record, or a model that does not match
it, before creating an inference session. `YOLO_MODEL_SHA256` is optional: when set, the model must match it as well.
`YOLO_SOURCE_URL` defaults to empty for standalone use; set it for deployment.

## Reproducible inputs

- Base (both images): `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`.
- Exporter: `ultralytics==8.3.235`, `torch==2.5.1`, `torchvision==0.20.1`, `onnx==1.17.0`.
- Runtime: `onnxruntime==1.22.0` (GPU: `onnxruntime-gpu==1.22.0`), `numpy==2.2.6`,
  `opencv-python-headless==4.11.0.86`, `fastapi==0.115.12`, `uvicorn==0.34.2`,
  `pillow==11.2.1`, `python-multipart==0.0.20`.
- Weights: upstream `Ultralytics/YOLOv8` on Hugging Face, revision
  `8a9e1a55f987a77f9966c2ac3f80aa8aa37b3c1a`, `yolov8n.pt`, SHA-256
  `31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95`, verified before loading.
- Export: static 640x640 input, opset 17, CPU, no simplifier. Volatile ONNX metadata is removed.
  The export is NOT byte-reproducible across build hosts (same pins, different digests), so no export digest is
  baked into the Dockerfiles: the pinned weights digest above is the supply-chain check. The build checks the export
  graph (input 1x3x640x640, output 1x84x8400), records its SHA-256 in `yolov8n.onnx.sha256`, and the runtime image
  build verifies the model against that record and runs one inference on a synthetic blank image. Startup verifies it
  again: this catches a corrupted or swapped model file, not someone able to rewrite both files in the image (for an
  exact model, set `YOLO_MODEL_SHA256`). Supply-chain integrity rests on the weights pin and the hash-locked toolchain.

All Python dependencies, including transitive build, GPU and test packages, have exact versions and hashes in
`requirements*.txt`. Installation uses `pip --require-hashes --no-deps`. Regenerate using `uv pip compile`
(uv 0.7.16), keeping the cutoff at least 14 days before the update date:

```sh
uv pip compile requirements.in --python-version 3.10 --universal --generate-hashes --exclude-newer 2026-11-26 --no-header -o requirements.txt
uv pip compile requirements-build.in --python-version 3.10 --universal --generate-hashes --exclude-newer 2026-11-26 --no-header -o requirements-build.txt
uv pip compile requirements-gpu.in --python-version 3.10 --universal --generate-hashes --exclude-newer 2026-11-26 --no-header -o requirements-gpu.txt
uv pip compile requirements-test.in --python-version 3.10 --universal --generate-hashes --exclude-newer 2026-11-26 --no-header -o requirements-test.txt
```

The universal locks support Python 3.10 and later; containers use Python 3.12.
Ultralytics usage analytics remain disabled by `YOLO_OFFLINE=1` and a prior process persisting
`yolo settings sync=False hub=False`. The `telemetry-check` stage asserts this against the real library.
ONNX Runtime telemetry is disabled before session creation. Tests use fake sessions and synthetic images only;
the real-model tests block networking and run when the baked model is available.
