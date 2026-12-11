# SPDX-License-Identifier: AGPL-3.0-only
"""
YOLO Person Detection Microservice
Uses YOLOv8n ONNX model via ONNX Runtime for person detection.
"""

import ctypes
import logging
import os
from contextlib import asynccontextmanager

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from model_integrity import verify_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _get_session()  # A missing or modified model must prevent startup.
    yield


app = FastAPI(title="YOLO Person Detection Service", version="1.0.0", lifespan=lifespan)

# ---------------------------------------------------------------------------
# YOLOv8n ONNX model (loaded once at startup)
# ---------------------------------------------------------------------------

MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "/app/models/yolov8n.onnx")
MODEL_SHA256 = os.environ.get("YOLO_MODEL_SHA256", "")  # Optional stricter pin; the build-time record is required.
SOURCE_URL = os.environ.get("YOLO_SOURCE_URL", "")
CONFIDENCE_THRESHOLD = float(os.environ.get("YOLO_CONFIDENCE_THRESHOLD", "0.5"))
NMS_THRESHOLD = float(os.environ.get("YOLO_NMS_THRESHOLD", "0.45"))
PERSON_CLASS_ID = 0  # COCO class 0 = person
INPUT_SIZE = 640

_session = None


def _cuda_driver_available() -> bool:
    """True when the host's NVIDIA driver library is mounted into the container."""
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    return True


def _get_session() -> ort.InferenceSession:
    """Lazy-load ONNX Runtime inference session."""
    global _session
    if _session is None:
        verify_model(MODEL_PATH, MODEL_SHA256)
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        # Without the driver, preloading the CUDA wheels and creating a CUDA session crashes the process: use the CPU.
        if "CUDAExecutionProvider" in providers and not _cuda_driver_available():
            logger.warning("CUDA execution provider present but no NVIDIA driver found; using the CPU")
            providers.remove("CUDAExecutionProvider")
        # No telemetry: switch onnxruntime's usage events off before any session exists.
        ort.disable_telemetry_events()
        if "CUDAExecutionProvider" in providers:
            ort.preload_dlls(directory="")  # GPU image: pinned NVIDIA libraries installed from wheels.
        _session = ort.InferenceSession(MODEL_PATH, providers=providers)
        logger.info(
            "YOLOv8n ONNX model loaded from %s (providers: %s)",
            MODEL_PATH,
            _session.get_providers(),
        )
    return _session


def _preprocess(img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Resize and normalize image for YOLOv8 input.

    Returns:
        blob: preprocessed image tensor (1, 3, 640, 640)
        ratio: scale ratio used
        pad_w: horizontal letterbox padding
        pad_h: vertical letterbox padding
    """
    orig_h, orig_w = img.shape[:2]

    # Compute scale to fit within INPUT_SIZE while preserving aspect ratio
    ratio = min(INPUT_SIZE / orig_h, INPUT_SIZE / orig_w)
    new_w = int(orig_w * ratio)
    new_h = int(orig_h * ratio)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Pad to INPUT_SIZE x INPUT_SIZE (letterbox)
    pad_h = (INPUT_SIZE - new_h) // 2
    pad_w = (INPUT_SIZE - new_w) // 2
    padded = cv2.copyMakeBorder(
        resized,
        pad_h,
        INPUT_SIZE - new_h - pad_h,
        pad_w,
        INPUT_SIZE - new_w - pad_w,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    # HWC -> CHW, BGR -> RGB, normalize to [0, 1], add batch dimension
    blob = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, axis=0)

    return blob, ratio, pad_w, pad_h


def _postprocess(
    output: np.ndarray,
    ratio: float,
    pad_w: int,
    pad_h: int,
) -> list[dict]:
    """Apply NMS and filter for person class detections.

    YOLOv8 output shape: (1, 84, 8400) where 84 = 4 bbox coords + 80 class scores.
    """
    # Transpose to (8400, 84)
    predictions = output[0].T

    # Extract boxes (cx, cy, w, h) and class scores
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    # Filter for person class only
    person_scores = class_scores[:, PERSON_CLASS_ID]
    mask = person_scores > CONFIDENCE_THRESHOLD

    if not np.any(mask):
        return []

    filtered_boxes = boxes_xywh[mask]
    filtered_scores = person_scores[mask]

    # Convert center format to corner format (x1, y1, x2, y2)
    x1 = filtered_boxes[:, 0] - filtered_boxes[:, 2] / 2
    y1 = filtered_boxes[:, 1] - filtered_boxes[:, 3] / 2
    x2 = filtered_boxes[:, 0] + filtered_boxes[:, 2] / 2
    y2 = filtered_boxes[:, 1] + filtered_boxes[:, 3] / 2

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # Apply NMS
    indices = cv2.dnn.NMSBoxes(
        boxes_xyxy.tolist(),
        filtered_scores.tolist(),
        CONFIDENCE_THRESHOLD,
        NMS_THRESHOLD,
    )

    if len(indices) == 0:
        return []

    detections = []
    for idx in indices:
        i = int(idx)
        bx1, by1, bx2, by2 = boxes_xyxy[i]

        # Remove letterbox padding and rescale to original image coordinates
        bx1 = (bx1 - pad_w) / ratio
        by1 = (by1 - pad_h) / ratio
        bx2 = (bx2 - pad_w) / ratio
        by2 = (by2 - pad_h) / ratio

        detections.append(
            {
                "class": "person",
                "confidence": round(float(filtered_scores[i]), 4),
                "bbox": [
                    round(float(bx1), 1),
                    round(float(by1), 1),
                    round(float(bx2), 1),
                    round(float(by2), 1),
                ],
            }
        )

    return detections


def _read_image(contents: bytes) -> np.ndarray:
    """Decode image bytes into a BGR numpy array."""
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image format")
    return img


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/source")
async def source():
    return {"source": SOURCE_URL, "license": "AGPL-3.0-only"}


@app.post("/detect")
async def detect(image: UploadFile = File(...)):
    """Detect persons in the uploaded image."""
    contents = await image.read()
    img = _read_image(contents)

    blob, ratio, pad_w, pad_h = _preprocess(img)

    session = _get_session()
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: blob})

    detections = _postprocess(outputs[0], ratio, pad_w, pad_h)

    persons_detected = len(detections) > 0
    max_confidence = max((d["confidence"] for d in detections), default=0.0)

    logger.info(
        "Detected %d person(s), max confidence: %.4f",
        len(detections),
        max_confidence,
    )

    return JSONResponse(
        content={
            "persons_detected": persons_detected,
            "confidence": max_confidence,
            "detections": detections,
        }
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    model_ok = False
    try:
        _get_session()
        model_ok = True
    except Exception:
        pass

    return {
        "status": "healthy" if model_ok else "degraded",
        "model": "yolov8n",
    }
