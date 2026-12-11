# SPDX-License-Identifier: AGPL-3.0-only
"""Fetch pinned upstream weights and export ONNX at build time only."""
import os
import shutil
import urllib.request
from pathlib import Path

from model_integrity import verify_sha256

WEIGHTS_URL = (
    "https://huggingface.co/Ultralytics/YOLOv8/resolve/"
    "8a9e1a55f987a77f9966c2ac3f80aa8aa37b3c1a/yolov8n.pt"
)
WEIGHTS_SHA256 = "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95"


def export_model(weights: Path) -> Path:
    # Persisted by an EARLIER process: telemetry is fixed at import time.
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    import onnx

    if SETTINGS["sync"] is not False:
        raise RuntimeError("ultralytics sync is on; run `yolo settings sync=False` first")
    verify_sha256(str(weights), WEIGHTS_SHA256)  # Before unpickling upstream weights.
    model = YOLO(str(weights))
    exported = Path(model.export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False, device="cpu"))
    graph = onnx.load(str(exported))
    # Ultralytics embeds the current date and host-dependent metadata. Neither is needed for inference.
    del graph.metadata_props[:]
    onnx.save(graph, str(exported))
    return exported


def main():
    weights = Path("yolov8n.pt")
    if not weights.exists():
        with urllib.request.urlopen(WEIGHTS_URL, timeout=120) as response, weights.open("wb") as target:
            shutil.copyfileobj(response, target)
    verify_sha256(str(weights), WEIGHTS_SHA256)
    exported = export_model(weights)
    verify_sha256(str(exported), os.environ.get("YOLO_MODEL_SHA256", ""))
    target = Path(os.environ.get("YOLO_MODEL_PATH", "/app/models/yolov8n.onnx"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(target))


if __name__ == "__main__":
    main()
