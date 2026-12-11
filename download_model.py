# SPDX-License-Identifier: AGPL-3.0-only
"""Fetch pinned upstream weights and export ONNX at build time only."""
import os
import shutil
import urllib.request
from pathlib import Path

from model_integrity import record_sha256, verify_sha256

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


def _dims(value_info) -> list[int]:
    return [d.dim_value for d in value_info.type.tensor_type.shape.dim]


def check_export(exported: Path) -> None:
    """Static check of the exported graph (the runtime stage also runs one synthetic inference: check_model.py)."""
    import onnx

    graph = onnx.load(str(exported))
    onnx.checker.check_model(graph)
    inputs, outputs = [_dims(i) for i in graph.graph.input], [_dims(o) for o in graph.graph.output]
    if inputs != [[1, 3, 640, 640]] or outputs != [[1, 84, 8400]]:
        raise RuntimeError(f"unexpected export input/output shape: {inputs} -> {outputs}")


def main():
    weights = Path("yolov8n.pt")
    if not weights.exists():
        with urllib.request.urlopen(WEIGHTS_URL, timeout=120) as response, weights.open("wb") as target:
            shutil.copyfileobj(response, target)
    verify_sha256(str(weights), WEIGHTS_SHA256)
    exported = export_model(weights)
    # The export is not byte-reproducible across hosts: no baked digest. An explicit pin is still honoured.
    pinned = os.environ.get("YOLO_MODEL_SHA256", "").strip()
    if pinned:
        verify_sha256(str(exported), pinned)
    check_export(exported)
    target = Path(os.environ.get("YOLO_MODEL_PATH", "/app/models/yolov8n.onnx"))
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), str(target))
    # Startup verifies the model against this build-time record (model_integrity.verify_model).
    print(f"exported model sha256 {record_sha256(str(target))}")


if __name__ == "__main__":
    main()
