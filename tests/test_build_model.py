# SPDX-License-Identifier: AGPL-3.0-only
import hashlib

import pytest

import download_model
from model_integrity import verify_sha256


def test_integrity_accepts_matching_hash(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"weights")
    verify_sha256(str(path), hashlib.sha256(b"weights").hexdigest().upper())


@pytest.mark.parametrize("existing_export", [False, True])
def test_build_refuses_modified_weights_even_with_existing_export(tmp_path, monkeypatch, existing_export):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "yolov8n.pt").write_bytes(b"wrong weights")
    if existing_export:
        (tmp_path / "yolov8n.onnx").write_bytes(b"old export")
    monkeypatch.setattr(download_model, "export_model", lambda _: pytest.fail("unverified weights loaded"))
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        download_model.main()


@pytest.mark.parametrize("valid_export", [False, True])
def test_build_checks_export_before_installing(tmp_path, monkeypatch, valid_export):
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "yolov8n.pt"
    weights.write_bytes(b"fake pinned weights")
    monkeypatch.setattr(download_model, "WEIGHTS_SHA256", hashlib.sha256(weights.read_bytes()).hexdigest())
    exported = tmp_path / "export.onnx"
    exported.write_bytes(b"fake export")
    monkeypatch.setattr(download_model, "export_model", lambda _: exported)
    target = tmp_path / "models" / "yolov8n.onnx"
    monkeypatch.setenv("YOLO_MODEL_PATH", str(target))
    monkeypatch.setenv("YOLO_MODEL_SHA256", hashlib.sha256(exported.read_bytes()).hexdigest() if valid_export else "0" * 64)
    if valid_export:
        download_model.main()
        assert target.read_bytes() == b"fake export"
    else:
        with pytest.raises(RuntimeError, match="sha256 mismatch"):
            download_model.main()
        assert not target.exists()
