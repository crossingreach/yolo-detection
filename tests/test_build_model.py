# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import os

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


def _fake_build(tmp_path, monkeypatch, override):
    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "yolov8n.pt"
    weights.write_bytes(b"fake pinned weights")
    monkeypatch.setattr(download_model, "WEIGHTS_SHA256", hashlib.sha256(weights.read_bytes()).hexdigest())
    exported = tmp_path / "export.onnx"
    exported.write_bytes(b"fake export")
    monkeypatch.setattr(download_model, "export_model", lambda _: exported)
    monkeypatch.setattr(download_model, "check_export", lambda _: None, raising=False)
    target = tmp_path / "models" / "yolov8n.onnx"
    monkeypatch.setenv("YOLO_MODEL_PATH", str(target))
    if override is None:
        monkeypatch.delenv("YOLO_MODEL_SHA256", raising=False)
    else:
        monkeypatch.setenv("YOLO_MODEL_SHA256", override)
    return target


@pytest.mark.parametrize("override", [None, "", "matching"])
def test_build_records_the_export_hash_next_to_the_model(tmp_path, monkeypatch, override):
    # The ONNX export is not byte-reproducible across hosts: the build records its own digest instead of a baked pin.
    digest = hashlib.sha256(b"fake export").hexdigest()
    target = _fake_build(tmp_path, monkeypatch, digest if override == "matching" else override)
    download_model.main()
    assert target.read_bytes() == b"fake export"
    assert (tmp_path / "models" / "yolov8n.onnx.sha256").read_text(encoding="ascii").strip() == digest


def test_build_refuses_export_that_misses_an_explicit_pin(tmp_path, monkeypatch):
    target = _fake_build(tmp_path, monkeypatch, "0" * 64)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        download_model.main()
    assert not target.exists()
    assert not (tmp_path / "models" / "yolov8n.onnx.sha256").exists()


def test_build_refuses_export_that_fails_the_functional_check(tmp_path, monkeypatch):
    target = _fake_build(tmp_path, monkeypatch, None)

    def broken(_path):
        raise RuntimeError("unexpected output shape")

    monkeypatch.setattr(download_model, "check_export", broken, raising=False)
    with pytest.raises(RuntimeError, match="output shape"):
        download_model.main()
    assert not target.exists()


@pytest.mark.parametrize("name", ["Dockerfile", "Dockerfile.gpu"])
def test_dockerfiles_do_not_bake_a_host_dependent_export_hash(name):
    # The ONNX export is not byte-reproducible across hosts, so a digest pinned on one host fails on another.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, name), encoding="utf-8").read()
    assert "YOLO_MODEL_SHA256=" not in text
    assert "RUN python check_model.py" in text  # Startup-equivalent verify + one synthetic inference.


@pytest.mark.parametrize("shape", [(1, 84, 8400), (1, 85, 8400), (1, 84, 100)])
def test_image_build_runs_one_synthetic_inference(shape):
    import numpy as np

    import check_model

    class FakeInput:
        name = "images"

    class FakeSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _outputs, feeds):
            assert feeds["images"].shape == (1, 3, 640, 640) and not feeds["images"].any()  # Synthetic blank image.
            return [np.zeros(shape, np.float32)]

    if shape == (1, 84, 8400):
        check_model.check(FakeSession())
    else:
        with pytest.raises(RuntimeError, match="output shape"):
            check_model.check(FakeSession())
