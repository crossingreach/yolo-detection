# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import runpy

import pytest
from fastapi.testclient import TestClient

import main


@pytest.mark.parametrize("url", [None, "https://example.invalid/source"])
def test_source_reads_environment(monkeypatch, url):
    if url is None:
        monkeypatch.delenv("YOLO_SOURCE_URL", raising=False)
    else:
        monkeypatch.setenv("YOLO_SOURCE_URL", url)
    module = runpy.run_path(main.__file__)
    assert TestClient(module["app"]).get("/source").json() == {
        "source": url or "", "license": "AGPL-3.0-only"
    }


def test_source_reports_configured_url(monkeypatch):
    monkeypatch.setattr(main, "SOURCE_URL", "https://example.invalid/yolo-detection", raising=False)
    response = TestClient(main.app).get("/source")
    assert response.status_code == 200
    assert response.json() == {"source": "https://example.invalid/yolo-detection", "license": "AGPL-3.0-only"}


def _model(tmp_path, data=b"verified weights", record=True):
    """A model file plus the build-time hash record (`<model>.sha256`) the image writes next to it."""
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    if record:
        (tmp_path / "model.onnx.sha256").write_text(hashlib.sha256(data).hexdigest() + "\n", encoding="ascii")
    return path


def _refuse_session(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("session created before hash verification")

    monkeypatch.setattr(main.ort, "InferenceSession", refuse)


@pytest.mark.parametrize("override", ["", "0" * 64])
def test_tampered_model_refused_before_session(tmp_path, monkeypatch, override):
    path = _model(tmp_path)
    path.write_bytes(b"tampered weights")  # Modified after the build recorded its hash.
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    monkeypatch.setattr(main, "MODEL_SHA256", override, raising=False)
    monkeypatch.setattr(main, "_session", None)
    _refuse_session(monkeypatch)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        main._get_session()


@pytest.mark.parametrize("record", ["missing", "empty", "blank"])
def test_missing_or_empty_hash_record_refused_before_session(tmp_path, monkeypatch, record):
    path = _model(tmp_path, record=record != "missing")
    if record != "missing":
        (tmp_path / "model.onnx.sha256").write_text("" if record == "empty" else "  \n", encoding="ascii")
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    # Even an explicit (correct) pin does not stand in for the build-time record: fail closed.
    monkeypatch.setattr(main, "MODEL_SHA256", hashlib.sha256(b"verified weights").hexdigest(), raising=False)
    monkeypatch.setattr(main, "_session", None)
    _refuse_session(monkeypatch)
    with pytest.raises(RuntimeError, match="refusing to load"):
        main._get_session()


def test_explicit_pin_is_stricter_than_the_record(tmp_path, monkeypatch):
    path = _model(tmp_path)  # Model matches its build-time record...
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    monkeypatch.setattr(main, "MODEL_SHA256", "0" * 64, raising=False)  # ...but not the operator's pin.
    monkeypatch.setattr(main, "_session", None)
    _refuse_session(monkeypatch)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        main._get_session()


@pytest.mark.parametrize("override", ["", "matching"])
def test_recorded_model_loads(tmp_path, monkeypatch, override):
    path = _model(tmp_path)
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    pin = hashlib.sha256(b"verified weights").hexdigest().upper() if override else ""
    monkeypatch.setattr(main, "MODEL_SHA256", pin, raising=False)
    monkeypatch.setattr(main, "_session", None)
    monkeypatch.setattr(main.ort, "disable_telemetry_events", lambda: None)
    created = []

    class FakeSession:
        def __init__(self, *args, **kwargs):
            created.append(args)

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(main.ort, "InferenceSession", FakeSession)
    main._get_session()
    assert len(created) == 1


@pytest.mark.parametrize("driver", [False, True])
def test_cuda_used_only_when_the_driver_loads(tmp_path, monkeypatch, driver):
    # Without the NVIDIA driver, preloading the CUDA wheels and then creating a CUDA session segfaults the process.
    path = _model(tmp_path)
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    monkeypatch.setattr(main, "MODEL_SHA256", "", raising=False)
    monkeypatch.setattr(main, "_session", None)
    monkeypatch.setattr(main.ort, "get_available_providers",
                        lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(main, "_cuda_driver_available", lambda: driver, raising=False)
    monkeypatch.setattr(main.ort, "disable_telemetry_events", lambda: None)
    preloaded, created = [], []
    monkeypatch.setattr(main.ort, "preload_dlls", lambda **kwargs: preloaded.append(kwargs), raising=False)

    class FakeSession:
        def __init__(self, _path, providers):
            created.append(providers)

        def get_providers(self):
            return created[-1]

    monkeypatch.setattr(main.ort, "InferenceSession", FakeSession)
    main._get_session()
    if driver:
        assert created == [["CUDAExecutionProvider", "CPUExecutionProvider"]] and len(preloaded) == 1
    else:
        assert created == [["CPUExecutionProvider"]] and preloaded == []


def test_startup_refuses_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.setattr(main, "_session", None)
    with pytest.raises(FileNotFoundError):
        with TestClient(main.app):
            pass


def test_verified_model_loaded_at_startup(tmp_path, monkeypatch):
    path = _model(tmp_path)
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    monkeypatch.setattr(main, "MODEL_SHA256", "", raising=False)
    monkeypatch.setattr(main, "_session", None)
    calls = []

    class FakeSession:
        def __init__(self, *args, **kwargs):
            calls.append("session")

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(main.ort, "disable_telemetry_events", lambda: calls.append("telemetry_off"))
    monkeypatch.setattr(main.ort, "InferenceSession", FakeSession)
    with TestClient(main.app) as client:
        assert calls == ["telemetry_off", "session"]
        assert client.get("/health").json()["status"] == "healthy"
