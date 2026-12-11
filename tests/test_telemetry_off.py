# SPDX-License-Identifier: AGPL-3.0-only
"""Telemetry stays off: onnxruntime is switched off before its first session, ultralytics before it is ever imported."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_image_sets_the_onnxruntime_telemetry_switch():
    assert os.environ.get("ORT_DISABLE_TELEMETRY") == "1"


def test_onnxruntime_telemetry_is_off_before_the_session_is_created(monkeypatch, tmp_path):
    import main
    import hashlib

    path = tmp_path / "model.onnx"
    path.write_bytes(b"fake weights")
    (tmp_path / "model.onnx.sha256").write_text(hashlib.sha256(b"fake weights").hexdigest(), encoding="ascii")
    monkeypatch.setattr(main, "MODEL_PATH", str(path))
    monkeypatch.setattr(main, "MODEL_SHA256", "")

    calls = []

    class FakeSession:
        def __init__(self, *args, **kwargs):
            calls.append("session")

        def get_providers(self):
            return []

    monkeypatch.setattr(main.ort, "disable_telemetry_events", lambda: calls.append("telemetry_off"))
    monkeypatch.setattr(main.ort, "InferenceSession", FakeSession)
    monkeypatch.setattr(main, "_session", None)

    main._get_session()

    assert calls == ["telemetry_off", "session"]


def test_ultralytics_sync_is_persisted_off_before_any_process_imports_it():
    # ultralytics fixes its analytics switch at import time, so it must be persisted by an EARLIER build step than
    # download_model.py. The real-library assertion is check_telemetry_off.py (the telemetry-check stage).
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("Dockerfile", "Dockerfile.gpu"):
        text = open(os.path.join(root, name), encoding="utf-8").read()
        persist = text.index("yolo settings sync=False")
        # The settings step itself must run offline, with automatic package installs off.
        assert text.index("YOLO_OFFLINE=1") < persist, name
        assert text.index("YOLO_AUTOINSTALL=false") < persist, name
        assert persist < text.index("RUN python download_model.py"), name
        assert persist < text.index("RUN python check_telemetry_off.py"), name
        assert "COPY --from=telemetry-check" in text, name
    assert "settings.update" not in open(os.path.join(root, "download_model.py"), encoding="utf-8").read()
