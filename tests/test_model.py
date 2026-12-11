# SPDX-License-Identifier: AGPL-3.0-only
"""Real pinned model, synthetic images, and no networking."""
import os
import socket

import numpy as np
import pytest

import main

pytestmark = pytest.mark.skipif(not os.path.exists(main.MODEL_PATH), reason="model only present in the image")


@pytest.mark.parametrize("kind", ["black", "white", "noise", "gradient"])
def test_real_model_offline(monkeypatch, kind):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(main, "_session", None)
    if kind == "black":
        image = np.zeros((480, 640, 3), np.uint8)
    elif kind == "white":
        image = np.full((480, 640, 3), 255, np.uint8)
    elif kind == "noise":
        image = np.random.default_rng(7).integers(0, 256, (300, 300, 3), dtype=np.uint8)
    else:
        image = np.repeat(np.tile(np.arange(256, dtype=np.uint8), (256, 1))[:, :, None], 3, axis=2)
    ok, encoded = main.cv2.imencode(".png", image)
    assert ok
    blob, ratio, pad_w, pad_h = main._preprocess(main._read_image(encoded.tobytes()))
    session = main._get_session()
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    assert main._postprocess(outputs[0], ratio, pad_w, pad_h) == []


# Ultralytics' own sample photo, copied from the pinned wheel into the image's test stage (never downloaded).
BUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "bus.jpg")


@pytest.mark.skipif(not os.path.exists(BUS), reason="sample photo only present in the image's test stage")
def test_real_model_finds_the_people_in_the_sample_photo(monkeypatch):
    # Guards the whole path (decode, letterbox, colour order, scaling, NMS): a regression that finds nobody fails here.
    from fastapi.testclient import TestClient

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: pytest.fail("network access attempted"))
    monkeypatch.setattr(main, "_session", None)
    with open(BUS, "rb") as photo, TestClient(main.app) as client:
        body = client.post("/detect", files={"image": ("bus.jpg", photo, "image/jpeg")}).json()
    assert body["persons_detected"] is True
    assert len(body["detections"]) >= 3
    assert body["confidence"] > 0.8
    for detection in body["detections"]:
        assert detection["class"] == "person"
        x1, y1, x2, y2 = detection["bbox"]
        assert -10 <= x1 < x2 <= 820 and -10 <= y1 < y2 <= 1090  # bus.jpg is 810x1080 (boxes may graze the edge)


def test_image_carries_the_build_time_hash_record():
    import hashlib

    record = open(main.MODEL_PATH + ".sha256", encoding="ascii").read().strip()
    with open(main.MODEL_PATH, "rb") as model:
        assert hashlib.sha256(model.read()).hexdigest() == record


def test_build_time_functional_check_passes_on_the_real_model(monkeypatch):
    import check_model

    monkeypatch.setattr(main, "_session", None)
    check_model.check(main._get_session())
