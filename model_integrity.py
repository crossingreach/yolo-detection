# SPDX-License-Identifier: AGPL-3.0-only
"""Shared build/startup integrity check; no inference library or networking.

The ONNX export is not byte-reproducible across build hosts, so the image does not bake in an export digest. The
build verifies the pinned upstream weights before unpickling, exports, and records the export's SHA-256 next to the
model (`<model>.sha256`). Startup verifies the model against that record: it catches a corrupted, partially
modified or swapped model file (e.g. a bind mount), NOT someone who can rewrite both files in the image. Supply-chain
integrity rests on the weights pin plus the hash-locked build toolchain; an explicit `YOLO_MODEL_SHA256` is checked as
well, as a stricter pin. A missing or empty record refuses to load.
"""
import hashlib

RECORD_SUFFIX = ".sha256"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as model:
        for chunk in iter(lambda: model.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(actual: str, expected: str) -> None:
    if not expected or actual != expected.strip().lower():
        raise RuntimeError(f"model sha256 mismatch: expected {expected or '<unset>'}, got {actual}; refusing to load")


def verify_sha256(path: str, expected: str) -> None:
    _require(sha256_file(path), expected)


def record_sha256(path: str) -> str:
    """Build time: write the model's digest next to it."""
    actual = sha256_file(path)
    with open(path + RECORD_SUFFIX, "w", encoding="ascii", newline="\n") as record:
        record.write(actual + "\n")
    return actual


def verify_model(path: str, pinned: str = "") -> None:
    """Startup: the model must match its build-time record, and the explicit pin when one is set."""
    actual = sha256_file(path)  # A missing model raises FileNotFoundError.
    try:
        with open(path + RECORD_SUFFIX, encoding="ascii") as record:
            recorded = record.read().strip()
    except FileNotFoundError:
        recorded = ""
    if not recorded:
        raise RuntimeError(f"model hash record {path + RECORD_SUFFIX} missing or empty (got {actual}); refusing to load")
    _require(actual, recorded)
    if pinned.strip():
        _require(actual, pinned)
