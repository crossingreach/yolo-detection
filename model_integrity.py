# SPDX-License-Identifier: AGPL-3.0-only
"""Shared build/startup integrity check; no inference library or networking."""
import hashlib


def verify_sha256(path: str, expected: str) -> None:
    digest = hashlib.sha256()
    with open(path, "rb") as model:
        for chunk in iter(lambda: model.read(1 << 20), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if not expected or actual != expected.lower():
        raise RuntimeError(f"model sha256 mismatch: expected {expected or '<unset>'}, got {actual}; refusing to load")
