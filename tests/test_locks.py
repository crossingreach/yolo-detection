# SPDX-License-Identifier: AGPL-3.0-only
"""The test lock is installed with --no-deps on top of BOTH runtime locks: shared packages must have the same pins."""
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The image's test stage copies the locks to locks/ (the GPU image installs its lock as requirements.txt).
LOCKS = os.path.join(ROOT, "locks") if os.path.isdir(os.path.join(ROOT, "locks")) else ROOT
PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)(?:\s*;\s*([^\\]+?))?\s*\\?$")


def pins(name):
    found = {}
    with open(os.path.join(LOCKS, name), encoding="utf-8") as lock:
        for line in lock:
            match = PIN.match(line.strip())
            if match:
                key = (match.group(1).lower().replace("_", "-"), (match.group(3) or "").strip())
                found[key] = match.group(2)
    return found


@pytest.mark.parametrize("runtime", ["requirements.txt", "requirements-gpu.txt"])
def test_shared_test_packages_match_the_runtime_lock(runtime):
    test_pins, runtime_pins = pins("requirements-test.txt"), pins(runtime)
    runtime_by_name = {name: version for (name, _marker), version in runtime_pins.items()}
    shared = {name for (name, _marker) in test_pins} & set(runtime_by_name)
    assert shared, "expected shared packages (anyio, idna, ...)"
    mismatched = {
        name: (version, runtime_by_name[name])
        for (name, _marker), version in test_pins.items()
        if name in runtime_by_name and version != runtime_by_name[name]
    }
    assert not mismatched, f"{runtime} vs requirements-test.txt: {mismatched}"
