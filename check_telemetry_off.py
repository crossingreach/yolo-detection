# SPDX-License-Identifier: AGPL-3.0-only
"""Build-time guard: the REAL ultralytics must come up with usage analytics off. Run in the builder image."""
import importlib

from ultralytics.utils import SETTINGS

assert SETTINGS["sync"] is False, f"ultralytics sync is {SETTINGS['sync']!r}"
if "hub" in SETTINGS:  # older 8.x releases only
    assert SETTINGS["hub"] is False, f"ultralytics hub is {SETTINGS['hub']!r}"

# `events` is the module-level Events() whose `enabled` is fixed at import: ultralytics.hub.utils in 8.3,
# ultralytics.utils.events in 8.4+.
found = 0
for name in ("ultralytics.utils.events", "ultralytics.hub.utils"):
    try:
        module = importlib.import_module(name)
    except ImportError:
        continue
    events = getattr(module, "events", None)
    if events is not None:
        found += 1
        assert events.enabled is False, f"{name}.events.enabled is {events.enabled!r}"
assert found, "no ultralytics events object found: update this check for the installed version"
print("ultralytics telemetry is off")
