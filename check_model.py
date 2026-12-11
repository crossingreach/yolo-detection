# SPDX-License-Identifier: AGPL-3.0-only
"""Image-build functional check: the verified model loads and answers one synthetic blank image (no real imagery)."""
import numpy as np

import main


def check(session) -> None:
    blob = np.zeros((1, 3, main.INPUT_SIZE, main.INPUT_SIZE), np.float32)
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    if outputs[0].shape != (1, 84, 8400):
        raise RuntimeError(f"unexpected model output shape {outputs[0].shape}")


if __name__ == "__main__":
    check(main._get_session())  # Verifies the model against its build-time hash record first.
    print("model functional check passed")
