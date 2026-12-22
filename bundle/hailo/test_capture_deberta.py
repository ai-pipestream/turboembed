"""The off-device fitter checks the receipt written by turbo-hailo-capture."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gliner_calibration_binding import capture_receipt, captured_hef


class CaptureTest(unittest.TestCase):
    def test_capture_receipt_detects_swapped_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            states = Path(tmp) / "device.npy"
            np.save(states, np.ones((1, 2, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "missing Hailo capture receipt"):
                captured_hef(states)
            hef = hashlib.sha256(b"encoder A").hexdigest()
            capture_receipt(states).write_text(json.dumps({
                "hef_sha256": hef,
                "states_sha256": hashlib.sha256(states.read_bytes()).hexdigest(),
            }))
            self.assertEqual(captured_hef(states), hef)
            np.save(states, np.zeros((1, 2, 3), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "states digest"):
                captured_hef(states)


if __name__ == "__main__":
    unittest.main()
