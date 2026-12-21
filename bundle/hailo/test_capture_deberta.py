"""The off-device fitter checks the receipt written by turbo-hailo-capture."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gliner_calibration_binding import capture_receipt, captured_hef, ordered_digest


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


class PairCaptureTest(unittest.TestCase):
    def test_paired_receipt_binds_ordered_distinct_component_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            states = Path(tmp) / "states.npy"
            np.save(states, np.full((3, 32, 768), 2.0, dtype=np.float32))
            parts = [hashlib.sha256(key.encode()).hexdigest() for key in ("prefix", "suffix")]
            capture_receipt(states).write_text(json.dumps({
                "component_hef_sha256": parts,
                "hef_sha256": ordered_digest(parts),
                "intermediate_states_sha256": hashlib.sha256(b"mid").hexdigest(),
                "states_sha256": hashlib.sha256(states.read_bytes()).hexdigest(),
            }))
            self.assertEqual(captured_hef(states), hashlib.sha256("".join(parts).encode()).hexdigest())
            self.assertNotEqual(ordered_digest(parts), ordered_digest(list(reversed(parts))))
            with self.assertRaisesRegex(ValueError, "two distinct HEF digests"):
                ordered_digest([parts[0], parts[0]])


if __name__ == "__main__":
    unittest.main()
