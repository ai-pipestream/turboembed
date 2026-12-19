"""A successful wait alone does not establish that Hailo returned a frame."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from capture_deberta import capture_pair, run_frame
from unittest.mock import patch
from gliner_calibration_binding import capture_receipt, captured_hef


class Configured:
    def __init__(self, output, error=None, write=True):
        self.output = output
        self.error = error
        self.write = write

    def wait_for_async_ready(self, timeout):
        pass

    def run_async(self, bindings, callback):
        if self.write:
            self.output.fill(1.)
        callback(completion_info=SimpleNamespace(exception=self.error))
        return SimpleNamespace(wait=lambda timeout: None)


class CaptureTest(unittest.TestCase):
    def test_async_failure_after_successful_wait_is_fatal(self):
        out = np.ones(4, np.float32)
        with self.assertRaisesRegex(RuntimeError, "inactive stream"):
            run_frame(Configured(out, RuntimeError("inactive stream")), object(), out)

    def test_stale_buffer_is_not_a_successful_read(self):
        out = np.ones(4, np.float32)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run_frame(Configured(out, write=False), object(), out)

    def test_written_successful_frame_is_kept(self):
        out = np.zeros(4, np.float32)
        run_frame(Configured(out), object(), out)
        np.testing.assert_array_equal(out, np.ones_like(out))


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
    def test_suffix_consumes_prefix_output_and_failures_publish_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = np.zeros((3, 32, 768), dtype=np.float32)
            mask = np.ones((3, 32), dtype=np.uint8)
            def fake(hef, rows, seen_mask, output):
                np.testing.assert_array_equal(mask, seen_mask)
                np.testing.assert_array_equal(rows, inputs if hef == "prefix" else inputs + 1)
                if hef == "failed":
                    raise RuntimeError("device error")
                np.save(output, rows + 1)
                capture_receipt(output).write_text(json.dumps({
                    "hef_sha256": hashlib.sha256(hef.encode()).hexdigest(),
                    "states_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                }))
            with patch("capture_deberta.capture", side_effect=fake):
                destination = root / "states.npy"
                with self.assertRaisesRegex(RuntimeError, "device error"):
                    capture_pair("prefix", "failed", inputs, mask, destination)
                self.assertFalse(destination.exists())
                self.assertFalse(capture_receipt(destination).exists())
                capture_pair("prefix", "suffix", inputs, mask, destination)
                np.testing.assert_array_equal(np.load(destination), inputs + 2)
                parts = [hashlib.sha256(key.encode()).hexdigest() for key in ["prefix", "suffix"]]
                self.assertEqual(captured_hef(destination), hashlib.sha256("".join(parts).encode()).hexdigest())
                with self.assertRaises(FileExistsError):
                    capture_pair("prefix", "suffix", inputs, mask, destination)


if __name__ == "__main__":
    unittest.main()
