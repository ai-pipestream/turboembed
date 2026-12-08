"""A successful wait alone does not establish that Hailo returned a frame."""
from types import SimpleNamespace
import unittest

import numpy as np

from capture_deberta import run_frame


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


if __name__ == "__main__":
    unittest.main()
