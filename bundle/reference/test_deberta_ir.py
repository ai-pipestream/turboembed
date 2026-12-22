"""Run in the offline reference image with python -m unittest bundle.reference.test_deberta_ir."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import openvino as ov

from bundle.reference.deberta_ir import digest, export, metrics
from bundle.reference.deberta_probe import read_export, measure

BUNDLE = Path(__file__).resolve().parents[2] / "testdata/tiny-deberta-bundle"


class DebertaIrTest(unittest.TestCase):
    def test_round_trip_padded_and_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s64"
            export(BUNDLE, out, 64)
            # The entire export should be movable immediately after validation.
            out = out.rename(out.with_name("published"))
            receipt = json.loads((out / "cpu.json").read_bytes())
            self.assertEqual(receipt["device"], "CPU")
            self.assertEqual(receipt["fixed_seq"], 64)
            self.assertLessEqual(receipt["highest_opset"], 11)
            for ext in ("xml", "bin"):
                self.assertEqual(receipt[ext + "_sha256"], digest(out / ("model." + ext)))
            rows = receipt["cases"]
            self.assertEqual(len(rows), 9)
            self.assertEqual([row["length"] for row in rows][-2:], [64, 64])
            self.assertEqual(rows[0]["length"], 2)
            self.assertLess(max(row["max_abs"] for row in rows), 0.025)
            self.assertGreaterEqual(min(row["min_cosine"] for row in rows), 0.99999)
            core = ov.Core()
            graph, cases = read_export(core, out, digest(out / "cpu.json"), {})
            result = {}
            measure(core.compile_model(graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}), cases, result)
            self.assertTrue(result["within_cpu_limits"])
            for i, (actual, expected) in enumerate(zip(result["cases"], rows, strict=True), 1):
                elapsed = actual["inference_ms"]
                self.assertGreaterEqual(elapsed, 0)
                self.assertEqual(actual, {**expected, "case": i, "inference_ms": elapsed, "failed_limits": []})
            with self.assertRaises(FileExistsError):
                export(BUNDLE, out, 64)

    def test_refuse_invalid_shape_and_tampered_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = shutil.copytree(BUNDLE, Path(tmp) / "source")
            out = Path(tmp) / "result"
            for size in (1, 129):
                with self.assertRaisesRegex(ValueError, "limits"):
                    export(source, out, size)
            (source / "reference/reference.safetensors").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "digest"):
                export(source, out, 64)
            self.assertFalse(out.exists())

    def test_refuse_nonfinite_or_wrong_rows(self):
        row = np.ones((1, 2), dtype=np.float32)
        for bad in (row * np.nan, row * np.inf, row * 0, row * 2, row[:, :1], row + [0.01, -0.01]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metrics(row, bad)


if __name__ == "__main__":
    unittest.main()
