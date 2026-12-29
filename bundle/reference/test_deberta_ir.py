"""Run in the offline reference image with python -m unittest bundle.reference.test_deberta_ir."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import openvino as ov

from bundle.reference.deberta_f16 import half_precision
from bundle.reference.deberta_ir import digest, export, metrics
from bundle.reference.deberta_kernels import rebuild_kernels
from bundle.reference.deberta_probe import read_export, measure
from bundle.reference.deberta_relative_shift import relative_shift
from bundle.reference.deberta_rows import precise_layers
from bundle.reference.deberta_stages import StagedEncoder, finite_mask, split_encoder
from bundle.reference.deberta_stream import save_marked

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

    def test_staged_encoder_keeps_padded_and_full_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s64"
            export(BUNDLE, out, 64)
            core = ov.Core()
            graph, cases = read_export(core, out, digest(out / "cpu.json"), {})
            for size in (0, -1, 2):
                with self.subTest(size=size), self.assertRaises(ValueError):
                    split_encoder(graph, size)
            stages = split_encoder(graph, 1)
            self.assertEqual(len(stages), 2)
            options = {"INFERENCE_PRECISION_HINT": "f32"}
            intact = core.compile_model(graph, "CPU", options)
            models = [core.compile_model(stage, "CPU", options) for stage in stages]
            cached = [core.import_model(model.export_model().getvalue(), "CPU", options) for model in models]
            for parts in (models, cached):
                receipts = [{}, {}]
                encoder = StagedEncoder(parts, receipts)
                for feed, expected in cases:
                    output = encoder(feed)[0]
                    np.testing.assert_array_equal(output, intact(feed)[0])
                    metrics(expected, output[0, :len(expected)])
                for receipt in receipts:
                    self.assertGreaterEqual(receipt["max_inference_ms"], 0)

    def test_every_stage_keeps_its_marks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s64"
            export(BUNDLE, out, 64)
            core = ov.Core()
            graph, _ = read_export(core, out, digest(out / "cpu.json"), {})
            # One layer of each encoder layer, and so of each stage.
            names = [f"/encoder/layer.{layer}/attention/self/query_proj/MatMul" for layer in range(2)]
            marked = save_marked(core, graph, names, Path(tmp) / "marked.xml")
            for candidate in (marked, finite_mask(marked)):
                self.assertEqual([precise_layers(stage) for stage in split_encoder(candidate, 1)],
                                 [[name] for name in names])
            # The split works on a copy.
            self.assertEqual(sorted(precise_layers(marked)), names)

    def test_mask_survives_half_precision_and_preserves_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s64"
            export(BUNDLE, out, 64)
            core = ov.Core()
            graph, cases = read_export(core, out, digest(out / "cpu.json"), {})
            candidate = finite_mask(graph)
            for model, dtype in ((graph, np.float32), (candidate, np.float16)):
                masks = [node.input_value(0).get_node().input_value(1).get_node().data.item()
                         for node in model.get_ordered_ops() if node.get_type_name() == "Softmax"]
                self.assertEqual(masks, [np.finfo(dtype).min] * 2)
            with self.assertRaisesRegex(ValueError, "unexpected attention mask"):
                finite_mask(candidate)
            for precision in ("f32", "f16"):
                options = {"INFERENCE_PRECISION_HINT": precision}
                parts = [core.compile_model(stage, "CPU", options) for stage in split_encoder(candidate, 1)]
                encoder = StagedEncoder(parts, [{}, {}])
                for feed, expected in cases:
                    output = encoder(feed)[0]
                    self.assertTrue(np.isfinite(output).all())
                    metrics(expected, output[0, :len(expected)])

    def test_rebuilt_kernels_keep_the_exported_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "s64"
            export(BUNDLE, out, 64)
            core = ov.Core()
            graph, cases = read_export(core, out, digest(out / "cpu.json"), {})
            # The score scale is folded through the shifted projections, not through the exporter's gathers.
            with self.assertRaisesRegex(ValueError, "position product"):
                rebuild_kernels(graph)
            rebuilt, layers = rebuild_kernels(relative_shift(graph, 64, heads=4, width=8, layers=2))
            self.assertEqual(layers, 2)
            kinds = [node.get_type_name() for node in rebuilt.get_ordered_ops()]
            self.assertEqual([kinds.count(kind) for kind in ("Softmax", "Gelu", "Exp", "Sigmoid")], [0, 0, 2, 2])
            # In F32, and with every layer rounded to F16 as the device rounds it.
            for candidate in (rebuilt, half_precision(finite_mask(rebuilt))):
                model = core.compile_model(candidate, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
                for feed, expected in cases:
                    output = model(feed)[0]
                    self.assertTrue(np.isfinite(output).all())
                    metrics(expected, output[0, :len(expected)])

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
