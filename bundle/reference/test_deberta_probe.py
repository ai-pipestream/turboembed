"""Use a real CPU graph with simulated driver properties to test the probe offline."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import openvino as ov
from openvino.properties import hint
from openvino.properties import intel_npu as npu

from .deberta_probe import probe
from .deberta_stages import StagedEncoder
from .deberta_rows import digest, failed_cpu_limits, precise_layers, within_cpu_limits
from .deberta_stream import save_marked


class ProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "measurement.json"
        ops = ov.opset11
        ids = ops.parameter([1, 2], np.int32, name="input_ids")
        mask = ops.parameter([1, 2], np.int32, name="attention_mask")
        values = ops.unsqueeze(ops.convert(ops.add(ids, mask, name="sum"), "f16"), np.array([2], np.int64))
        self.graph = ov.Model([values], [ids, mask])
        ov.save_model(self.graph, str(self.root / "model.xml"))
        np.savez(self.root / "cases.npz", ids=np.array([1, 2, 3], np.int32),
                 expected=np.array([[2], [3], [4]], np.float32))
        self.cpu = {
            "device": "CPU", "model": "test", "manifest_sha256": "0" * 64, "fixed_batch": 1, "fixed_seq": 2,
            "xml_sha256": digest(self.root / "model.xml"), "bin_sha256": digest(self.root / "model.bin"),
            "cases_sha256": digest(self.root / "cases.npz"),
            "cases": [{"length": n, "min_cosine": 1, "max_abs": 0} for n in (1, 2)],
        }
        self.core = MagicMock(wraps=ov.Core())
        self.core.available_devices = ["NPU.0", "CPU"]
        self.core.set_property.return_value = None
        self.core.get_property.side_effect = lambda device, key: {
            "FULL_DEVICE_NAME": "test NPU", npu.driver_version: 12, npu.compiler_version: 34,
        }[key]
        self.fresh = self.device()
        self.cached = self.imported()
        self.cpu_model = self.device()
        self.core.compile_model.side_effect = [self.fresh, self.cpu_model]
        self.core.import_model.return_value = self.cached

    @staticmethod
    def properties(devices="NPU", compiler=npu.CompilerType.DRIVER, version=34):
        values = {"EXECUTION_DEVICES": devices, npu.compiler_version: version}
        if compiler is not None:
            values[npu.compiler_type] = compiler

        def get_property(key):
            if key not in values:
                # What OpenVINO 2026.5 raises for NPU_COMPILER_TYPE on a reimported blob.
                raise RuntimeError(f"Unsupported configuration key: {key}")
            return values[key]
        return get_property

    def device(self):
        device = MagicMock()
        device.get_property.side_effect = self.properties()
        return device

    def imported(self):
        # A reimported blob reports its device and compiler version, but not
        # the compiler type: that belongs to the compile the blob came from.
        device = MagicMock()
        device.get_property.side_effect = self.properties(compiler=None)
        return device

    def invoke(self, sha=None, layers_per_stage=None):
        path = self.root / "cpu.json"
        path.write_text(json.dumps(self.cpu), encoding="utf-8")
        with patch("bundle.reference.deberta_probe.ov.Core", return_value=self.core):
            probe(self.root, sha or digest(path), self.output, layers_per_stage)

    def read(self):
        return json.loads(self.output.read_bytes())

    def test_driver_and_blob(self):
        core = ov.Core()

        def compile_model(graph, device, options):
            if device == "CPU":
                return core.compile_model(graph, device, options)
            self.assertEqual(device, "NPU")
            self.assertEqual(options, {"NPU_COMPILER_TYPE": npu.CompilerType.DRIVER, "NPU_BYPASS_UMD_CACHING": True})
            cpu = core.compile_model(graph, "CPU")
            self.fresh.side_effect = cpu
            self.fresh.export_model.side_effect = cpu.export_model
            return self.fresh

        def import_model(blob, device, options):
            self.assertEqual(device, "NPU")
            self.assertEqual(options, {"NPU_COMPILER_TYPE": npu.CompilerType.DRIVER})
            self.cached.side_effect = core.import_model(blob, "CPU")
            return self.cached

        self.core.compile_model.side_effect = compile_model
        self.core.import_model.side_effect = import_model
        self.invoke()
        self.core.set_property.assert_called_once_with("NPU", {"NPU_COMPILER_TYPE": npu.CompilerType.DRIVER})
        result = self.read()
        self.assertEqual(result["status"], "measured")
        for key in ("cpu", "fresh", "cached"):
            self.assertTrue(result[key]["within_cpu_limits"])
            self.assertEqual(result[key]["runs"], 50)
        for device in (self.fresh, self.cached):
            self.assertEqual(device.call_count, 57)
            np.testing.assert_array_equal(device.call_args_list[0].args[0]["attention_mask"], [[1, 0]])
            np.testing.assert_array_equal(device.call_args.args[0]["input_ids"], [[2, 3]])
        with self.assertRaises(FileExistsError):
            self.invoke()
        self.assertEqual(self.read(), result)
        # Without marks the compile asks for no execution mode.
        self.assertNotIn("execution_mode", result)
        self.assertNotIn("precise_layers", result)

    def marked(self, default_blob=None):
        """A marked export on a simulated driver. `default_blob` is what its default-mode compile exports."""
        save_marked(ov.Core(), self.graph, ["sum"], self.root / "model.xml")
        self.cpu.update(xml_sha256=digest(self.root / "model.xml"), bin_sha256=digest(self.root / "model.bin"))
        core = ov.Core()
        compiles = []
        cpu = core.compile_model(self.graph, "CPU")
        blob = cpu.export_model().getvalue()

        def compile_model(graph, device, options):
            if device == "CPU":
                return core.compile_model(graph, device, options)
            compiles.append((options, precise_layers(graph)))
            model = self.device()
            model.side_effect = cpu
            kept = "EXECUTION_MODE_HINT" in options or default_blob is None
            model.export_model.return_value.getvalue.return_value = blob if kept else default_blob
            return model

        def import_model(blob, device, options):
            # A blob keeps the mode it was compiled with.
            self.assertEqual(options, {"NPU_COMPILER_TYPE": npu.CompilerType.DRIVER})
            self.cached.side_effect = core.import_model(blob, "CPU")
            return self.cached

        self.core.compile_model.side_effect = compile_model
        self.core.import_model.side_effect = import_model
        return compiles

    def test_marked_layers_compile_in_accuracy_mode(self):
        compiles = self.marked(default_blob=b"what the default mode builds")
        self.invoke()
        plain = {"NPU_COMPILER_TYPE": npu.CompilerType.DRIVER, "NPU_BYPASS_UMD_CACHING": True}
        self.assertEqual(compiles, [(plain, ["sum"]),
                                    ({**plain, "EXECUTION_MODE_HINT": hint.ExecutionMode.ACCURACY}, ["sum"])])
        report = self.read()
        self.assertEqual((report["status"], report["precise_layers"], report["execution_mode"]),
                         ("measured", 1, "ACCURACY"))
        self.assertEqual(report["default_mode"]["marked_stages"], [True])
        self.assertEqual(report["default_mode"]["compiler"], str(npu.CompilerType.DRIVER))
        self.assertNotEqual(report["default_mode"]["blob_sha256"], report["fresh"]["blob_sha256"])

    def test_a_compiler_that_ignores_the_marks_is_refused(self):
        # The same blob in both modes: the marks changed nothing.
        self.marked()
        with self.assertRaisesRegex(ValueError, "ignored the precision marks"):
            self.invoke()
        report = self.read()
        self.assertEqual((report["status"], report["stage"]), ("failed", "export"))
        self.assertEqual(report["default_mode"]["blob_sha256"], report["fresh"]["blob_sha256"])
        self.assertIn("within_cpu_limits", report["fresh"])
        self.assertNotIn("cached", report)
        self.core.import_model.assert_not_called()

    def test_replay_each_stage_after_import(self):
        tail = self.device()
        imported_tail = self.imported()
        self.core.compile_model.side_effect = [self.fresh, tail, self.cpu_model]
        self.core.import_model.side_effect = [self.cached, imported_tail]
        self.fresh.side_effect = self.cached.side_effect = self.cpu_model.side_effect = self.predict
        tail.side_effect = imported_tail.side_effect = lambda feed: [feed["hidden"]]
        with patch("bundle.reference.deberta_probe.split_encoder", return_value=[object(), object()]):
            self.invoke(layers_per_stage=1)
        report = self.read()
        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["layers_per_stage"], 1)
        for key, timing in (("fresh", "compile_ms"), ("cached", "import_ms")):
            records = report[key]["stages"]
            self.assertEqual([r["stage"] for r in records], [1, 2])
            self.assertEqual(report[key][timing], sum(r[timing] for r in records))
        for model in (self.fresh, self.cached, tail, imported_tail):
            self.assertEqual(model.call_count, 57)
        self.assertEqual(self.core.import_model.call_count, 2)
        np.testing.assert_array_equal(imported_tail.call_args_list[0].args[0]["attention_mask"], [[1, 0]])

    def test_reject_mixed_stage_devices(self):
        second = self.device()
        second.get_property.side_effect = self.properties(["NPU.1"])
        self.core.compile_model.side_effect = [self.fresh, second]
        with patch("bundle.reference.deberta_probe.split_encoder", return_value=[object(), object()]):
            with self.assertRaisesRegex(ValueError, "changed execution device"):
                self.invoke(layers_per_stage=1)
        self.assertEqual(self.read()["fresh"]["stages"][1]["devices"], ["NPU.1"])
        self.fresh.assert_not_called()

    def test_intermediate_failure_stops_before_next_stage(self):
        inputs = {"input_ids": np.array([[5, 0]]), "attention_mask": np.array([[1, 0]])}
        for value in (0, np.nan, np.inf):
            bad = np.array([[[value], [1]]], dtype=np.float32)
            next_stage = MagicMock()
            encoder = StagedEncoder([lambda _: [bad], next_stage], [{}, {}])
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "stage 1"):
                encoder(inputs)
            next_stage.assert_not_called()
        lost = MagicMock(side_effect=RuntimeError("DEVICE_LOST"))
        records = [{}, {}]
        encoder = StagedEncoder([self.predict, lost], records)
        with self.assertRaisesRegex(RuntimeError, "stage 2: DEVICE_LOST"):
            encoder(inputs)
        self.assertGreaterEqual(records[1]["max_inference_ms"], 0)

    def test_tampered_inputs(self):
        with self.assertRaisesRegex(ValueError, "receipt digest"):
            self.invoke("0" * 64)
        for name in ("model.xml", "model.bin", "cases.npz"):
            with self.subTest(name=name):
                self.output.unlink()
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"x")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    self.invoke()
                path.write_bytes(original)
        self.core.read_model.assert_not_called()

    def test_invalid_cases(self):
        self.cpu["cases"][0]["length"] = 2
        with self.assertRaisesRegex(ValueError, "case lengths"):
            self.invoke()
        self.core.compile_model.assert_not_called()

    def test_no_npu(self):
        self.core.available_devices = ["CPU"]
        with self.assertRaisesRegex(RuntimeError, "NPU unavailable"):
            self.invoke()
        self.assertEqual(self.read()["stage"], "device")

    def test_compiler_refusal(self):
        self.core.compile_model.side_effect = RuntimeError("Unsupported GatherElements")
        with self.assertRaises(RuntimeError):
            self.invoke()
        report = self.read()
        self.assertEqual(report["error"], "Unsupported GatherElements")
        self.assertEqual(report["stage"], "compile")
        self.assertEqual((report["driver_version"], report["compiler_version"]), (12, 34))

    def test_reject_fallback(self):
        for devices, compiler, version in [(["CPU", "NPU"], npu.CompilerType.DRIVER, 34),
                                           (["NPU"], npu.CompilerType.PLUGIN, 34),
                                           (["NPU"], npu.CompilerType.DRIVER, 99)]:
            with self.subTest(devices=devices, compiler=compiler, version=version):
                self.core.compile_model.return_value = self.fresh
                self.core.compile_model.side_effect = None
                self.fresh.get_property.side_effect = self.properties(devices, compiler, version)
                with self.assertRaises(ValueError):
                    self.invoke()
                self.assertEqual(self.read()["status"], "failed")
                self.output.unlink()
        self.fresh.assert_not_called()

    @staticmethod
    def predict(inputs):
        return [(inputs["input_ids"] + inputs["attention_mask"]).astype(np.float16)[:, :, None]]

    def test_changed_cached_device(self):
        self.fresh.side_effect = self.predict
        self.cached.get_property.side_effect = self.properties(["NPU.1"], None)
        with self.assertRaisesRegex(ValueError, "changed execution device"):
            self.invoke()
        self.cached.assert_not_called()

    def test_reject_cached_fallback(self):
        for devices, version in [(["CPU", "NPU"], 34), (["NPU"], 99)]:
            with self.subTest(devices=devices, version=version):
                self.core.compile_model.side_effect = [self.fresh, self.cpu_model]
                self.fresh.side_effect = self.predict
                self.cached.get_property.side_effect = self.properties(devices, None, version)
                with self.assertRaises(ValueError):
                    self.invoke()
                report = self.read()
                self.assertEqual((report["status"], report["stage"]), ("failed", "import"))
                self.output.unlink()
        self.cached.assert_not_called()

    def test_case_limits(self):
        for error, cosine, failed in [
            (0.024, 0.99999, []),
            (0.025, 1, ["max_abs"]),
            (0.008, 0.99998, ["min_cosine"]),
            (0.07115, 0.9999839, ["max_abs", "min_cosine"]),
            (float("nan"), float("nan"), ["max_abs", "min_cosine"]),
        ]:
            row = {"max_abs": error, "min_cosine": cosine}
            with self.subTest(row=row):
                self.assertEqual(failed_cpu_limits(row), failed)
                self.assertEqual(within_cpu_limits(row), not failed)

    def test_zero_output_keeps_case(self):
        self.fresh.side_effect = [[np.array([[[2], [0]]], np.float16)], [np.zeros((1, 2, 1), np.float16)]]
        with self.assertRaisesRegex(ValueError, "zero hidden state"):
            self.invoke()
        report = self.read()
        self.assertEqual((report["status"], report["stage"]), ("failed", "fresh inference"))
        good, bad = report["fresh"]["cases"]
        self.assertEqual(good["failed_limits"], [])
        self.assertEqual((bad["case"], bad["length"]), (2, 2))
        self.assertGreaterEqual(bad["inference_ms"], 0)
        self.assertNotIn("failed_limits", bad)
        self.assertNotIn("within_cpu_limits", report["fresh"])

    def test_driver_error_keeps_case(self):
        self.fresh.side_effect = RuntimeError("DEVICE_LOST")
        with self.assertRaisesRegex(RuntimeError, "DEVICE_LOST"):
            self.invoke()
        report = self.read()
        self.assertEqual(report["error"], "DEVICE_LOST")
        case, = report["fresh"]["cases"]
        self.assertEqual((case["case"], case["length"]), (1, 1))
        self.assertGreaterEqual(case["inference_ms"], 0)
        self.assertNotIn("max_abs", case)

    def test_cached_output_drift(self):
        self.fresh.side_effect = self.cpu_model.side_effect = self.predict
        self.cached.return_value = [np.ones((1, 2, 1), np.float16)]
        with self.assertRaisesRegex(ValueError, "outside CPU limits"):
            self.invoke()
        report = self.read()
        self.assertFalse(report["cached"]["within_cpu_limits"])
        self.assertEqual(report["cached"]["cases"][0]["failed_limits"], ["max_abs"])
        self.assertEqual(report["fresh"]["cases"][0]["failed_limits"], [])
        self.assertTrue(report["fresh"]["within_cpu_limits"])


if __name__ == "__main__":
    unittest.main()
