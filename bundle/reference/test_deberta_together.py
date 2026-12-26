"""CPU regressions for the count of frames each second on several devices at once."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import openvino as ov
from openvino.properties import hint
from openvino.properties import intel_npu as npu

from . import deberta_kernels, deberta_stream
from .deberta_rows import digest
from .deberta_together import CHECK_EVERY, together
from .test_deberta_device import Blob
from .test_deberta_kernels import F32, sealed


class Drifting:
    """An infer request whose rows go wrong after `good` frames."""

    def __init__(self, request, good):
        self.request, self.left = request, good

    def infer(self, inputs):
        self.left -= 1
        return self.request.infer(inputs)

    def get_output_tensor(self, index):
        tensor = self.request.get_output_tensor(index)
        if self.left >= 0:
            return tensor
        wrong = MagicMock()
        wrong.data = np.asarray(tensor.data) + np.float16(1)
        return wrong


class TogetherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.sealed, _ = sealed(cls.root, 2)
        cls.kernels = cls.root / "kernels"
        deberta_kernels.export(cls.sealed, cls.kernels, digest(cls.sealed / "cpu.json"))
        cls.stream = cls.root / "stream"
        deberta_stream.export(cls.kernels, cls.stream, digest(cls.kernels / "cpu.json"))
        other = cls.root / "other"
        other.mkdir()
        cls.other = ov.Core().read_model(str(sealed(other, 1)[0] / "model.xml"))

    def setUp(self):
        self.count = 0
        lead_in = patch("bundle.reference.deberta_together.LEAD_IN", 0.05)
        lead_in.start()
        self.addCleanup(lead_in.stop)

    def chosen(self, *names, **options):
        roots = {"cpu": self.sealed, "gpu": self.kernels, "npu": self.stream}
        settings = {"cpu": {"hint": "latency", "threads": 0}, "gpu": {"precision": "f32"},
                    "npu": {"compiler": "plugin", "turbo": False}}
        for name, changed in options.items():
            settings[name].update(changed)
        return {name: (roots[name], digest(roots[name] / "cpu.json"), settings[name]) for name in names}

    def core(self, *, gpu_devices="GPU.0", gpu_graph=None, good=None):
        """A core whose GPU and NPU answer from the CPU and record how they were asked to compile."""
        real = ov.Core()
        core = MagicMock(wraps=real)
        core.available_devices = ["CPU", "GPU.0", "NPU.0"]
        core.set_property.return_value = None
        core.get_property.side_effect = lambda device, key: {"FULL_DEVICE_NAME": "test NPU", npu.driver_version: 12}[key]
        self.asked = []

        def compile_model(graph, device, options):
            if device == "CPU":
                return real.compile_model(graph, device, options)
            self.asked.append((device, dict(options)))
            inner = real.compile_model(gpu_graph if device == "GPU" and gpu_graph is not None else graph, "CPU", F32)
            model = MagicMock(side_effect=inner)
            model.get_property.side_effect = lambda key: {
                "EXECUTION_DEVICES": gpu_devices if device == "GPU" else "NPU.0", npu.compiler_version: 34,
                npu.compiler_type: npu.CompilerType.PLUGIN}[key]
            model.export_model.return_value = Blob(b"accurate" if hint.execution_mode in options else b"default")
            model.create_infer_request.side_effect = (
                inner.create_infer_request if good is None or device != "NPU"
                else lambda: Drifting(inner.create_infer_request(), good))
            return model
        core.compile_model.side_effect = compile_model
        return core

    def run_with(self, chosen, core=None, seconds=0.3):
        self.count += 1
        output = self.root / f"{self._testMethodName}-{self.count}.json"
        try:
            if core is None:
                return together(output, chosen, seconds)
            with patch("bundle.reference.deberta_together.ov.Core", return_value=core):
                return together(output, chosen, seconds)
        finally:
            self.report = json.loads(output.read_bytes()) if output.exists() else None

    def test_one_lane_is_counted_alone(self):
        report = self.run_with(self.chosen("cpu"))
        self.assertEqual(report, self.report)
        self.assertEqual((report["status"], report["stage"]), ("measured", "complete"))
        lane = report["lanes"]["cpu"]
        self.assertEqual((lane["devices"], lane["requests"], lane["inside"], lane["outside"]), (["CPU"], 1, 2, []))
        self.assertEqual(lane["config"], {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"})
        self.assertEqual(lane["cpu_sha256"], digest(self.sealed / "cpu.json"))
        self.assertGreater(report["alone"]["cpu"], 0)
        self.assertNotIn("together", report)

    def test_the_throughput_hint_runs_the_requests_openvino_asks_for(self):
        report = self.run_with(self.chosen("cpu", cpu={"hint": "throughput", "threads": 2}))
        lane = report["lanes"]["cpu"]
        self.assertEqual(lane["config"], {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "THROUGHPUT",
                                          "INFERENCE_NUM_THREADS": "2"})
        self.assertGreaterEqual(lane["requests"], 1)
        self.assertGreater(report["alone"]["cpu"], 0)

    def test_three_lanes_are_counted_alone_and_then_at_once(self):
        report = self.run_with(self.chosen("cpu", "gpu", "npu", gpu={"precision": "f16"}, npu={"turbo": True}),
                               self.core())
        self.assertEqual(sorted(report["alone"]), ["cpu", "gpu", "npu"])
        at_once = report["together"]
        self.assertEqual(sorted(at_once["per_second"]), ["cpu", "gpu", "npu"])
        self.assertTrue(all(rate > 0 for rate in [*report["alone"].values(), *at_once["per_second"].values()]))
        self.assertAlmostEqual(at_once["total_per_second"], sum(at_once["per_second"].values()))
        self.assertGreater(at_once["seconds"], 0.25)
        gpu, plain, accurate = self.asked
        self.assertEqual(gpu, ("GPU", {"INFERENCE_PRECISION_HINT": "f16"}))
        # The NPU lane is the device check's compile: the named compiler, and accuracy mode for the marks.
        self.assertEqual([device for device, _ in (plain, accurate)], ["NPU", "NPU"])
        self.assertEqual([options[npu.compiler_type] for _, options in (plain, accurate)], [npu.CompilerType.PLUGIN] * 2)
        self.assertEqual([options.get(hint.execution_mode) for _, options in (plain, accurate)],
                         [None, hint.ExecutionMode.ACCURACY])
        self.assertEqual([options.get(npu.turbo) for _, options in (plain, accurate)], [None, True])
        lanes = report["lanes"]
        self.assertIs(lanes["npu"]["turbo"], True)
        self.assertEqual((lanes["npu"]["compiler"], lanes["npu"]["precise_layers"]), (str(npu.CompilerType.PLUGIN), 24))
        self.assertEqual((lanes["gpu"]["devices"], lanes["gpu"]["config"]), (["GPU.0"], {"INFERENCE_PRECISION_HINT": "f16"}))
        self.assertEqual([lanes[name]["inside"] for name in ("cpu", "gpu", "npu")], [2, 2, 2])

    def test_a_lane_that_gets_its_rows_wrong_is_not_counted(self):
        with self.assertRaisesRegex(ValueError, "the gpu lane has 2 of 2 cases outside the limits"):
            self.run_with(self.chosen("cpu", "gpu", "npu"), self.core(gpu_graph=self.other))
        self.assertEqual((self.report["status"], self.report["stage"]), ("failed", "gpu lane"))
        self.assertEqual(sorted(self.report["lanes"]), ["cpu", "gpu"])
        self.assertNotIn("alone", self.report)

    def test_a_frame_that_goes_wrong_under_load_fails_the_run(self):
        # Sound for the sealed cases and the lane's own timing, then wrong from the second check on.
        with self.assertRaisesRegex(ValueError, "npu: a frame left the limits under load"):
            self.run_with(self.chosen("cpu", "npu"), self.core(good=CHECK_EVERY), seconds=5.0)
        self.assertEqual((self.report["status"], self.report["stage"]), ("failed", "alone"))
        self.assertNotIn("together", self.report)

    def test_a_fallback_device_is_refused(self):
        for devices in ("CPU", ["GPU.0", "CPU"]):
            with self.subTest(devices=devices), self.assertRaisesRegex(ValueError, "unexpected execution devices"):
                self.run_with(self.chosen("gpu"), self.core(gpu_devices=devices))
            self.assertNotIn("inside", self.report["lanes"]["gpu"])

    def test_no_lane_and_a_wrong_digest_are_refused(self):
        with self.assertRaisesRegex(ValueError, "at least one lane"):
            self.run_with({})
        self.assertIsNone(self.report)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.run_with({"cpu": (self.sealed, "0" * 64, {"hint": "latency", "threads": 0})})
        self.assertEqual(self.report["stage"], "cpu lane")


if __name__ == "__main__":
    unittest.main()
