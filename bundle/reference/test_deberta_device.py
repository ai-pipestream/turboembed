"""CPU regressions for the device check: its references, its report, and what it refuses on an NPU."""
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
from .deberta_device import RUNS, WARMUP, check, exact_rows
from .deberta_rows import digest, frame
from .test_deberta_kernels import F32, SEQ, sealed

# The fixture's vocabulary has eleven pieces. None of these is a sealed case.
TEXTS = [[5, 5, 1], [10, 9, 8, 7, 6, 5], [2, 4], [1, 3, 7, 2]]


class Blob:
    def __init__(self, content):
        self.content = content

    def getvalue(self):
        return self.content


class DeviceTest(unittest.TestCase):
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
        cls.frames = cls.root / "frames"
        cls.frames.write_text("# test\n" + "".join(" ".join(map(str, ids)) + "\n" for ids in TEXTS), encoding="ascii")

    def setUp(self):
        self.count = 0

    def output(self):
        self.count += 1
        return self.root / f"{self._testMethodName}-{self.count}.json"

    def run_on(self, where, root=None, **options):
        root = root or self.stream
        output = self.output()
        return check(root, digest(root / "cpu.json"), output, where, **options), output

    def held_out(self):
        return {"frames": self.frames, "sealed": self.sealed, "sealed_sha256": digest(self.sealed / "cpu.json")}

    def test_the_sealed_cases_on_the_cpu_and_on_the_emulated_device(self):
        for where in ("cpu", "f16"):
            with self.subTest(where=where):
                report, output = self.run_on(where)
                self.assertEqual(json.loads(output.read_bytes()), report)
                self.assertEqual((report["status"], report["stage"], report["on"]), ("measured", "complete", where))
                self.assertEqual([row["length"] for row in report["texts"]], [2, SEQ])
                self.assertEqual((report["inside"], report["outside"]), (2, []))
                self.assertEqual((report["timed_length"], report["warmup"], report["runs"]), (SEQ, WARMUP, RUNS))
                self.assertLessEqual(report["p50_ms"], report["p95_ms"])
                self.assertEqual(report["max_abs"], max(row["max_abs"] for row in report["texts"]))
                self.assertNotIn("frames_sha256", report)
                self.assertNotIn("compiler", report)

    def test_rounding_to_f16_shows_in_the_rows(self):
        exact, _ = self.run_on("cpu")
        rounded, _ = self.run_on("f16")
        self.assertGreater(rounded["rms"], 2 * exact["rms"])

    def test_other_texts_are_held_to_the_sealed_export_before_its_last_rounding(self):
        report, _ = self.run_on("cpu", **self.held_out())
        self.assertEqual([row["length"] for row in report["texts"]], [len(ids) for ids in TEXTS])
        self.assertEqual((report["inside"], report["frames_sha256"]), (len(TEXTS), digest(self.frames)))
        self.assertEqual(report["sealed_cpu_sha256"], digest(self.sealed / "cpu.json"))
        self.assertEqual(report["timed_length"], SEQ)
        # The reference keeps what the F16 output would round away: the sealed export against itself
        # differs by that rounding and by nothing else.
        own, _ = self.run_on("cpu", root=self.sealed, **self.held_out())
        self.assertLess(0, own["max_abs"])
        self.assertLess(own["max_abs"], 2e-3)
        core = ov.Core()
        graph = core.read_model(str(self.sealed / "model.xml"))
        ids = [np.array(one, np.int32) for one in TEXTS]
        wide = exact_rows(core, graph, ids, SEQ)
        narrow = [core.compile_model(graph, "CPU", F32)(frame(one, SEQ))[0][0, :len(one)] for one in ids]
        self.assertEqual([rows.dtype for rows in wide], [np.float32] * len(TEXTS))
        for rows, rounded in zip(wide, narrow, strict=True):
            np.testing.assert_array_equal(rows.astype(np.float16), rounded)

    def test_frames_need_their_sealed_export(self):
        for options in ({"frames": self.frames}, {"frames": self.frames, "sealed": self.sealed}):
            with self.subTest(options=sorted(options)), self.assertRaisesRegex(ValueError, "need the sealed export"):
                self.run_on("cpu", **options)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.run_on("cpu", frames=self.frames, sealed=self.sealed, sealed_sha256="0" * 64)
        long = self.root / "long"
        long.write_text(" ".join(["1"] * (SEQ + 1)) + "\n", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "calibration frames of 2 to"):
            self.run_on("cpu", frames=long, sealed=self.sealed, sealed_sha256=digest(self.sealed / "cpu.json"))

    def test_a_text_outside_the_limits_fails_after_its_report(self):
        # An export whose rows are not the sealed ones: the same graph with one more layer of weights.
        other = self.root / "other"
        if not other.exists():
            tmp = self.root / "deeper"
            tmp.mkdir()
            deeper, _ = sealed(tmp, 1)
            deeper.rename(other)
        output = self.output()
        with self.assertRaisesRegex(ValueError, "texts outside the limits, see the report"):
            check(other, digest(other / "cpu.json"), output, "cpu", **self.held_out())
        report = json.loads(output.read_bytes())
        self.assertEqual((report["status"], report["stage"]), ("failed", "rows"))
        self.assertEqual(len(report["texts"]), len(TEXTS))
        self.assertTrue(report["outside"])
        self.assertEqual(report["inside"] + len(report["outside"]), len(TEXTS))
        self.assertEqual([bool(row["failed_limits"]) for row in report["texts"]],
                         [row["text"] in report["outside"] for row in report["texts"]])
        with self.assertRaises(FileExistsError):
            check(other, digest(other / "cpu.json"), output, "cpu", **self.held_out())

    def npu(self, *, devices="NPU.0", built=npu.CompilerType.PLUGIN, blob=None):
        """A core whose NPU answers with the CPU's rows and records how it was asked to compile.

        `blob` gives the bytes a compile exports for its options. Without one
        the compiler builds another blob in accuracy mode, whatever the clock.
        """
        blob = blob or (lambda options: b"accurate" if hint.execution_mode in options else b"default")
        real = ov.Core()
        core = MagicMock(wraps=real)
        core.available_devices = ["CPU", "NPU.0"]
        core.set_property.return_value = None
        core.get_property.side_effect = lambda device, key: {"FULL_DEVICE_NAME": "test NPU", npu.driver_version: 12}[key]
        asked = []

        def compile_model(graph, device, options):
            if device != "NPU":
                return real.compile_model(graph, device, options)
            asked.append(dict(options))
            model = MagicMock(side_effect=real.compile_model(graph, "CPU", F32))
            model.get_property.side_effect = lambda key: {
                "EXECUTION_DEVICES": devices, npu.compiler_version: 34, npu.compiler_type: built}[key]
            model.export_model.return_value = Blob(blob(options))
            return model
        core.compile_model.side_effect = compile_model
        return core, asked

    def on_npu(self, where, root=None, turbo=False, **fake):
        root = root or self.stream
        core, asked = self.npu(**fake)
        output = self.output()
        try:
            with patch("bundle.reference.deberta_device.ov.Core", return_value=core):
                check(root, digest(root / "cpu.json"), output, where, turbo=turbo)
        finally:
            self.report = json.loads(output.read_bytes())
        return self.report, asked

    def test_a_marked_export_compiles_in_accuracy_mode_with_the_named_compiler(self):
        for where, kind in (("plugin", npu.CompilerType.PLUGIN), ("driver", npu.CompilerType.DRIVER)):
            with self.subTest(where=where):
                report, asked = self.on_npu(where, built=kind)
                self.assertEqual([options[npu.compiler_type] for options in asked], [kind, kind])
                self.assertTrue(all(options[npu.bypass_umd_caching] is True for options in asked))
                self.assertEqual([options.get(hint.execution_mode) for options in asked],
                                 [None, hint.ExecutionMode.ACCURACY])
                self.assertEqual((report["status"], report["on"], report["compiler"]), ("measured", where, str(kind)))
                self.assertEqual((report["device"], report["driver_version"], report["compiler_version"]),
                                 ("test NPU", 12, 34))
                self.assertEqual((report["devices"], report["execution_mode"]), (["NPU.0"], "ACCURACY"))
                self.assertEqual(report["precise_layers"], 24)
                self.assertNotEqual(report["default_mode_blob_sha256"], report["blob_sha256"])
                self.assertEqual(report["inside"], 2)

    def test_turbo_is_asked_of_both_compared_compiles_and_recorded(self):
        report, asked = self.on_npu("plugin", turbo=True)
        self.assertEqual([options.get(npu.turbo) for options in asked], [True, True])
        self.assertIs(report["turbo"], True)
        plain, asked = self.on_npu("plugin")
        self.assertEqual([npu.turbo in options for options in asked], [False, False])
        self.assertNotIn("turbo", plain)
        # Only an NPU has the mode.
        output = self.output()
        with self.assertRaisesRegex(ValueError, "turbo is a mode of the NPU"):
            check(self.stream, digest(self.stream / "cpu.json"), output, "cpu", turbo=True)
        self.assertEqual(json.loads(output.read_bytes())["status"], "failed")

    def test_an_unmarked_export_compiles_once_as_it_is(self):
        report, asked = self.on_npu("plugin", root=self.kernels)
        self.assertEqual(len(asked), 1)
        self.assertNotIn(hint.execution_mode, asked[0])
        self.assertNotIn("precise_layers", report)
        self.assertNotIn("blob_sha256", report)
        self.assertEqual(report["status"], "measured")

    def test_one_compiler_never_stands_for_the_other(self):
        for where, built in (("driver", npu.CompilerType.PLUGIN), ("plugin", npu.CompilerType.DRIVER)):
            with self.subTest(where=where), self.assertRaisesRegex(ValueError, f"not the {where} compiler"):
                self.on_npu(where, built=built)
            self.assertEqual((self.report["status"], self.report["compiler"]), ("failed", str(built)))
            self.assertNotIn("texts", self.report)

    def test_a_compiler_that_ignores_the_marks_is_refused(self):
        with self.assertRaisesRegex(ValueError, "ignored the precision marks"):
            self.on_npu("plugin", blob=lambda options: b"same")
        self.assertEqual(self.report["status"], "failed")
        self.assertNotIn("texts", self.report)

    def test_a_blob_changed_by_turbo_does_not_hide_ignored_marks(self):
        # This compiler writes the turbo request into its blob and does not read the marks.
        with self.assertRaisesRegex(ValueError, "ignored the precision marks"):
            self.on_npu("plugin", turbo=True, blob=lambda options: b"turbo" if npu.turbo in options else b"same")
        self.assertEqual(self.report["status"], "failed")
        self.assertNotIn("texts", self.report)

    def test_a_fallback_device_is_refused(self):
        for devices in ("CPU", ["NPU.0", "CPU"], "GPU.0"):
            with self.subTest(devices=devices), self.assertRaisesRegex(ValueError, "unexpected execution devices"):
                self.on_npu("plugin", devices=devices)
            self.assertNotIn("texts", self.report)

    def test_a_machine_without_an_npu_is_refused(self):
        core, _ = self.npu()
        core.available_devices = ["CPU", "GPU.0"]
        output = self.output()
        with patch("bundle.reference.deberta_device.ov.Core", return_value=core), \
                self.assertRaisesRegex(RuntimeError, "NPU unavailable"):
            check(self.stream, digest(self.stream / "cpu.json"), output, "plugin")
        self.assertEqual(json.loads(output.read_bytes())["stage"], "compile")


if __name__ == "__main__":
    unittest.main()
