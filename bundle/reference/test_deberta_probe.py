"""Test the DeBERTa NPU probe on what a host without an NPU can run for real.

The probe's checks take the property values an Intel NPU reported, the
export checks, measurements and staged replay run on the OpenVINO CPU
plugin, and the report is the one the probe writes on this host. Compiling
with the driver (whole or in stages), exporting and reimporting the blobs
and the NPU rows run only on an NPU host: that is the hardware run in
docs/npu.md, not these tests. Without a device the NPU plugin still answers
what it is asked, so the tests hold the probe's driver settings to it.

Run from the repository root:
python -m unittest bundle.reference.test_deberta_probe
"""
import json
from pathlib import Path
import platform
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import openvino as ov
from openvino.properties import hint
from openvino.properties import intel_npu as npu

from .deberta_probe import (DRIVER, FRESH, HOST_CPU, LOADS, build, check_device, check_driver, compile_fresh,
                            device_list, full_frame, import_blob, is_npu, measure, probe, read_export, replay,
                            run,
                            require_compiler_version, require_driver_compiler,
                            require_identity, require_npu, require_one_npu, require_same_devices,
                            require_within_limits)
from .deberta_rows import digest, failed_cpu_limits, precise_layers, within_cpu_limits
from .deberta_stages import StagedEncoder
from .deberta_stream import save_marked

# What OpenVINO reported on the Windows Intel NPU host with the driver
# compiler selected: the device name, the driver version (driver
# 32.0.100.4778) and the driver compiler version.
DEVICE = "Intel(R) AI Boost"
DRIVER_VERSION = 1004778
COMPILER_VERSION = 524289
# What the fresh driver compile and its reimported blob answered there: one
# execution device, NPU, and the same compiler version. OpenVINO 2026.5
# refuses NPU_COMPILER_TYPE on the reimported blob.
FRESH_MODEL = {"EXECUTION_DEVICES": "NPU", "NPU_COMPILER_VERSION": COMPILER_VERSION,
               "NPU_COMPILER_TYPE": npu.CompilerType.DRIVER}
IMPORTED_MODEL = {"EXECUTION_DEVICES": "NPU", "NPU_COMPILER_VERSION": COMPILER_VERSION}


def recorded(properties):
    """Answer property reads from `properties`.

    A key not there raises the last line of what OpenVINO 2026.5 raised for
    NPU_COMPILER_TYPE on the reimported blob on the Windows host.
    """
    def read(key):
        if key not in properties:
            raise RuntimeError(f"Unsupported configuration key: {key}")
        return properties[key]
    return read


class RecordedModel:
    """One loaded submission, answering the recorded NPU properties."""

    def __init__(self, properties):
        self._read = recorded(properties)

    def get_property(self, key):
        return self._read(key)


class RecordedCore:
    """The load paths answering what each submission reported on the NPU host.

    Every load returns a model whose `get_property` answers the next recorded
    property set, so a test can stage what each submission answered. The
    probe's own loaders run against this core, and the calls they made are
    kept, so a test shows which route `build` took and with what config.
    """

    def __init__(self, *property_sets):
        self.property_sets = list(property_sets)
        self.loads = []

    def compile_model(self, source, device, config):
        self.loads.append(("compile", device, dict(config)))
        return RecordedModel(self.property_sets.pop(0))

    def import_model(self, source, device, config):
        self.loads.append(("import", device, dict(config)))
        return RecordedModel(self.property_sets.pop(0))


class RecordedHost:
    """The NPU host as `run` sees it, with each NPU load run by the CPU plugin.

    The core answers the device, driver and compiler the Windows NPU host
    reported, and every model loaded for the NPU answers the recorded
    properties of its route. The frames run for real: an NPU load compiles
    `npu_graph` (or the graph `run` passed) on the CPU plugin, and an import
    reads back the blob `run` exported. The settings and loads are kept.
    """

    def __init__(self, npu_graph=None, imported=IMPORTED_MODEL, driver_version=DRIVER_VERSION, blob_graph=None):
        self.core = ov.Core()
        self.available_devices = ["CPU", "NPU"]
        self.npu_graph, self.imported, self.blob_graph = npu_graph, imported, blob_graph
        self.identity = {"FULL_DEVICE_NAME": DEVICE, "NPU_DRIVER_VERSION": driver_version,
                         "NPU_COMPILER_VERSION": COMPILER_VERSION}
        self.settings, self.loads, self.models = [], [], []

    def read_model(self, *paths):
        return self.core.read_model(*paths)

    def set_property(self, device, config):
        self.settings.append((device, dict(config)))

    def get_property(self, device, key):
        return recorded(self.identity)(key)

    def on_npu(self, compiled, properties):
        self.models.append(RunningModel(compiled, properties))
        return self.models[-1]

    def compile_model(self, source, device, config):
        self.loads.append(("compile", device, dict(config)))
        if device == "CPU":
            return self.core.compile_model(source, "CPU", config)
        return self.on_npu(self.core.compile_model(self.npu_graph or source, "CPU", HOST_CPU), FRESH_MODEL)

    def import_model(self, blob, device, config):
        self.loads.append(("import", device, dict(config)))
        compiled = self.core.import_model(blob, "CPU")
        if self.blob_graph is not None:
            # The blob imported, but its rows are those of another graph.
            compiled = self.core.compile_model(self.blob_graph, "CPU", HOST_CPU)
        return self.on_npu(compiled, self.imported)


class RunningModel(RecordedModel):
    """A CPU-compiled model answering the recorded NPU properties, counting its frames."""

    def __init__(self, compiled, properties):
        super().__init__(properties)
        self.compiled, self.frames = compiled, 0

    def __call__(self, inputs):
        self.frames += 1
        return self.compiled(inputs)

    def export_model(self):
        return self.compiled.export_model()


class MarkReadingHost(RecordedHost):
    """A recorded NPU host whose compiler reads the precision marks.

    Its accuracy-mode compile is the recorded host's. Its default-mode
    compile lowers the marked layers, so it builds another blob: here
    that of `default_graph`. `marks` keeps the marked layers of every
    graph the NPU was given.
    """

    def __init__(self, default_graph):
        super().__init__()
        self.default_graph, self.marks = default_graph, []

    def compile_model(self, source, device, config):
        if device == "CPU":
            return super().compile_model(source, device, config)
        self.marks.append(precise_layers(source))
        if hint.execution_mode in config:
            return super().compile_model(source, device, config)
        self.loads.append(("compile", device, dict(config)))
        return self.on_npu(self.core.compile_model(self.default_graph, "CPU", HOST_CPU), FRESH_MODEL)


class MarkBlindHost(RecordedHost):
    """A recorded NPU host whose compiler does not read the marks: both modes build one blob.

    The CPU plugin stands in for the compiler here, and it names its layers
    anew on every compile, so two compiles of one graph do not export the
    same bytes. This host answers every NPU compile with its first build.
    """

    def compile_model(self, source, device, config):
        if device == "CPU":
            return super().compile_model(source, device, config)
        self.loads.append(("compile", device, dict(config)))
        built = self.models[0].compiled if self.models else self.core.compile_model(source, "CPU", HOST_CPU)
        return self.on_npu(built, FRESH_MODEL)


def graph(seq, body, element=ov.Type.f16):
    """Fixed [1, seq] I32 ids and mask in, `body` as a [1, seq, 1] row out."""
    ops = ov.opset11
    ids = ops.parameter([1, seq], np.int32, name="input_ids")
    mask = ops.parameter([1, seq], np.int32, name="attention_mask")
    values = ops.unsqueeze(ops.convert(body(ops, ids, mask), element), np.array([2], np.int64))
    return ov.Model([values], [ids, mask])


def rows(ops, ids, mask):
    return ops.add(ids, mask)


def drifted(ops, ids, mask):
    # About 0.03 off every row: inside the cosine limit, outside max abs,
    # as the NPU rows of the GLiNER small s256 export were.
    return ops.add(ops.convert(rows(ops, ids, mask), "f32"), np.array(0.03, np.float32))


def zero_from_two(ops, ids, mask):
    # The rows of every ID from 2 on come out zero, as the first live row
    # did on the NPU for the exports it could not run.
    return ops.multiply(rows(ops, ids, mask), ops.convert(ops.less(ids, np.array(2, np.int32)), "i32"))


def first_stage(scale=1):
    """IDs and mask in, a [1, 2, 1] F32 hidden state out, times `scale`."""
    ops = ov.opset11
    ids = ops.parameter([1, 2], np.int32, name="input_ids")
    mask = ops.parameter([1, 2], np.int32, name="attention_mask")
    hidden = ops.multiply(ops.convert(rows(ops, ids, mask), "f32"), np.array(scale, np.float32))
    return ov.Model([ops.unsqueeze(hidden, np.array([2], np.int64))], [ids, mask])


def last_stage(seq=2):
    """The hidden state and mask in, the F16 row out."""
    ops = ov.opset11
    hidden = ops.parameter([1, seq, 1], np.float32, name="hidden")
    mask = ops.parameter([1, seq], np.int32, name="attention_mask")
    return ov.Model([ops.convert(hidden, "f16")], [hidden, mask])


class Export(unittest.TestCase):
    """A two-case export: IDs 1 (padded to [1, 0]) and 2, 3 (full)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "measurement.json"
        ov.save_model(graph(2, rows), str(self.root / "model.xml"))
        np.savez(self.root / "cases.npz", ids=np.array([1, 2, 3], np.int32),
                 expected=np.array([[2], [3], [4]], np.float32))
        self.cpu = {
            "device": "CPU", "model": "test", "manifest_sha256": "0" * 64, "fixed_batch": 1, "fixed_seq": 2,
            "xml_sha256": digest(self.root / "model.xml"), "bin_sha256": digest(self.root / "model.bin"),
            "cases_sha256": digest(self.root / "cases.npz"),
            "cases": [{"length": n, "min_cosine": 1, "max_abs": 0} for n in (1, 2)],
        }
        self.write_receipt()

    def write_receipt(self):
        path = self.root / "cpu.json"
        path.write_text(json.dumps(self.cpu), encoding="utf-8")
        self.sha = digest(path)

    def read(self):
        return json.loads(self.output.read_bytes())

    def cases(self):
        return read_export(ov.Core(), self.root, self.sha, {})[1]

    def compile(self, model):
        return ov.Core().compile_model(model, "CPU", HOST_CPU)


class DecisionTest(unittest.TestCase):
    """The probe's verdicts on what the NPU plugin reports."""

    def test_npu_listed(self):
        for available in (["CPU", "GPU", "NPU"], ["NPU"], ["CPU", "NPU.0"], ["NPU.1"]):
            with self.subTest(available=available):
                require_npu(available)
        for available in (["CPU"], ["CPU", "GPU.0", "GPU.1"], [], ["NPU.x"], ["HETERO"]):
            with self.subTest(available=available):
                with self.assertRaisesRegex(RuntimeError, "NPU unavailable"):
                    require_npu(available)
        with self.assertRaises(RuntimeError) as refusal:
            require_npu(["CPU", "GPU"])
        self.assertEqual(str(refusal.exception), "NPU unavailable, detected ['CPU', 'GPU']")

    def test_driver_identity(self):
        require_identity(DEVICE, DRIVER_VERSION, COMPILER_VERSION)
        for identity in (("", DRIVER_VERSION, COMPILER_VERSION), (DEVICE, 0, COMPILER_VERSION),
                         (DEVICE, DRIVER_VERSION, 0), (DEVICE, None, None)):
            with self.subTest(identity=identity):
                with self.assertRaisesRegex(ValueError, "missing driver or compiler identity"):
                    require_identity(*identity)

    def test_one_npu_runs_the_model(self):
        # The plugin answers EXECUTION_DEVICES with a string or a list.
        self.assertEqual(device_list("NPU"), ["NPU"])
        self.assertEqual(device_list(["NPU"]), ["NPU"])
        for devices in (["NPU"], ["NPU.0"], ["NPU.1"]):
            with self.subTest(devices=devices):
                require_one_npu(devices)
        for devices in (["CPU"], ["CPU", "NPU"], ["NPU", "NPU.1"], ["GPU.0"], [], ["NPU.x"]):
            with self.subTest(devices=devices):
                with self.assertRaisesRegex(ValueError, "unexpected execution devices"):
                    require_one_npu(devices)

    def test_driver_compiler(self):
        require_compiler_version(COMPILER_VERSION, COMPILER_VERSION)
        with self.assertRaisesRegex(ValueError, "compiler version mismatch"):
            require_compiler_version(COMPILER_VERSION + 1, COMPILER_VERSION)
        require_driver_compiler(npu.CompilerType.DRIVER)
        for compiler in (npu.CompilerType.PLUGIN, npu.CompilerType.PREFER_PLUGIN):
            with self.subTest(compiler=compiler):
                with self.assertRaisesRegex(ValueError, f"compiled by {compiler}, not the driver compiler"):
                    require_driver_compiler(compiler)

    def test_stages_and_blob_keep_the_device(self):
        for change in ("stages", "cached model"):
            with self.subTest(change=change):
                require_same_devices(["NPU"], ["NPU"], change)
                with self.assertRaisesRegex(ValueError, f"^{change} changed execution device$"):
                    require_same_devices(["NPU"], ["NPU.1"], change)

    def test_case_limits(self):
        for error, cosine, failed in [
            (0.024, 0.99999, []),
            (0.025, 1, ["max_abs"]),
            (0.008, 0.99998, ["min_cosine"]),
            # The worst NPU row of the GLiNER small s256 export.
            (0.07115, 0.9999839, ["max_abs", "min_cosine"]),
            (float("nan"), float("nan"), ["max_abs", "min_cosine"]),
        ]:
            row = {"max_abs": error, "min_cosine": cosine}
            with self.subTest(row=row):
                self.assertEqual(failed_cpu_limits(row), failed)
                self.assertEqual(within_cpu_limits(row), not failed)

    def test_every_run_within_limits(self):
        passed, failed = {"within_cpu_limits": True}, {"within_cpu_limits": False}
        require_within_limits(passed, passed, passed)
        for results in ((failed, passed, passed), (passed, passed, failed)):
            with self.subTest(results=results):
                with self.assertRaisesRegex(ValueError, "outside CPU limits"):
                    require_within_limits(*results)


class RecordedModelTest(unittest.TestCase):
    """`check_device` and `check_driver` on what a driver-compiled model answered."""

    def test_fresh_compile(self):
        result = {}
        check_driver(recorded(FRESH_MODEL), result, COMPILER_VERSION)
        self.assertEqual(result, {"devices": ["NPU"], "compiler_version": COMPILER_VERSION,
                                  "compiler": str(npu.CompilerType.DRIVER)})

    def test_reimported_blob(self):
        # check_device never asks for the compiler type, which the blob refuses.
        result = {}
        check_device(recorded(IMPORTED_MODEL), result, COMPILER_VERSION)
        self.assertEqual(result, {"devices": ["NPU"], "compiler_version": COMPILER_VERSION})
        # check_driver gets past the device and version, then asks for it.
        result = {}
        with self.assertRaisesRegex(RuntimeError, "NPU_COMPILER_TYPE"):
            check_driver(recorded(IMPORTED_MODEL), result, COMPILER_VERSION)
        self.assertEqual(result, {"devices": ["NPU"], "compiler_version": COMPILER_VERSION})

    def test_unanswered_reads(self):
        # A read the model refuses stops the check there, with what was read so far kept.
        for check in (check_device, check_driver):
            for missing, kept in (("EXECUTION_DEVICES", {}), ("NPU_COMPILER_VERSION", {"devices": ["NPU"]})):
                with self.subTest(check=check.__name__, missing=missing):
                    properties = {key: value for key, value in FRESH_MODEL.items() if key != missing}
                    result = {}
                    with self.assertRaisesRegex(RuntimeError, missing):
                        check(recorded(properties), result, COMPILER_VERSION)
                    self.assertEqual(result, kept)

    def test_device_list_forms(self):
        for devices, listed in (("NPU", ["NPU"]), (["NPU"], ["NPU"]), ("NPU.0", ["NPU.0"]), (["NPU.1"], ["NPU.1"])):
            with self.subTest(devices=devices):
                result = {}
                check_device(recorded({**IMPORTED_MODEL, "EXECUTION_DEVICES": devices}), result, COMPILER_VERSION)
                self.assertEqual(result["devices"], listed)

    def test_build_checks_each_load(self):
        fresh, cached = LOADS[False], LOADS[True]
        self.assertEqual((fresh[0], fresh[2]), (compile_fresh, "compile_ms"))
        self.assertEqual((cached[0], cached[2]), (import_blob, "import_ms"))
        fresh[1](recorded(FRESH_MODEL), {}, COMPILER_VERSION)
        with self.assertRaisesRegex(ValueError, "not the driver compiler"):
            fresh[1](recorded({**FRESH_MODEL, "NPU_COMPILER_TYPE": npu.CompilerType.PLUGIN}), {}, COMPILER_VERSION)
        cached[1](recorded(IMPORTED_MODEL), {}, COMPILER_VERSION)
        with self.assertRaisesRegex(ValueError, "compiler version mismatch"):
            cached[1](recorded({**IMPORTED_MODEL, "NPU_COMPILER_VERSION": COMPILER_VERSION + 1}), {}, COMPILER_VERSION)

    def test_refusals(self):
        other = COMPILER_VERSION + 1
        for check, properties, error, kept in [
            # The device comes first: a model on another device is not asked for a compiler version.
            (check_device, {"EXECUTION_DEVICES": ["CPU", "NPU"]}, r"unexpected execution devices \['CPU', 'NPU'\]",
             {"devices": ["CPU", "NPU"]}),
            (check_device, {**IMPORTED_MODEL, "NPU_COMPILER_VERSION": other}, "compiler version mismatch",
             {"devices": ["NPU"], "compiler_version": other}),
            (check_driver, {**FRESH_MODEL, "NPU_COMPILER_VERSION": other}, "compiler version mismatch",
             {"devices": ["NPU"], "compiler_version": other}),
            (check_driver, {**FRESH_MODEL, "NPU_COMPILER_TYPE": npu.CompilerType.PLUGIN},
             "compiled by CompilerType.PLUGIN, not the driver compiler",
             {"devices": ["NPU"], "compiler_version": COMPILER_VERSION, "compiler": "CompilerType.PLUGIN"}),
            (check_driver, {**FRESH_MODEL, "NPU_COMPILER_TYPE": npu.CompilerType.PREFER_PLUGIN},
             "compiled by CompilerType.PREFER_PLUGIN, not the driver compiler",
             {"devices": ["NPU"], "compiler_version": COMPILER_VERSION, "compiler": "CompilerType.PREFER_PLUGIN"}),
        ]:
            with self.subTest(check=check.__name__, properties=properties):
                result = {}
                with self.assertRaisesRegex(ValueError, error):
                    check(recorded(properties), result, COMPILER_VERSION)
                self.assertEqual(result, kept)


class BuildTest(unittest.TestCase):
    """`build` on submissions answering the recorded NPU properties.

    The real `build` control flow runs: its loaders load through this core,
    and each loaded model answers only what the Windows NPU host recorded.
    """

    def test_fresh_submission_is_checked(self):
        core = RecordedCore(FRESH_MODEL)
        result = {}
        models = build(core, ["graph"], COMPILER_VERSION, result)
        self.assertEqual(len(models), 1)
        self.assertEqual(result["devices"], ["NPU"])
        self.assertEqual(result["compiler"], str(npu.CompilerType.DRIVER))
        self.assertEqual(result["compiler_version"], COMPILER_VERSION)
        self.assertGreaterEqual(result["compile_ms"], 0)
        self.assertEqual(core.loads, [("compile", "NPU", FRESH)])

    def test_a_mode_reaches_every_fresh_compile_and_no_import(self):
        accurate = hint.ExecutionMode.ACCURACY
        core = RecordedCore(FRESH_MODEL, FRESH_MODEL, IMPORTED_MODEL)
        build(core, ["first", "second"], COMPILER_VERSION, {}, mode=accurate)
        # A blob keeps the mode it was compiled with.
        build(core, ["blob"], COMPILER_VERSION, {}, cached=True, mode=accurate)
        asked = {**FRESH, "EXECUTION_MODE_HINT": accurate}
        self.assertEqual(core.loads, [("compile", "NPU", asked), ("compile", "NPU", asked),
                                      ("import", "NPU", DRIVER)])

    def test_every_stage_is_checked(self):
        core = RecordedCore(FRESH_MODEL, FRESH_MODEL)
        result = {}
        models = build(core, ["first", "second"], COMPILER_VERSION, result)
        self.assertEqual(len(models), 2)
        self.assertEqual(result["devices"], ["NPU"])
        self.assertEqual(len(result["stages"]), 2)
        for index, record in enumerate(result["stages"], 1):
            self.assertEqual(record["stage"], index)
            self.assertEqual(record["devices"], ["NPU"])
            self.assertGreaterEqual(record["compile_ms"], 0)
        self.assertEqual(result["compile_ms"], sum(record["compile_ms"] for record in result["stages"]))
        self.assertEqual([load[0] for load in core.loads], ["compile", "compile"])

    def test_cached_blob_is_checked_without_the_compiler_type(self):
        # The reimported blob refuses NPU_COMPILER_TYPE, so the cached route
        # must hold it to the device and version only.
        core = RecordedCore(IMPORTED_MODEL)
        result = {}
        models = build(core, ["blob"], COMPILER_VERSION, result, cached=True, devices=["NPU"])
        self.assertEqual(len(models), 1)
        self.assertEqual(sorted(result), ["compiler_version", "devices", "import_ms"])
        self.assertEqual(result["devices"], ["NPU"])
        self.assertEqual(result["compiler_version"], COMPILER_VERSION)
        self.assertGreaterEqual(result["import_ms"], 0)
        self.assertEqual(core.loads, [("import", "NPU", DRIVER)])

    def test_plugin_compiled_submission_is_refused(self):
        core = RecordedCore({**FRESH_MODEL, "NPU_COMPILER_TYPE": npu.CompilerType.PLUGIN})
        result = {}
        with self.assertRaisesRegex(ValueError, "not the driver compiler"):
            build(core, ["graph"], COMPILER_VERSION, result)
        # A refused build keeps its device and compiler diagnostics, no timing.
        self.assertEqual(result, {"devices": ["NPU"], "compiler_version": COMPILER_VERSION,
                                  "compiler": "CompilerType.PLUGIN"})

    def test_mismatched_cached_blob_is_refused(self):
        core = RecordedCore({**IMPORTED_MODEL, "NPU_COMPILER_VERSION": COMPILER_VERSION + 1})
        result = {}
        with self.assertRaisesRegex(ValueError, "compiler version mismatch"):
            build(core, ["blob"], COMPILER_VERSION, result, cached=True)
        self.assertEqual(result, {"devices": ["NPU"], "compiler_version": COMPILER_VERSION + 1})

    def test_refused_property_read_keeps_no_timing(self):
        # The fresh route asks a reimported blob for its compiler type, which
        # the model refuses: the read error propagates with no timing stamped.
        core = RecordedCore(IMPORTED_MODEL)
        result = {}
        with self.assertRaisesRegex(RuntimeError, "NPU_COMPILER_TYPE"):
            build(core, ["graph"], COMPILER_VERSION, result)
        self.assertEqual(result, {"devices": ["NPU"], "compiler_version": COMPILER_VERSION})

    def test_import_on_another_device_than_the_fresh_build_is_refused(self):
        core = RecordedCore({**IMPORTED_MODEL, "EXECUTION_DEVICES": "NPU.1"})
        result = {}
        with self.assertRaisesRegex(ValueError, "cached model changed execution device"):
            build(core, ["blob"], COMPILER_VERSION, result, cached=True, devices=["NPU"])
        self.assertEqual(result, {"devices": ["NPU.1"], "compiler_version": COMPILER_VERSION})

    def test_stage_on_another_device_is_refused(self):
        core = RecordedCore(FRESH_MODEL, {**FRESH_MODEL, "EXECUTION_DEVICES": "NPU.1"})
        result = {}
        with self.assertRaisesRegex(ValueError, "stages changed execution device"):
            build(core, ["first", "second"], COMPILER_VERSION, result)
        # Only the accepted stage is recorded and timed.
        stage, = result["stages"]
        self.assertEqual(stage["devices"], ["NPU"])
        self.assertIn("compile_ms", stage)
        self.assertNotIn("compile_ms", result)


class PluginTest(Export):
    """What the probe asks of the installed OpenVINO plugins."""

    def npu_plugin(self):
        core = ov.Core()
        if "NPU" not in core.get_versions("NPU"):
            self.skipTest(f"OpenVINO for {platform.machine()} ships no NPU plugin, so the probe cannot run here")
        return core

    def test_driver_settings(self):
        self.assertEqual(DRIVER, {"NPU_COMPILER_TYPE": npu.CompilerType.DRIVER})
        self.assertEqual(FRESH, {**DRIVER, "NPU_BYPASS_UMD_CACHING": True})
        self.assertEqual(HOST_CPU, {"INFERENCE_PRECISION_HINT": "f32"})
        core = self.npu_plugin()
        # The plugin takes these settings with or without a device.
        supported = core.get_property("NPU", "SUPPORTED_PROPERTIES")
        for key in FRESH:
            self.assertEqual(supported[key], "RW", key)
        core.set_property("NPU", FRESH)
        self.assertEqual(core.get_property("NPU", npu.compiler_type), npu.CompilerType.DRIVER)
        self.assertIs(core.get_property("NPU", npu.bypass_umd_caching), True)

    def test_refuse_a_model_on_another_device(self):
        model = self.compile(graph(2, rows))
        for check in (check_device, check_driver):
            with self.subTest(check=check.__name__):
                result = {}
                with self.assertRaisesRegex(ValueError, r"unexpected execution devices \['CPU'\]"):
                    check(model.get_property, result, COMPILER_VERSION)
                self.assertEqual(result, {"devices": ["CPU"]})

    def test_build_asks_for_the_driver_compiler(self):
        # Without a device the plugin compiler fails to load, while the driver
        # compiler answers that it needs a device: build asked for the driver.
        core = self.npu_plugin()
        if any(is_npu(name) for name in core.available_devices):
            self.skipTest(f"this host lists {core.available_devices}: the hardware run in docs/npu.md covers it")
        model = graph(2, rows)
        for sources, kept in (([model], {}), ([model, model], {"stages": []})):
            with self.subTest(stages=len(sources)):
                result = {}
                with self.assertRaisesRegex(RuntimeError, "The driver compiler requires a valid device"):
                    build(core, sources, COMPILER_VERSION, result)
                self.assertEqual(result, kept)


class ReadExportTest(Export):
    def test_read_verified_export(self):
        report = {}
        model, cases = read_export(ov.Core(), self.root, self.sha, report)
        self.assertEqual(report, {key: self.cpu[key] for key in (
            "model", "manifest_sha256", "fixed_seq", "fixed_batch", "xml_sha256", "bin_sha256", "cases_sha256")})
        self.assertEqual({port.any_name for port in model.inputs}, {"input_ids", "attention_mask"})
        (padded, first), (full, second) = cases
        np.testing.assert_array_equal(padded["input_ids"], [[1, 0]])
        np.testing.assert_array_equal(padded["attention_mask"], [[1, 0]])
        np.testing.assert_array_equal(full["input_ids"], [[2, 3]])
        np.testing.assert_array_equal(full["attention_mask"], [[1, 1]])
        np.testing.assert_array_equal(first, [[2]])
        np.testing.assert_array_equal(second, [[3], [4]])
        self.assertIs(full_frame(cases), full)

    def test_tampered_inputs(self):
        report = {}
        with self.assertRaisesRegex(ValueError, "receipt digest"):
            read_export(ov.Core(), self.root, "0" * 64, report)
        for name in ("model.xml", "model.bin", "cases.npz"):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"x")
                with self.assertRaisesRegex(ValueError, f"{name} digest mismatch"):
                    read_export(ov.Core(), self.root, self.sha, report)
                path.write_bytes(original)
        # Refused before the model was read.
        self.assertEqual(report, {})

    def test_invalid_cases(self):
        self.cpu["cases"][0]["length"] = 2
        self.write_receipt()
        report = {}
        with self.assertRaisesRegex(ValueError, "case lengths"):
            read_export(ov.Core(), self.root, self.sha, report)
        self.assertEqual(report, {})


class MeasureTest(Export):
    """`measure` on models the CPU plugin compiled and ran."""

    def test_host_cpu_rows(self):
        result = {}
        measure(self.compile(graph(2, rows)), self.cases(), result)
        self.assertTrue(result["within_cpu_limits"])
        for row, length in zip(result["cases"], (1, 2), strict=True):
            self.assertGreaterEqual(row.pop("inference_ms"), 0)
            self.assertEqual(row, {"case": length, "length": length, "max_abs": 0.0, "min_cosine": 1.0,
                                   "failed_limits": []})
        self.assertEqual((result["warmup"], result["runs"]), (5, 50))
        self.assertLessEqual(0, result["p50_ms"])
        self.assertLessEqual(result["p50_ms"], result["p95_ms"])

    def test_drift_outside_limits(self):
        result = {}
        measure(self.compile(graph(2, drifted)), self.cases(), result)
        self.assertFalse(result["within_cpu_limits"])
        for row in result["cases"]:
            self.assertEqual(row["failed_limits"], ["max_abs"])
            self.assertEqual(row["min_cosine"], 1.0)
            self.assertGreater(row["max_abs"], 0.025)
            self.assertLess(row["max_abs"], 0.04)
        self.assertEqual(result["runs"], 50)
        host = {}
        measure(self.compile(graph(2, rows)), self.cases(), host)
        with self.assertRaisesRegex(ValueError, "outside CPU limits"):
            require_within_limits(host, result)

    def test_zero_row_keeps_case(self):
        result = {}
        with self.assertRaisesRegex(ValueError, "zero hidden state"):
            measure(self.compile(graph(2, zero_from_two)), self.cases(), result)
        good, bad = result["cases"]
        self.assertEqual(good["failed_limits"], [])
        self.assertEqual((bad["case"], bad["length"]), (2, 2))
        self.assertGreaterEqual(bad["inference_ms"], 0)
        self.assertNotIn("failed_limits", bad)
        self.assertNotIn("within_cpu_limits", result)

    def test_runtime_error_keeps_case(self):
        # A model for [1, 3] frames: the plugin refuses the first [1, 2]
        # frame, as a driver error stops a case on the NPU.
        result = {}
        with self.assertRaises(RuntimeError):
            measure(self.compile(graph(3, rows)), self.cases(), result)
        case, = result["cases"]
        self.assertEqual((case["case"], case["length"]), (1, 1))
        self.assertGreaterEqual(case["inference_ms"], 0)
        self.assertNotIn("max_abs", case)
        self.assertNotIn("within_cpu_limits", result)

    def test_wrong_output_keeps_case(self):
        result = {}
        with self.assertRaisesRegex(ValueError, "unexpected hidden-state output"):
            measure(self.compile(graph(2, rows, ov.Type.f32)), self.cases(), result)
        case, = result["cases"]
        self.assertEqual((case["case"], case["length"]), (1, 1))
        self.assertNotIn("max_abs", case)


class StagedReplayTest(Export):
    """`replay` through stage models the CPU plugin compiled and ran."""

    def test_replay_each_stage(self):
        stages = [self.compile(first_stage()), self.compile(last_stage())]
        result = {"stages": [{"stage": 1}, {"stage": 2}]}
        replay(stages, self.cases(), result)
        self.assertTrue(result["within_cpu_limits"])
        self.assertEqual([row["failed_limits"] for row in result["cases"]], [[], []])
        self.assertEqual(result["runs"], 50)
        for index, record in enumerate(result["stages"], 1):
            self.assertEqual(record["stage"], index)
            self.assertGreaterEqual(record["max_inference_ms"], 0)

    def test_bad_hidden_state_stops_before_next_stage(self):
        for scale in (0, np.nan, np.inf):
            with self.subTest(scale=scale):
                records = [{}, {}]
                encoder = StagedEncoder([self.compile(first_stage(scale)), self.compile(last_stage())], records)
                with self.assertRaisesRegex(ValueError, "stage 1: nonfinite or zero live row"):
                    encoder(self.cases()[0][0])
                self.assertGreaterEqual(records[0]["max_inference_ms"], 0)
                # The second model never ran.
                self.assertEqual(records[1], {})

    def test_runtime_error_names_its_stage(self):
        # The second model takes [1, 3, 1]: the plugin refuses the [1, 2, 1]
        # hidden state, as a driver error stops a submission on the NPU.
        records = [{}, {}]
        encoder = StagedEncoder([self.compile(first_stage()), self.compile(last_stage(3))], records)
        with self.assertRaisesRegex(RuntimeError, "^stage 2: "):
            encoder(self.cases()[0][0])
        for record in records:
            self.assertGreaterEqual(record["max_inference_ms"], 0)


class RunTest(Export):
    """`run` from the export to the verdict, on a recorded NPU host whose frames the CPU plugin runs."""

    def run_probe(self, host, layers_per_stage=None):
        report = {"cpu_sha256": self.sha}
        try:
            run(host, self.root, report, layers_per_stage)
        finally:
            self.report = report
        return report

    def test_measured_on_the_driver_and_its_blob(self):
        host = RecordedHost()
        report = self.run_probe(host)
        self.assertEqual((report["stage"], report["status"]), ("complete", "measured"))
        self.assertEqual((report["device"], report["driver_version"], report["compiler_version"]),
                         (DEVICE, DRIVER_VERSION, COMPILER_VERSION))
        self.assertEqual(host.settings, [("NPU", DRIVER)])
        self.assertEqual(host.loads, [("compile", "NPU", FRESH), ("import", "NPU", DRIVER),
                                      ("compile", "CPU", HOST_CPU)])
        for key in ("cpu", "fresh", "cached"):
            self.assertTrue(report[key]["within_cpu_limits"])
            self.assertEqual(report[key]["runs"], 50)
        self.assertEqual(report["fresh"]["compiler"], str(npu.CompilerType.DRIVER))
        self.assertGreaterEqual(report["fresh"]["compile_ms"], 0)
        self.assertGreaterEqual(report["cached"]["import_ms"], 0)
        self.assertNotIn("compiler", report["cached"])
        # Two cases, five warm-up frames and fifty timed ones, on the fresh model and on its blob.
        self.assertEqual([model.frames for model in host.models], [57, 57])
        # Without marks the compile asks for no execution mode and nothing is compared.
        for key in ("execution_mode", "precise_layers", "default_mode"):
            self.assertNotIn(key, report)

    def mark(self):
        """Mark the export's one computing layer, as deberta_stream marks a layer to stay in F32."""
        model = graph(2, rows)
        name = next(node.friendly_name for node in model.get_ordered_ops() if node.get_type_name() == "Add")
        save_marked(ov.Core(), model, [name], self.root / "model.xml")
        self.cpu.update(xml_sha256=digest(self.root / "model.xml"), bin_sha256=digest(self.root / "model.bin"))
        self.write_receipt()
        return name

    def test_marked_layers_compile_in_accuracy_mode(self):
        name = self.mark()
        host = MarkReadingHost(default_graph=graph(2, drifted))
        report = self.run_probe(host)
        accurate = {**FRESH, "EXECUTION_MODE_HINT": hint.ExecutionMode.ACCURACY}
        # The default mode first, for its blob alone, then the measured compile. A blob keeps its mode.
        self.assertEqual(host.loads, [("compile", "NPU", FRESH), ("compile", "NPU", accurate),
                                      ("import", "NPU", DRIVER), ("compile", "CPU", HOST_CPU)])
        self.assertEqual(host.marks, [[name], [name]])
        self.assertEqual((report["status"], report["precise_layers"], report["execution_mode"]),
                         ("measured", 1, "ACCURACY"))
        self.assertEqual(report["default_mode"]["marked_stages"], [True])
        self.assertEqual(report["default_mode"]["compiler"], str(npu.CompilerType.DRIVER))
        self.assertNotEqual(report["default_mode"]["blob_sha256"], report["fresh"]["blob_sha256"])
        # The default-mode model ran no frame.
        self.assertEqual([model.frames for model in host.models], [0, 57, 57])

    def test_a_compiler_that_ignores_the_marks_is_refused(self):
        # The same blob in both modes: the marks changed nothing.
        self.mark()
        host = MarkBlindHost()
        with self.assertRaisesRegex(ValueError, "ignored the precision marks"):
            self.run_probe(host)
        self.assertEqual(self.report["stage"], "export")
        self.assertNotIn("status", self.report)
        self.assertEqual(self.report["default_mode"]["blob_sha256"], self.report["fresh"]["blob_sha256"])
        self.assertIn("within_cpu_limits", self.report["fresh"])
        self.assertNotIn("cached", self.report)
        accurate = {**FRESH, "EXECUTION_MODE_HINT": hint.ExecutionMode.ACCURACY}
        self.assertEqual(host.loads, [("compile", "NPU", FRESH), ("compile", "NPU", accurate)])

    def split(self, name):
        """The export in two stages, its marked layer `name` in the first, marked there if `name` is given."""
        first = first_stage()
        if name is not None:
            node = next(node for node in first.get_ordered_ops() if node.get_type_name() == "Add")
            node.set_friendly_name(name)
            first = save_marked(ov.Core(), first, [name], self.root / "stage.xml")
        return patch("bundle.reference.deberta_probe.split_encoder", return_value=[first, last_stage()])

    def test_marked_stages_compile_in_accuracy_mode(self):
        name = self.mark()
        host = MarkReadingHost(default_graph=graph(2, drifted))
        with self.split(name) as split:
            report = self.run_probe(host, layers_per_stage=1)
        self.assertEqual(split.call_args.args[1], 1)
        accurate = {**FRESH, "EXECUTION_MODE_HINT": hint.ExecutionMode.ACCURACY}
        self.assertEqual(host.loads, [("compile", "NPU", FRESH)] * 2 + [("compile", "NPU", accurate)] * 2
                         + [("import", "NPU", DRIVER)] * 2 + [("compile", "CPU", HOST_CPU)])
        self.assertEqual(host.marks, [[name], []] * 2)
        self.assertEqual((report["status"], report["default_mode"]["marked_stages"]), ("measured", [True, False]))

    def test_a_split_that_loses_the_marks_is_refused(self):
        # Its stages would run in F16 with nothing left to compare.
        self.mark()
        host = MarkReadingHost(default_graph=graph(2, drifted))
        with self.split(None), self.assertRaisesRegex(ValueError, "the split stages lost precision marks"):
            self.run_probe(host, layers_per_stage=1)
        self.assertEqual(self.report["stage"], "split")
        self.assertEqual(host.loads, [])

    def test_blob_on_another_device_than_the_fresh_compile(self):
        host = RecordedHost(imported={**IMPORTED_MODEL, "EXECUTION_DEVICES": "NPU.1"})
        with self.assertRaisesRegex(ValueError, "cached model changed execution device"):
            self.run_probe(host)
        self.assertEqual(self.report["stage"], "import")
        self.assertEqual(self.report["cached"], {"devices": ["NPU.1"], "compiler_version": COMPILER_VERSION})
        self.assertNotIn("status", self.report)
        # The refused blob never ran a frame.
        self.assertEqual([model.frames for model in host.models], [57, 0])

    def test_rows_outside_the_limits_are_not_measured(self):
        host = RecordedHost(npu_graph=graph(2, drifted))
        with self.assertRaisesRegex(ValueError, "outside CPU limits"):
            self.run_probe(host)
        self.assertEqual(self.report["stage"], "compare")
        self.assertNotIn("status", self.report)
        self.assertTrue(self.report["cpu"]["within_cpu_limits"])
        for key in ("fresh", "cached"):
            self.assertFalse(self.report[key]["within_cpu_limits"])
            self.assertEqual([row["failed_limits"] for row in self.report[key]["cases"]], [["max_abs"], ["max_abs"]])

    def test_blob_rows_outside_the_limits_are_not_measured(self):
        host = RecordedHost(blob_graph=graph(2, drifted))
        with self.assertRaisesRegex(ValueError, "outside CPU limits"):
            self.run_probe(host)
        self.assertEqual(self.report["stage"], "compare")
        self.assertNotIn("status", self.report)
        self.assertTrue(self.report["cpu"]["within_cpu_limits"])
        self.assertTrue(self.report["fresh"]["within_cpu_limits"])
        self.assertFalse(self.report["cached"]["within_cpu_limits"])

    def test_fresh_rows_outside_the_limits_are_not_measured(self):
        host = RecordedHost(npu_graph=graph(2, drifted), blob_graph=graph(2, rows))
        with self.assertRaisesRegex(ValueError, "outside CPU limits"):
            self.run_probe(host)
        self.assertEqual(self.report["stage"], "compare")
        self.assertNotIn("status", self.report)
        self.assertTrue(self.report["cpu"]["within_cpu_limits"])
        self.assertFalse(self.report["fresh"]["within_cpu_limits"])
        self.assertTrue(self.report["cached"]["within_cpu_limits"])

    def test_missing_identity_stops_before_the_compile(self):
        host = RecordedHost(driver_version=0)
        with self.assertRaisesRegex(ValueError, "missing driver or compiler identity"):
            self.run_probe(host)
        self.assertEqual(self.report["stage"], "device")
        self.assertEqual(host.loads, [])


class ReportTest(Export):
    """The measurement file `probe` writes, on this host's real OpenVINO."""

    def test_refused_receipt(self):
        with self.assertRaisesRegex(ValueError, "receipt digest"):
            probe(self.root, "0" * 64, self.output)
        report = self.read()
        self.assertEqual(report, {"stage": "verify", "cpu_sha256": "0" * 64, "os": platform.system(),
                                  "openvino": ov.get_version(), "status": "failed",
                                  "error": "CPU receipt digest mismatch"})
        with self.assertRaises(FileExistsError):
            probe(self.root, self.sha, self.output)
        self.assertEqual(self.read(), report)

    def test_host_without_npu(self):
        available = ov.Core().available_devices
        if any(is_npu(name) for name in available):
            self.skipTest(f"this host lists {available}: the hardware run in docs/npu.md covers the NPU")
        with self.assertRaisesRegex(RuntimeError, "NPU unavailable"):
            probe(self.root, self.sha, self.output)
        report = self.read()
        self.assertEqual((report["status"], report["stage"]), ("failed", "device"))
        self.assertEqual(report["error"], f"NPU unavailable, detected {available}")
        self.assertEqual((report["model"], report["fixed_seq"]), ("test", 2))
        self.assertEqual(report["xml_sha256"], self.cpu["xml_sha256"])
        self.assertNotIn("device", report)


if __name__ == "__main__":
    unittest.main()
