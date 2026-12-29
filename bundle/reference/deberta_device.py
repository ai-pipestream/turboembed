"""Hold a static DeBERTa export to the row limits on one device, and time it there.

python -m bundle.reference.deberta_device EXPORT OUTPUT --cpu-sha256 SHA256 --on {f16,cpu,plugin,driver}
    [--frames FRAMES --sealed SEALED --sealed-sha256 SHA256] [--turbo]

EXPORT is an export of the chain in docs/npu.md and OUTPUT the report this
writes. `--on` names where its rows are computed:

* `f16`: on the CPU, every layer the IR does not mark rounded to F16 as the
  NPU rounds it (`deberta_f16`). No device is needed.
* `cpu`: on the CPU in F32.
* `plugin`, `driver`: on the NPU, compiled by the compiler in the OpenVINO
  plugin or by the one in the driver. The report says which one compiled
  it, and a run by one never stands for the other. An IR that marks layers
  is compiled in accuracy mode, and the run is refused when that builds the
  blob the default mode builds, because the marks then changed nothing.
  `--turbo` asks the driver for the NPU's turbo mode, which changes the
  clock it runs at and not the blob, and the report records it.

Without FRAMES the rows are the export's own sealed cases, against the rows
sealed with them. With FRAMES, a file of `deberta_calibration --whole`, they
are those texts, against the SEALED export on the CPU in F32, taken before
its last conversion to F16 so that a difference is not hidden under it. Use
texts that no step of the export was fitted to or compared on.

The report is written whatever the rows are, and the run fails after it when
a text is outside the limits of `deberta_rows`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re

import numpy as np
import openvino as ov
from openvino.properties import hint
from openvino.properties import intel_npu as npu

from .deberta_calibrate import read_frames
from .deberta_f16 import half_precision
from .deberta_probe import read_export, timed
from .deberta_rows import differences, digest, failed_cpu_limits, frame, precise_layers
from .deberta_stages import finite_mask

F32 = {"INFERENCE_PRECISION_HINT": "f32"}
COMPILERS = {"plugin": npu.CompilerType.PLUGIN, "driver": npu.CompilerType.DRIVER}
WARMUP, RUNS = 5, 50


def exact_rows(core, sealed, frames, seq):
    """The live rows of `frames` from the sealed graph on the CPU in F32, before its F16 output."""
    last = sealed.get_results()[0].input_value(0).get_node()
    if last.get_type_name() != "Convert":
        raise ValueError("expected the sealed export to end in its conversion to F16")
    model = core.compile_model(ov.Model([last.input_value(0)], sealed.get_parameters()), "CPU", F32)
    return [np.asarray(model(frame(ids, seq))[0])[0, :len(ids)].astype(np.float32) for ids in frames]


def _blob(model):
    return hashlib.sha256(model.export_model().getvalue()).hexdigest()


def on_npu(core, graph, compiler, report, turbo=False):
    """`graph` compiled for the one NPU by the named compiler, with its marks in effect."""
    if not any(re.fullmatch(r"NPU(?:\.[0-9]+)?", name) for name in core.available_devices):
        raise RuntimeError(f"NPU unavailable, detected {core.available_devices}")
    config = {npu.compiler_type: COMPILERS[compiler], npu.bypass_umd_caching: True}
    core.set_property("NPU", {npu.compiler_type: COMPILERS[compiler]})
    report["device"] = core.get_property("NPU", "FULL_DEVICE_NAME")
    report["driver_version"] = core.get_property("NPU", npu.driver_version)
    candidate = finite_mask(graph)
    marked = len(precise_layers(graph))
    if len(precise_layers(candidate)) != marked:
        raise ValueError("the masked copy lost its precision marks")
    if turbo:
        # Asked of both compiles below, so that the marks are the only difference between their blobs.
        report["turbo"] = config[npu.turbo] = True
    default = None
    if marked:
        report.update(precise_layers=marked, execution_mode="ACCURACY")
        default = report["default_mode_blob_sha256"] = _blob(core.compile_model(candidate, "NPU", config))
        config[hint.execution_mode] = hint.ExecutionMode.ACCURACY
    model, report["compile_ms"] = timed(lambda: core.compile_model(candidate, "NPU", config))
    devices = model.get_property("EXECUTION_DEVICES")
    devices = report["devices"] = [devices] if isinstance(devices, str) else list(devices)
    report["compiler_version"] = model.get_property(npu.compiler_version)
    built = model.get_property(npu.compiler_type)
    report["compiler"] = str(built)
    if len(devices) != 1 or not re.fullmatch(r"NPU(?:\.[0-9]+)?", devices[0]):
        raise ValueError(f"unexpected execution devices {devices}")
    if built != COMPILERS[compiler]:
        raise ValueError(f"compiled by {built}, not the {compiler} compiler")
    if marked:
        report["blob_sha256"] = _blob(model)
        if report["blob_sha256"] == default:
            raise ValueError("the compiler ignored the precision marks: accuracy mode built the default-mode blob")
    return model


def compiled(core, graph, where, report, turbo=False):
    if where in COMPILERS:
        return on_npu(core, graph, where, report, turbo)
    if turbo:
        raise ValueError("turbo is a mode of the NPU")
    source = half_precision(finite_mask(graph)) if where == "f16" else graph
    model, report["compile_ms"] = timed(lambda: core.compile_model(source, "CPU", F32))
    return model


def measure(model, cases, report):
    """Each case's live rows against its reference, then the longest frame timed."""
    rows, errors = report.setdefault("texts", []), []
    for index, (inputs, expected) in enumerate(cases, 1):
        n = len(expected)
        row = {"text": index, "length": n}
        rows.append(row)
        actual = np.asarray(model(inputs)[0])
        if actual.shape != (1, inputs["input_ids"].size, expected.shape[1]):
            raise ValueError("unexpected hidden-state output")
        row.update(differences(expected, actual[0, :n]))
        row["failed_limits"] = failed_cpu_limits(row)
        errors.append((actual[0, :n].astype(np.float64) - expected).ravel())
    errors = np.concatenate(errors)
    outside = [row["text"] for row in rows if row["failed_limits"]]
    report.update(inside=len(rows) - len(outside), outside=outside,
                  max_abs=max(row["max_abs"] for row in rows), min_cosine=min(row["min_cosine"] for row in rows),
                  rms=float(np.sqrt(np.mean(errors ** 2))))
    longest = max(cases, key=lambda case: len(case[1]))[0]
    for _ in range(WARMUP):
        model(longest)
    times = [timed(lambda: model(longest))[1] for _ in range(RUNS)]
    report.update(timed_length=int(max(len(expected) for _, expected in cases)), warmup=WARMUP, runs=RUNS,
                  p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))


def run(core, root, where, report, frames=None, sealed=None, sealed_sha256=None, turbo=False):
    graph, cases = read_export(core, root, report["cpu_sha256"], report)
    seq = report["fixed_seq"]
    if frames is not None:
        if sealed is None or sealed_sha256 is None:
            raise ValueError("frames need the sealed export their reference rows come from")
        source = {}
        reference, _ = read_export(core, sealed, sealed_sha256, source)
        if source["fixed_seq"] != seq:
            raise ValueError("the sealed export has another frame length")
        report.update(frames_sha256=digest(frames), sealed_cpu_sha256=sealed_sha256.lower(),
                      sealed_xml_sha256=source["xml_sha256"], sealed_bin_sha256=source["bin_sha256"])
        ids = read_frames(frames, seq)
        cases = [(frame(one, seq), rows) for one, rows in zip(ids, exact_rows(core, reference, ids, seq), strict=True)]
    report["stage"] = "compile"
    model = compiled(core, graph, where, report, turbo)
    report["stage"] = "rows"
    measure(model, cases, report)
    if report["outside"]:
        raise ValueError(f"{len(report['outside'])} of {len(cases)} texts outside the limits, see the report")
    report.update(stage="complete", status="measured")


def check(root, cpu_sha256, output, where, frames=None, sealed=None, sealed_sha256=None, turbo=False):
    report = {"stage": "verify", "on": where, "cpu_sha256": cpu_sha256.lower(), "os": platform.system(),
              "openvino": ov.get_version()}
    with output.open("x", encoding="utf-8") as stream:
        try:
            run(ov.Core(), root, where, report, frames, sealed, sealed_sha256, turbo)
        except Exception as error:
            report.update(status="failed", error=str(error))
            raise
        finally:
            json.dump(report, stream, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-sha256", required=True)
    parser.add_argument("--on", required=True, choices=["f16", "cpu", *COMPILERS])
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--sealed", type=Path)
    parser.add_argument("--sealed-sha256")
    parser.add_argument("--turbo", action="store_true", help="ask the driver for the NPU's turbo mode")
    args = parser.parse_args()
    try:
        check(args.root, args.cpu_sha256, args.output, args.on, args.frames, args.sealed, args.sealed_sha256,
              args.turbo)
    finally:
        if args.output.exists():
            written = json.loads(args.output.read_bytes())
            print(" ".join("%d:%s%s" % (row["length"], "%.4f" % row["max_abs"] if "max_abs" in row else "?",
                                        "!" if row.get("failed_limits") else "") for row in written.get("texts", [])))
            print(json.dumps({key: value for key, value in written.items() if key != "texts"}, indent=2))
