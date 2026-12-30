"""Replay a verified static DeBERTa export with the Intel NPU driver compiler."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import time

import numpy as np
import openvino as ov
from openvino.properties import hint
from openvino.properties import intel_npu as npu

from .deberta_rows import (differences, digest, failed_cpu_limits, frame, precise_layers, validate_ports,
                           within_cpu_limits)
from .deberta_stages import StagedEncoder, finite_mask, split_encoder


def read_export(core, root, cpu_sha256, report):
    receipt = root / "cpu.json"
    if digest(receipt) != cpu_sha256.lower():
        raise ValueError("CPU receipt digest mismatch")
    cpu = json.loads(receipt.read_bytes())
    seq = cpu["fixed_seq"]
    if cpu["device"] != "CPU" or cpu["fixed_batch"] != 1 or type(seq) is not int or seq < 2:
        raise ValueError("expected a fixed, single-batch CPU export")
    lengths = [case["length"] for case in cpu["cases"]]
    if (any(type(n) is not int or not 1 <= n <= seq for n in lengths)
            or seq not in lengths or len(set(lengths)) < 2):
        raise ValueError("invalid padded or full case lengths")
    if not all(within_cpu_limits(case) for case in cpu["cases"]):
        raise ValueError("failed CPU preflight")
    for key, name in (("xml", "model.xml"), ("bin", "model.bin"), ("cases", "cases.npz")):
        if digest(root / name) != cpu[key + "_sha256"]:
            raise ValueError(f"{name} digest mismatch")
    report.update({key: cpu[key] for key in ("model", "manifest_sha256", "fixed_seq", "fixed_batch",
                                             "xml_sha256", "bin_sha256", "cases_sha256")})
    with np.load(root / "cases.npz", allow_pickle=False) as archive:
        ids, expected = archive["ids"], archive["expected"]
    if (ids.dtype != np.int32 or ids.shape != (sum(lengths),) or np.any(ids < 0)
            or expected.dtype != np.float32 or expected.ndim != 2 or expected.shape[0] != len(ids)):
        raise ValueError("invalid packed IDs or reference rows")
    graph = core.read_model(str(root / "model.xml"), str(root / "model.bin"))
    validate_ports(graph, expected.shape[1], seq)
    cases = []
    start = 0
    for n in lengths:
        end = start + n
        cases.append((frame(ids[start:end], seq), expected[start:end]))
        start = end
    return graph, cases


# The driver's own compiler, with the driver's cache bypassed for the fresh
# compile so it compiles the model rather than replaying an earlier blob, and
# the CPU plugin at F32 for the host comparison.
DRIVER = {npu.compiler_type: npu.CompilerType.DRIVER}
FRESH = {**DRIVER, npu.bypass_umd_caching: True}
HOST_CPU = {"INFERENCE_PRECISION_HINT": "f32"}


def is_npu(name):
    return re.fullmatch(r"NPU(?:\.[0-9]+)?", name) is not None


def require_npu(available):
    if not any(is_npu(name) for name in available):
        raise RuntimeError(f"NPU unavailable, detected {available}")


def require_identity(device, driver_version, compiler_version):
    if not device or not driver_version or not compiler_version:
        raise ValueError("missing driver or compiler identity")


def device_list(devices):
    # The Intel plugin can return a single string for EXECUTION_DEVICES.
    return [devices] if isinstance(devices, str) else list(devices)


def require_one_npu(devices):
    if len(devices) != 1 or not is_npu(devices[0]):
        raise ValueError(f"unexpected execution devices {devices}")


def require_compiler_version(reported, version):
    if reported != version:
        raise ValueError("compiler version mismatch")


def require_driver_compiler(compiler):
    if compiler != npu.CompilerType.DRIVER:
        raise ValueError(f"compiled by {compiler}, not the driver compiler")


def require_same_devices(expected, devices, change):
    """Every stage runs where the first compile did."""
    if devices != expected:
        raise ValueError(f"{change} changed execution device")


def require_within_limits(*results):
    if not all(result["within_cpu_limits"] for result in results):
        raise ValueError("live rows outside CPU limits, see per-case measurements")


def full_frame(cases):
    """The first case whose live rows fill the fixed sequence."""
    return next(inputs for inputs, expected in cases if inputs["input_ids"].size == len(expected))


def timed(operation):
    start = time.perf_counter_ns()
    result = operation()
    return result, (time.perf_counter_ns() - start) / 1e6


def measure(compiled, cases, result):
    rows = result["cases"] = []
    for index, (inputs, expected) in enumerate(cases, 1):
        n = len(expected)
        row = {"case": index, "length": n}
        rows.append(row)
        start = time.perf_counter_ns()
        try:
            actual = compiled(inputs)[0]
        finally:
            row["inference_ms"] = (time.perf_counter_ns() - start) / 1e6
        if actual.shape != (1, inputs["input_ids"].size, expected.shape[1]) or actual.dtype != np.float16:
            raise ValueError("unexpected hidden-state output")
        row.update(differences(expected, actual[0, :n]))
        row["failed_limits"] = failed_cpu_limits(row)
    result["within_cpu_limits"] = not any(row["failed_limits"] for row in rows)
    full = full_frame(cases)
    for _ in range(5):
        compiled(full)
    times = [timed(lambda: compiled(full))[1] for _ in range(50)]
    result.update(warmup=5, runs=len(times), p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))


def check_device(read, result, version):
    """One NPU runs the model, built by the driver compiler of `version`.

    `read` answers the compiled model's properties (its `get_property`).

    A reimported blob answers only this: it reports its compiler version but
    no compiler type (OpenVINO 2026.5 refuses that key on it), since the type
    belongs to the compile that made the blob, checked by `check_driver`.
    The device comes first: a model on any other device has no NPU
    compiler version to report.
    """
    devices = result["devices"] = device_list(read("EXECUTION_DEVICES"))
    require_one_npu(devices)
    result["compiler_version"] = read(npu.compiler_version)
    require_compiler_version(result["compiler_version"], version)


def check_driver(read, result, version):
    """A fresh compile: `check_device`, and the driver compiled it, not the plugin."""
    check_device(read, result, version)
    compiler = read(npu.compiler_type)
    result["compiler"] = str(compiler)
    require_driver_compiler(compiler)


def compile_fresh(core, graph, mode=None):
    """A fresh driver compile, in execution mode `mode` when one is given.

    The compiler keeps a marked layer in F32 only in accuracy mode
    (deberta_stream). Without a mode the compile is what it always was.
    """
    return core.compile_model(graph, "NPU", FRESH if mode is None else {**FRESH, hint.execution_mode: mode})


def import_blob(core, blob, _mode=None):
    """A reimported blob. It keeps the mode it was compiled with, so `_mode` is not passed on."""
    return core.import_model(blob, "NPU", DRIVER)


# How `build` loads and checks a submission. A reimported blob reports no
# compiler type, so `check_device` holds it to the device and version only.
LOADS = {False: (compile_fresh, check_driver, "compile_ms"), True: (import_blob, check_device, "import_ms")}


def build(core, sources, version, result, *, cached=False, mode=None, devices=None):
    """Verify each driver submission before running the first frame.

    `mode` is the execution mode of a fresh compile. A blob keeps the one
    it was compiled with. A reimported build passes `devices`, what the
    fresh build ran on.
    A multi-stage record is appended to `stages` only after every check
    of its submission passes and its timing is stamped, so a refused
    stage leaves no partial record and no multi-stage total. A rejected
    single-stage build keeps its device and compiler metadata on the
    report but no timing keys.
    """
    load, check, key = LOADS[cached]
    if len(sources) > 1:
        result["stages"] = []
    models = []
    for index, source in enumerate(sources, 1):
        record = result
        if len(sources) > 1:
            record = {"stage": index}
        model, elapsed = timed(lambda: load(core, source, mode))
        check(model.get_property, record, version)
        require_same_devices(result.setdefault("devices", record["devices"]), record["devices"], "stages")
        if devices is not None and record["devices"] != devices:
            raise ValueError("cached model changed execution device")
        record[key] = elapsed
        if len(sources) > 1:
            result["stages"].append(record)
        models.append(model)
    if len(models) > 1:
        result[key] = sum(record[key] for record in result["stages"])
    return models


def blob_digests(blobs):
    return [hashlib.sha256(blob).hexdigest() for blob in blobs]


def replay(models, cases, result):
    encoder = models[0] if len(models) == 1 else StagedEncoder(models, result["stages"])
    measure(encoder, cases, result)


def run(core, root, report, layers_per_stage=None, use_finite_mask=False):
    graph, cases = read_export(core, root, report["cpu_sha256"], report)
    report["stage"] = "device"
    require_npu(core.available_devices)
    core.set_property("NPU", DRIVER)
    report["device"] = core.get_property("NPU", "FULL_DEVICE_NAME")
    report["driver_version"] = core.get_property("NPU", npu.driver_version)
    version = report["compiler_version"] = core.get_property("NPU", npu.compiler_version)
    require_identity(report["device"], report["driver_version"], version)

    # The compiler keeps a marked layer in F32 only in accuracy mode
    # (deberta_stream). Without marks the compile is what it always was.
    mode = None
    marked = len(precise_layers(graph))
    if marked:
        mode = hint.ExecutionMode.ACCURACY
        report.update(precise_layers=marked, execution_mode="ACCURACY")
    candidate = graph
    if use_finite_mask:
        report.update(stage="mask", finite_mask=True)
        candidate = finite_mask(graph)
        if len(precise_layers(candidate)) != marked:
            raise ValueError("the masked copy lost its precision marks")
    stages = [candidate]
    if layers_per_stage is not None:
        report.update(stage="split", layers_per_stage=layers_per_stage)
        stages = split_encoder(candidate, layers_per_stage)
        if {name for stage in stages for name in precise_layers(stage)} != set(precise_layers(candidate)):
            raise ValueError("the split stages lost precision marks")
    del candidate
    default = None
    if marked:
        # A compiler that cannot read the marks builds the same blob in
        # either mode. Take the default mode's blob first, to compare.
        report["stage"] = "default-mode compile"
        default = report["default_mode"] = {"marked_stages": [bool(precise_layers(stage)) for stage in stages]}
        default["blob_sha256"] = blob_digests(
            model.export_model().getvalue() for model in build(core, stages, version, default))
    report["stage"] = "compile"
    fresh = report["fresh"] = {}
    models = build(core, stages, version, fresh, mode=mode)
    del stages
    report["stage"] = "fresh inference"
    replay(models, cases, fresh)
    report["stage"] = "export"
    blobs = [model.export_model().getvalue() for model in models]
    del models
    if default is not None:
        fresh["blob_sha256"] = blob_digests(blobs)
        if any(has_marks and plain == kept for has_marks, plain, kept in
               zip(default["marked_stages"], default["blob_sha256"], fresh["blob_sha256"], strict=True)):
            raise ValueError("the compiler ignored the precision marks: accuracy mode built the default-mode blob")

    report["stage"] = "import"
    cached = report["cached"] = {}
    models = build(core, blobs, version, cached, cached=True, devices=fresh["devices"])
    del blobs
    report["stage"] = "cached inference"
    replay(models, cases, cached)
    del models

    report["stage"] = "host CPU"
    cpu = report["cpu"] = {}
    model, cpu["compile_ms"] = timed(lambda: core.compile_model(graph, "CPU", HOST_CPU))
    measure(model, cases, cpu)
    report["stage"] = "compare"
    require_within_limits(cpu, fresh, cached)
    report.update(stage="complete", status="measured")


def probe(root, cpu_sha256, output, layers_per_stage=None, use_finite_mask=False):
    report = {"stage": "verify", "cpu_sha256": cpu_sha256, "os": platform.system(), "openvino": ov.get_version()}
    with output.open("x", encoding="utf-8") as stream:
        try:
            run(ov.Core(), root, report, layers_per_stage, use_finite_mask)
        except Exception as error:
            report.update(status="failed", error=str(error))
            raise
        finally:
            json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-sha256", required=True)
    parser.add_argument("--layers-per-stage", type=int,
                        help="split the NPU graph after this many encoder layers per submission")
    parser.add_argument("--finite-mask", action="store_true",
                        help="use the finite F16 minimum for masked attention logits on the NPU")
    args = parser.parse_args()
    probe(args.root, args.cpu_sha256, args.output, args.layers_per_stage, args.finite_mask)
