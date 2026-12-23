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
    full = next(inputs for inputs, expected in cases if inputs["input_ids"].size == len(expected))
    for _ in range(5):
        compiled(full)
    times = [timed(lambda: compiled(full))[1] for _ in range(50)]
    result.update(warmup=5, runs=len(times), p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))


def check_device(compiled, result, version):
    """One NPU runs the model, built by the driver compiler of `version`.

    A reimported blob answers only this: it reports its compiler version but
    no compiler type (OpenVINO 2026.5 refuses that key on it), since the type
    belongs to the compile that made the blob, checked by `check_driver`.
    """
    devices = compiled.get_property("EXECUTION_DEVICES")
    # The Intel plugin can return a single string for this property.
    if isinstance(devices, str):
        devices = [devices]
    result["devices"] = devices
    result["compiler_version"] = compiled.get_property(npu.compiler_version)
    if len(devices) != 1 or not re.fullmatch(r"NPU(?:\.[0-9]+)?", devices[0]):
        raise ValueError(f"unexpected execution devices {devices}")
    if result["compiler_version"] != version:
        raise ValueError("compiler version mismatch")


def check_driver(compiled, result, version):
    """A fresh compile: `check_device`, and the driver compiled it, not the plugin."""
    check_device(compiled, result, version)
    compiler = compiled.get_property(npu.compiler_type)
    result["compiler"] = str(compiler)
    if compiler != npu.CompilerType.DRIVER:
        raise ValueError(f"compiled by {compiler}, not the driver compiler")


def build(core, sources, config, version, result, *, cached=False, mode=None, devices=None):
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
    key = "import_ms" if cached else "compile_ms"
    if len(sources) > 1:
        result["stages"] = []
    models = []
    for index, source in enumerate(sources, 1):
        record = result
        if len(sources) > 1:
            record = {"stage": index}
        if cached:
            model, elapsed = timed(lambda: core.import_model(source, "NPU", config))
            check_device(model, record, version)
        else:
            options = {**config, npu.bypass_umd_caching: True}
            if mode is not None:
                options[hint.execution_mode] = mode
            model, elapsed = timed(lambda: core.compile_model(source, "NPU", options))
            check_driver(model, record, version)
        if result.setdefault("devices", record["devices"]) != record["devices"]:
            raise ValueError("stages changed execution device")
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
    if not any(re.fullmatch(r"NPU(?:\.[0-9]+)?", name) for name in core.available_devices):
        raise RuntimeError(f"NPU unavailable, detected {core.available_devices}")
    config = {npu.compiler_type: npu.CompilerType.DRIVER}
    core.set_property("NPU", config)
    report["device"] = core.get_property("NPU", "FULL_DEVICE_NAME")
    report["driver_version"] = core.get_property("NPU", npu.driver_version)
    version = report["compiler_version"] = core.get_property("NPU", npu.compiler_version)

    if not report["device"] or not report["driver_version"] or not version:
        raise ValueError("missing driver or compiler identity")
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
    del candidate
    default = None
    if marked:
        # A compiler that cannot read the marks builds the same blob in
        # either mode. Take the default mode's blob first, to compare.
        report["stage"] = "default-mode compile"
        default = report["default_mode"] = {"marked_stages": [bool(precise_layers(stage)) for stage in stages]}
        default["blob_sha256"] = blob_digests(
            model.export_model().getvalue() for model in build(core, stages, config, version, default))
    report["stage"] = "compile"
    fresh = report["fresh"] = {}
    models = build(core, stages, config, version, fresh, mode=mode)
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
    models = build(core, blobs, config, version, cached, cached=True, devices=fresh["devices"])
    del blobs
    report["stage"] = "cached inference"
    replay(models, cases, cached)
    del models

    report["stage"] = "host CPU"
    cpu = report["cpu"] = {}
    model, cpu["compile_ms"] = timed(lambda: core.compile_model(graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32"}))
    measure(model, cases, cpu)
    report["stage"] = "compare"
    if not all(result["within_cpu_limits"] for result in (cpu, fresh, cached)):
        raise ValueError("live rows outside CPU limits, see per-case measurements")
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
