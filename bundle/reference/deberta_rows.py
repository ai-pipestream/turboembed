"""Checks shared by the offline exporter and Windows driver probe."""
import hashlib

import numpy as np
import openvino as ov


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_ports(graph, hidden_size, seq):
    if graph.is_dynamic() or len(graph.inputs) != 2 or len(graph.outputs) != 1:
        raise ValueError("expected two fixed inputs and one fixed output")
    if {port.any_name for port in graph.inputs} != {"input_ids", "attention_mask"}:
        raise ValueError("expected token ids and attention mask")
    for port in graph.inputs:
        if list(port.shape) != [1, seq] or port.element_type != ov.Type.i32:
            raise ValueError("expected fixed I32 [1, seq] inputs")
    port = graph.output()
    if list(port.shape) != [1, seq, hidden_size] or port.element_type != ov.Type.f16:
        raise ValueError("expected fixed F16 [1, seq, hidden] output")


def precise_layers(graph):
    """Names of the layers the IR marks to stay out of F16 (see deberta_stream)."""
    return [node.friendly_name for node in graph.get_ordered_ops()
            if any(key.startswith("DisablePrecisionConversion") for key in node.get_rt_info().keys())]


def frame(ids, seq):
    n = len(ids)
    return {"input_ids": np.pad(ids[None, :], ((0, 0), (0, seq - n))),
            "attention_mask": (np.arange(seq)[None, :] < n).astype(np.int32)}


def differences(expected, actual):
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("hidden states differ in shape or contain nonfinite values")
    a, b = expected.astype(np.float64), actual.astype(np.float64)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(norms == 0):
        raise ValueError("zero hidden state on a live row")
    worst = float(np.abs(a - b).max())
    lowest = float(((a * b).sum(axis=-1) / norms).min())
    return {"max_abs": worst, "min_cosine": lowest}


def failed_cpu_limits(row):
    # GLiNER live-row limits in analysis/gliner/tests/real_device.rs.
    failed = []
    if not row["max_abs"] < 0.025:
        failed.append("max_abs")
    if not row["min_cosine"] >= 0.99999:
        failed.append("min_cosine")
    return failed


def within_cpu_limits(row):
    return not failed_cpu_limits(row)
