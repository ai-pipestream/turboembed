"""Export a static relative-shift IR from a sealed GLiNER, GLiNER2 or GLiREL encoder export.

python -m bundle.reference.deberta_relative_shift SOURCE OUT --cpu-sha256 SHA256
The new CPU receipt identifies the parent export. NPU serving requires separate qualification.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from . import onnx_to_openvino_ir as ir
from .deberta_probe import read_export
from .deberta_rows import differences, digest, validate_ports, within_cpu_limits

# The sealed encoders (hidden units, heads, layers) and their frame lengths. What each does on the device is in docs/npu.md.
ENCODERS = {
    "urchade/gliner_small-v2.1": (768, 12, 6),
    "fastino/gliner2-base-v1": (768, 12, 12),
    "jackboyla/glirel-large-v0": (1024, 16, 24),
}
LENGTHS = (64, 128, 192, 256, 512)


def encoder(receipt):
    """The frame length, hidden units, heads and layers of the sealed encoder a CPU receipt names."""
    model, seq = receipt["model"], receipt["fixed_seq"]
    if model not in ENCODERS or seq not in LENGTHS:
        raise ValueError(f"expected a sealed encoder of {list(ENCODERS)} at {LENGTHS} tokens, not {model} at {seq}")
    return seq, *ENCODERS[model]


def _shift_projection(gather, projection_name, seq, heads, width):
    projection = gather.input_value(0).get_node()
    indices = gather.input_value(1).get_node()
    if (gather.get_attributes()["axis"] not in (-1, 2) or indices.get_type_name() != "Constant"
            or projection.get_type_name() != "MatMul" or projection.friendly_name != projection_name
            or projection.get_attributes() != {"transpose_a": False, "transpose_b": True}):
        raise ValueError(f"unexpected relative projection at {gather.friendly_name}")
    weights = projection.input_value(1).get_node()
    inputs = projection.input_value(0)
    if (weights.get_type_name() != "Constant" or inputs.element_type != ov.Type.f32
            or list(inputs.shape) != [heads, seq, width] or weights.output(0).element_type != ov.Type.f32):
        raise ValueError("expected a static F32 projection and constant weight table")
    table = weights.data
    ids = indices.data
    if (table.ndim != 3 or table.shape[0] != heads or table.shape[2] != width
            or ids.shape != (heads, seq, seq) or ids.dtype not in (np.int32, np.int64)):
        raise ValueError("unexpected relative weight or index dimensions")

    # Collect the bucket at each distance k-q from the left and top edges.
    # Verify every original selection, including each head and both directions.
    buckets = np.concatenate((ids[0, 1:, 0][::-1], ids[0, 0, :]))
    q, k = np.ogrid[:seq, :seq]
    if (np.any(buckets < 0) or np.any(buckets >= table.shape[1])
            or not np.all(ids == buckets[seq - 1 + k - q])):
        raise ValueError("indices must be in range and depend only on relative distance")

    # The projected bank has 2*S-1 columns. The S visible columns for row q
    # start at q*(2*S-1)+(S-1-q), i.e. S-1+q*(2*S-2) in the flattened bank.
    bank = ops.constant(np.ascontiguousarray(table[:, buckets, :]))
    projected = ops.matmul(inputs, bank, False, True)
    flat = ops.reshape(projected, [heads, -1], False)
    stride = 2 * seq - 2
    shifted = ops.slice(flat, [seq - 1], [seq - 1 + seq * stride], [1], [1])
    rows = ops.reshape(shifted, [heads, seq, stride], False)
    result = ops.slice(rows, [0], [seq], [1], [2])
    result.set_friendly_name(gather.friendly_name + "/relative_shift")
    gather.output(0).replace(result.output(0))


def relative_shift(source, seq, *, heads, width, layers):
    if seq < 2 or layers < 1 or source.is_dynamic():
        raise ValueError("expected a static DeBERTa encoder with at least two positions")
    graph = source.clone()
    expected = {}
    for layer in range(layers):
        prefix = f"/encoder/layer.{layer}/attention/self/"
        expected[prefix + "GatherElements"] = prefix + "MatMul_1"
        expected[prefix + "GatherElements_1"] = prefix + "MatMul_2"
    for gather in graph.get_ordered_ops():
        if gather.get_type_name() == "GatherElements":
            name = expected.pop(gather.friendly_name, None)
            if name is None:
                raise ValueError(f"unexpected gather {gather.friendly_name}")
            _shift_projection(gather, name, seq, heads, width)
    if expected:
        raise ValueError("missing c2p or p2c gather in the static encoder")
    graph.validate_nodes_and_infer_types()
    return graph


def export(source, out, cpu_sha256):
    if out.exists():
        raise FileExistsError(out)
    core = ov.Core()
    receipt = {}
    parent, cases = read_export(core, source, cpu_sha256, receipt)
    seq, hidden, heads, layers = encoder(receipt)
    validate_ports(parent, hidden, seq)
    graph = relative_shift(parent, seq, heads=heads, width=hidden // heads, layers=layers)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        saved = Path(tmp) / "ir"
        saved.mkdir()
        xml = saved / "model.xml"
        ov.serialize(graph, str(xml))
        highest = ir.refuse_above(xml, ir.DEFAULT_MAX_OPSET)
        ir.refuse_output_precision(xml, ir.OUTPUT_PRECISION)
        loaded = core.read_model(str(xml))
        validate_ports(loaded, hidden, seq)
        cpu = core.compile_model(loaded, "CPU", ir.CHECK_COMPILE)
        checks = []
        for inputs, expected in cases:
            actual = cpu(inputs)[0]
            row = differences(expected, actual[0, :len(expected)])
            if not within_cpu_limits(row):
                raise ValueError(f"rewritten IR failed CPU preflight: {row}")
            checks.append({"length": len(expected), **row})
        del cpu, loaded
        shutil.copyfile(source / "cases.npz", saved / "cases.npz")
        if digest(saved / "cases.npz") != receipt["cases_sha256"]:
            raise ValueError("reference cases changed while exporting")
        receipt.update(parent_cpu_sha256=cpu_sha256.lower(), parent_xml_sha256=receipt["xml_sha256"],
                       parent_bin_sha256=receipt["bin_sha256"], device="CPU", openvino=ov.get_version(),
                       highest_opset=highest, xml_sha256=digest(xml), bin_sha256=digest(xml.with_suffix(".bin")),
                       cases=checks)
        (saved / "cpu.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        saved.rename(out)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.out, args.cpu_sha256)))
