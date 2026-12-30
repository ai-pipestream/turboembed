"""Export a static DeBERTa IR whose residual stream the Intel NPU keeps in F32.

python -m bundle.reference.deberta_stream SOURCE OUT --cpu-sha256 SHA256

The NPU compiler lowers every F32 layer to F16. The residual stream of
GLiNER small v2.1 does not survive that: `deberta_f16` shows the sealed
export outside the row limits with ideal F16 rounding, before any device
is involved. The compiler keeps a layer in F32 when the IR marks it and the
compile runs in accuracy mode, as long as the layer still has the type it
was imported with when the compiler lowers precision. This export gives
it that:

* the layer norms, their gain and bias, the residual adds with the bias
  of the branch they close, and the embedding mask move to rank 4,
  [1, seq, hidden / 256, 256], so the opset2 MVN the compiler imports
  directly can normalise the hidden units, and no reshape sits between
  two stream layers (an unmarked reshape is F16). The compiler in the
  Windows driver adds F32 values fast only along the last axis, so a
  last axis of 1 costs more than the rest of the encoder (docs/npu.md),
* each of those layers carries the mark that keeps it out of F16, in
  both spellings OpenVINO has had for it. A compiler before 8.3 looks
  only for the older one, `precise`, and OpenVINO from 2026.3 writes
  only the newer one, DisablePrecisionConversion, so this export writes
  the file itself.

The branches (attention and feed-forward) stay in F16 on the accelerator.
The new CPU receipt identifies the parent export and records the emulated
F16 rows of both. NPU serving requires separate qualification.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import openvino as ov
from openvino import opset2, opset8 as ops

from . import onnx_to_openvino_ir as ir
from .deberta_f16 import half_precision
from .deberta_probe import read_export
from .deberta_rows import (differences, digest, failed_cpu_limits, precise_layers, validate_ports,
                           within_cpu_limits)
from .deberta_stages import finite_mask

# OpenVINO's own attribute: do not convert this layer to F16 from any type.
MARK = {"name": "DisablePrecisionConversion", "version": "0", "value": "dynamic:f16"}
# The same mark as OpenVINO wrote it before 2026.3. Later versions read it
# and never write it.
LEGACY = {"name": "precise", "version": "0"}
# The longest last axis of the stream. Of the layouts of 768 units that were
# timed on the NPU, three rows of 256 took the least for an F32 addition.
WIDTH = 256


def _is_constant(value):
    return value.get_node().get_type_name() == "Constant"


def _only_consumer(node, kind):
    ports = list(node.output(0).get_target_inputs())
    if len(ports) != 1 or ports[0].get_node().get_type_name() != kind:
        raise ValueError(f"expected one {kind} after {node.friendly_name}")
    return ports[0].get_node()


def _scaled(node, kind):
    """The `kind` that follows `node` and combines it with a constant."""
    follower = _only_consumer(node, kind)
    if sum(_is_constant(value) for value in follower.input_values()) != 1:
        raise ValueError(f"expected a constant operand at {follower.friendly_name}")
    return follower


def find_stream(graph, layers):
    """The layers that carry the residual stream, in the order they run.

    Each of the 2 * layers + 1 layer norms is an MVN over the hidden axis,
    a constant gain and a constant bias. The first is followed by the
    embedding mask. Each later one reads a residual add of two computed
    values: the stream, and a branch whose closing bias add joins the stream.
    """
    norms = [node for node in graph.get_ordered_ops() if node.get_type_name() == "MVN"]
    if layers < 1 or len(norms) != 2 * layers + 1:
        raise ValueError(f"expected {2 * layers + 1} layer norms, found {len(norms)}")
    stream, names = [], set()

    def take(node):
        if node.friendly_name in names:
            raise ValueError(f"layer {node.friendly_name} is on the stream twice")
        names.add(node.friendly_name)
        stream.append(node)

    for index, norm in enumerate(norms):
        data = norm.input_value(0)
        attributes = norm.get_attributes()
        axes = norm.input_value(1).get_node() if norm.get_input_size() == 2 else None
        if (data.element_type != ov.Type.f32 or data.partial_shape.is_dynamic or len(data.shape) != 3
                or axes is None or axes.get_type_name() != "Constant"
                or [axis % 3 for axis in axes.data.reshape(-1).tolist()] != [2]
                or not attributes["normalize_variance"] or attributes["eps_mode"].lower() != "inside_sqrt"):
            raise ValueError(f"{norm.friendly_name} is not a layer norm over the hidden axis")
        if index:
            residual = data.get_node()
            sources = [value.get_node() for value in residual.input_values()]
            if (residual.get_type_name() != "Add" or any(_is_constant(value) for value in residual.input_values())
                    or sum(node.friendly_name == stream[-1].friendly_name for node in sources) != 1):
                raise ValueError(f"{norm.friendly_name} does not read a residual add of the stream")
            branch = next(node for node in sources if node.friendly_name != stream[-1].friendly_name)
            if (branch.get_type_name() == "Add" and sum(_is_constant(value) for value in branch.input_values()) == 1
                    and len(branch.output(0).get_target_inputs()) == 1):
                # OpenVINO extends a mark up through elementwise layers, so the
                # compiler computes this bias in F32 either way. On the stream
                # it needs no F16 step before the residual add.
                take(branch)
            take(residual)
        take(norm)
        gain = _scaled(norm, "Multiply")
        take(gain)
        bias = _scaled(gain, "Add")
        take(bias)
        if not index:
            mask = _only_consumer(bias, "Multiply")
            if any(_is_constant(value) for value in mask.input_values()):
                raise ValueError("expected the attention mask after the embedding layer norm")
            take(mask)
    return stream


def unit_rows(hidden):
    """The rows and the width that `hidden` units take on the stream, no row longer than WIDTH."""
    width = next(width for width in range(min(hidden, WIDTH), 0, -1) if hidden % width == 0)
    if width == 1 < hidden:
        raise ValueError(f"{hidden} hidden units split into no rows of up to {WIDTH}")
    return hidden // width, width


def lift_stream(source, layers):
    """A copy of `source` with its residual stream at rank 4, and the stream layers' names."""
    if source.is_dynamic():
        raise ValueError("expected a static encoder")
    graph = source.clone()
    stream = find_stream(graph, layers)
    hidden = stream[0].output(0).shape[2]
    units = {hidden: unit_rows(hidden), 1: (1, 1)}
    names = [node.friendly_name for node in stream]
    inside = set(names)
    taken = {node.friendly_name for node in graph.get_ordered_ops()}
    # Consumers that leave the stream, noted before any edge moves.
    leaving = {node.friendly_name: [port for port in node.output(0).get_target_inputs()
                                    if port.get_node().friendly_name not in inside] for node in stream}
    shapes = {node.friendly_name: list(node.output(0).shape) for node in stream}

    def named(node, name):
        # A mark is matched by layer name, so no new layer may share one.
        if name in taken:
            raise ValueError(f"layer name {name} is taken")
        taken.add(name)
        node.set_friendly_name(name)
        return node

    def rank4(shape, layer):
        if not shape or shape[-1] not in units:
            raise ValueError(f"{layer} takes {list(shape)}, which is not one value per hidden unit or per token")
        return tuple(shape[:-1]) + units[shape[-1]]

    def reshaped(value, shape):
        return ops.reshape(value, ops.constant(np.array(shape, dtype=np.int64)), False)

    lifted = {}
    for node in stream:
        for port in node.inputs():
            value = port.get_source_output()
            producer = value.get_node()
            if producer.friendly_name in inside:
                continue
            if _is_constant(value):
                if value.element_type == ov.Type.f32:
                    name = producer.friendly_name
                    if name not in lifted:
                        constant = ops.constant(producer.data.reshape(rank4(producer.data.shape, node.friendly_name)))
                        lifted[name] = named(constant, name + "/rank4")
                    port.replace_source_output(lifted[name].output(0))
                continue
            entry = named(reshaped(value, rank4(list(value.shape), node.friendly_name)),
                          f"{node.friendly_name}/rank4_{port.get_index()}")
            port.replace_source_output(entry.output(0))
    values = {node.friendly_name: node.output(0) for node in stream}
    for node in stream:
        if node.get_type_name() != "MVN":
            continue
        # Over [1, seq, rows, width] the opset2 MVN normalises each position's
        # hidden units together.
        norm = opset2.mvn(node.input_value(0), across_channels=False, normalize_variance=True,
                          eps=float(node.get_attributes()["eps"]))
        norm.set_friendly_name(node.friendly_name)
        for port in list(node.output(0).get_target_inputs()):
            port.replace_source_output(norm.output(0))
        values[node.friendly_name] = norm.output(0)
    for name, ports in leaving.items():
        if not ports:
            continue
        back = named(reshaped(values[name], shapes[name]), name + "/rank3")
        for port in ports:
            port.replace_source_output(back.output(0))
    graph.validate_nodes_and_infer_types()
    return graph, names


def marked_layers(xml):
    """The layers of a saved IR that carry each spelling of the mark: (newer, older)."""
    spelled = {MARK["name"]: [], LEGACY["name"]: []}
    for layer in ET.parse(xml).getroot().iter("layer"):
        for entry in layer.iterfind("rt_info/attribute"):
            if entry.get("name") in spelled:
                spelled[entry.get("name")].append(layer.get("name"))
    return spelled[MARK["name"]], spelled[LEGACY["name"]]


def mark_layers(xml, names):
    """Mark the named layers of a saved IR, in both spellings, so the NPU compiler keeps them in F32."""
    tree = ET.parse(xml)
    wanted = set(names)
    found = []
    for layer in tree.getroot().iter("layer"):
        if layer.get("name") not in wanted:
            continue
        found.append(layer.get("name"))
        info = layer.find("rt_info")
        if info is None:
            info = ET.SubElement(layer, "rt_info")
        if any(entry.get("name") in (MARK["name"], LEGACY["name"]) for entry in info):
            raise ValueError(f"layer {layer.get('name')} is already marked")
        ET.SubElement(info, "attribute", LEGACY)
        ET.SubElement(info, "attribute", MARK)
    if sorted(found) != sorted(wanted) or len(wanted) != len(names):
        raise ValueError("each marked layer must name exactly one layer of the IR")
    tree.write(xml, encoding="utf-8", xml_declaration=True)


def save_marked(core, graph, names, xml):
    """Write `graph` to `xml` with `names` marked, and return it as OpenVINO reads it back."""
    ov.serialize(graph, str(xml))
    # The last write is this one: OpenVINO would keep only the newer spelling.
    mark_layers(xml, names)
    if any(sorted(found) != sorted(names) for found in marked_layers(xml)):
        raise ValueError("the saved IR does not carry both spellings of every mark")
    loaded = core.read_model(str(xml))
    if sorted(precise_layers(loaded)) != sorted(names):
        raise ValueError("this OpenVINO did not keep the precision marks")
    return loaded


def _rows(model, cases):
    rows = []
    for inputs, expected in cases:
        actual = model(inputs)[0]
        row = differences(expected, actual[0, :len(expected)])
        rows.append({"length": len(expected), **row})
    return rows


def _emulated(core, graph, cases):
    """Rows with every unmarked layer in F16, and the masked scores finite as the probe sends them."""
    rows = _rows(core.compile_model(half_precision(finite_mask(graph)), "CPU", ir.CHECK_COMPILE), cases)
    for row in rows:
        row["failed_limits"] = failed_cpu_limits(row)
    return rows


def export(source, out, cpu_sha256):
    if out.exists():
        raise FileExistsError(out)
    core = ov.Core()
    receipt = {}
    parent, cases = read_export(core, source, cpu_sha256, receipt)
    hidden = parent.output().shape[2]
    seq = receipt["fixed_seq"]
    validate_ports(parent, hidden, seq)
    if precise_layers(parent):
        raise ValueError("the source export already marks layers")
    layers = (sum(node.get_type_name() == "MVN" for node in parent.get_ordered_ops()) - 1) // 2
    graph, names = lift_stream(parent, layers)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        saved = Path(tmp) / "ir"
        saved.mkdir()
        xml = saved / "model.xml"
        loaded = save_marked(core, graph, names, xml)
        highest = ir.refuse_above(xml, ir.DEFAULT_MAX_OPSET)
        ir.refuse_output_precision(xml, ir.OUTPUT_PRECISION)
        validate_ports(loaded, hidden, seq)
        checks = _rows(core.compile_model(loaded, "CPU", ir.CHECK_COMPILE), cases)
        if not all(within_cpu_limits(row) for row in checks):
            raise ValueError(f"rewritten IR failed CPU preflight: {checks}")
        emulated = _emulated(core, loaded, cases)
        if any(row["failed_limits"] for row in emulated):
            raise ValueError(f"marked IR failed the emulated F16 preflight: {emulated}")
        before = _emulated(core, parent, cases)
        del loaded
        shutil.copyfile(source / "cases.npz", saved / "cases.npz")
        if digest(saved / "cases.npz") != receipt["cases_sha256"]:
            raise ValueError("reference cases changed while exporting")
        receipt.update(parent_cpu_sha256=cpu_sha256.lower(), parent_xml_sha256=receipt["xml_sha256"],
                       parent_bin_sha256=receipt["bin_sha256"], device="CPU", openvino=ov.get_version(),
                       highest_opset=highest, xml_sha256=digest(xml), bin_sha256=digest(xml.with_suffix(".bin")),
                       cases=checks, precise_layers=len(names), mark_spellings=[MARK["name"], LEGACY["name"]],
                       f16_cases=emulated, parent_f16_cases=before)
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
