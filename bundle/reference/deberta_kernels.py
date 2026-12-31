"""Export a static DeBERTa IR whose attention and GELU survive the Intel NPU's F16 kernels.

python -m bundle.reference.deberta_kernels SOURCE OUT --cpu-sha256 SHA256

SOURCE is a relative-shift export and OUT is what `deberta_stream` reads.
With the residual stream in F32, three things the device does to the F16
branches still take GLiNER small v2.1 outside the row limits. Each was
measured on the device with one layer at a time. The rewrites below use
exp, sigmoid and matrix products, which came back within one F16 step
there, and plain arithmetic:

* The device keeps no subnormal F16, so an attention weight below 2^-14
  arrives as zero and a long row loses what it spread thinly. Its Softmax
  kernel also returns rows that sum to 0.996 .. 1.002. Softmax becomes
  exp(x - max + SHIFT) * (SPREAD / sum), and the context is multiplied by
  1 / SPREAD after its product. A weight now stays above zero down to
  about 1e-6 of the largest one. The sum is a product with a column of
  ones, and SHIFT and SPREAD are exact in F16.
* The Gelu kernel is the tanh approximation whatever the layer asks for,
  and a biased one. Gelu becomes x * sigmoid(a x + b x^3 + c x^5), which
  follows the exact function within 3e-5. `a` moves into the dense layer
  before it and 1 / a into the dense layer after it.
* A scalar constant is rounded to F16 like any other, and the score scale
  1 / sqrt(3 * head width) is not an F16 value, so every score is off by
  the same relative amount. The key projection takes the scale down to a
  power of two, which the layer that scaled the keys still applies, and
  the two relative-position tables take the rest. The two layers that
  scaled the position scores go away.

The mask reads the kept positions directly instead of their negation, and
fills with the F16 minimum, so the file needs no finite mask at compile
time. The new CPU receipt identifies the parent export. NPU serving
requires separate qualification.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from . import onnx_to_openvino_ir as ir
from .deberta_probe import read_export
from .deberta_rows import differences, digest, precise_layers, validate_ports, within_cpu_limits

# x * sigmoid(LEAD x + CUBE x^3 + FIFTH x^5), a least-squares fit to the exact GELU.
LEAD, CUBE, FIFTH = 1.59501577, 7.40112924e-02, -7.03033618e-04
# The polynomial turns over at |x| = 8.35 and crosses zero at 11.1, and the encoder
# drives units well past both. Its even part is held from |x| = BOUND on, where the exact GELU is x or 0
# to well below one F16 step.
BOUND = 8.0
# The largest exp is e^SHIFT, about 55, and a weight flushes at e^(SHIFT - 13.7) of it.
SHIFT = 4.0
# Weights sum to SPREAD in each row until the context product is scaled back.
SPREAD = 256.0
SHAPING = ("Reshape", "Transpose", "Slice")


def _is_constant(node):
    return node.get_type_name() == "Constant"


def _named(node, name):
    node.set_friendly_name(name)
    return node


def _number(value, name):
    return _named(ops.constant(np.float32(value)), name)


def _readers(node):
    return list(node.output(0).get_target_inputs())


def _fixed(node):
    """The port of `node` that reads its one constant operand, and that constant."""
    ports = [port for port in node.inputs() if _is_constant(port.get_source_output().get_node())]
    if len(ports) != 1 or ports[0].get_source_output().element_type != ov.Type.f32:
        raise ValueError(f"expected one F32 constant operand at {node.friendly_name}")
    return ports[0], ports[0].get_source_output().get_node()


def _computed(node):
    """The one operand of `node` that is not a constant."""
    values = [value for value in node.input_values() if not _is_constant(value.get_node())]
    if len(values) != 1:
        raise ValueError(f"expected one computed operand at {node.friendly_name}")
    return values[0]


def _scale(node, factor, name):
    """Multiply the constant operand of `node` by `factor`. Other readers of it keep the original."""
    port, constant = _fixed(node)
    port.replace_source_output(_named(ops.constant(constant.data * np.float32(factor)), name).output(0))


def _scalar(node):
    """The value of a layer that multiplies by one scalar constant."""
    if node.get_type_name() != "Multiply":
        raise ValueError(f"expected a scale at {node.friendly_name}")
    constant = _fixed(node)[1]
    if constant.data.size != 1:
        raise ValueError(f"expected a scalar scale at {node.friendly_name}")
    return constant.data.item()


def _dense(top, reader):
    """The layers of a dense layer that only `reader` reads: its bias add, if it has one, and its product."""
    layers = [top]
    if top.get_type_name() == "Add":
        layers.append(_computed(top).get_node())
    names = [[port.get_node().friendly_name for port in _readers(layer)] for layer in layers]
    if (layers[-1].get_type_name() != "MatMul"
            or names != [[reader.friendly_name], [top.friendly_name]][:len(layers)]):
        raise ValueError(f"expected a dense layer of its own before {reader.friendly_name}")
    for layer in layers:
        _fixed(layer)
    return layers


def _upstream(value, kinds):
    """Follow `value` up through layers of `kinds`: those layers, and the first layer of another kind."""
    passed, node = [], value.get_node()
    while node.get_type_name() in kinds:
        passed.append(node)
        node = _computed(node).get_node()
    return passed, node


def _masked_scores(softmax):
    """The select a softmax reads: hidden positions, the F32 minimum, then the scores."""
    select = softmax.input_value(0).get_node()
    rank = len(softmax.output(0).partial_shape)
    if (select.get_type_name() != "Select" or len(_readers(select)) != 1
            or softmax.get_attributes()["axis"] % rank != rank - 1):
        raise ValueError(f"expected masked attention before {softmax.friendly_name}")
    fill = select.input_value(1).get_node()
    if (not _is_constant(fill) or fill.data.dtype != np.float32 or fill.data.size != 1
            or fill.data.item() != np.finfo(np.float32).min):
        raise ValueError(f"unexpected attention mask constant before {softmax.friendly_name}")
    if select.input_value(0).get_node().get_type_name() != "LogicalNot":
        raise ValueError(f"expected the negated mask before {softmax.friendly_name}")
    return select


def _exact_score_scale(softmax):
    name = softmax.friendly_name
    scores = _upstream(_masked_scores(softmax).input_value(2), ("Reshape",))[1]
    terms, pending = [], [scores]
    while pending:
        node = pending.pop()
        if node.get_type_name() == "Add" and not any(_is_constant(v.get_node()) for v in node.input_values()):
            pending.extend(value.get_node() for value in node.input_values())
        else:
            terms.append(node)
    content = [node for node in terms if node.get_type_name() == "MatMul"]
    positions = [node for node in terms if node.get_type_name() == "Multiply"]
    if len(terms) != 3 or len(content) != 1 or len(positions) != 2:
        raise ValueError(f"expected content and two scaled position scores before {name}")
    keys = content[0].input_value(1).get_node()
    scale = _scalar(keys)
    if any(_scalar(node) != scale for node in positions) or not 0 < scale < math.inf:
        raise ValueError(f"expected one score scale before {name}")
    exact = 2.0 ** round(math.log2(scale))

    # Everything that reads the keys between their projection and their scale
    # sees them times scale / exact: the scale itself, and the position product.
    passed, top = _upstream(_computed(keys), SHAPING)
    path = {node.friendly_name for node in (keys, *passed)}
    projection = _dense(top, passed[-1] if passed else keys)
    others = [port.get_node() for node in passed for port in _readers(node)
              if port.get_node().friendly_name not in path]
    if len(others) != 1 or others[0].get_type_name() != "MatMul":
        raise ValueError(f"expected the keys to feed one position product before {name}")
    tables = {}
    for node in positions:
        passed, table = _upstream(_computed(node), SHAPING)
        if table.get_type_name() != "MatMul" or any(len(_readers(layer)) != 1 for layer in (table, *passed)):
            raise ValueError(f"expected a position product of its own under {node.friendly_name}")
        _fixed(table)
        # The key side already carries scale / exact.
        tables[table.friendly_name == others[0].friendly_name] = (node, table)
    if set(tables) != {True, False}:
        raise ValueError(f"expected one position product from the keys before {name}")

    port, constant = _fixed(keys)
    port.replace_source_output(
        _named(ops.constant(np.full(constant.data.shape, exact, np.float32)), keys.friendly_name + "/exact").output(0))
    for layer in projection:
        _scale(layer, scale / exact, layer.friendly_name + "/score_scale")
    for from_keys, (node, table) in tables.items():
        _scale(table, exact if from_keys else scale, table.friendly_name + "/score_scale")
        value = _computed(node)
        for port in _readers(node):
            port.replace_source_output(value)


def exact_score_scale(graph):
    """Fold each attention's score scale into its weights. Returns the attentions changed.

    This and the two below change `graph` itself, and a refusal can leave earlier
    layers changed. `rebuild_kernels` works on a copy.
    """
    found = [node for node in graph.get_ordered_ops() if node.get_type_name() == "Softmax"]
    for node in found:
        _exact_score_scale(node)
    graph.validate_nodes_and_infer_types()
    return len(found)


def _exp_softmax(softmax):
    name = softmax.friendly_name
    select = _masked_scores(softmax)
    shape = softmax.output(0).partial_shape
    if shape.is_dynamic:
        raise ValueError(f"expected static attention at {name}")
    reader = _readers(softmax)
    while len(reader) == 1 and reader[0].get_node().get_type_name() == "Reshape":
        reader = _readers(reader[0].get_node())
    if len(reader) != 1 or reader[0].get_node().get_type_name() != "MatMul":
        raise ValueError(f"expected only the context product to read {name}")
    context = reader[0].get_node()

    hidden, fill, scores = (select.input_value(index) for index in range(3))
    floor = np.full_like(fill.get_node().data, np.finfo(np.float16).min)
    select.input(0).replace_source_output(hidden.get_node().input_value(0))
    select.input(1).replace_source_output(scores)
    select.input(2).replace_source_output(_named(ops.constant(floor), name + "/fill").output(0))
    masked = select.output(0)
    last = _named(ops.constant(np.array([len(shape) - 1], np.int64)), name + "/axis")
    top = _named(ops.reduce_max(masked, last, True), name + "/top")
    lowered = _named(ops.subtract(top, _number(SHIFT, name + "/shift")), name + "/lowered")
    raised = _named(ops.exp(_named(ops.subtract(masked, lowered), name + "/shifted")), name + "/exp")
    ones = _named(ops.constant(np.ones((shape[-1].get_length(), 1), np.float32)), name + "/ones")
    total = _named(ops.matmul(raised, ones, False, False), name + "/sum")
    share = _named(ops.divide(_number(SPREAD, name + "/spread"), total), name + "/share")
    weights = _named(ops.multiply(raised, share), name + "/weights")
    for port in _readers(softmax):
        port.replace_source_output(weights.output(0))
    after = _readers(context)
    restored = _named(ops.multiply(context.output(0), _number(1 / SPREAD, context.friendly_name + "/spread")),
                      context.friendly_name + "/unspread")
    for port in after:
        port.replace_source_output(restored.output(0))


def exp_softmax(graph):
    """Rebuild each masked attention softmax from exp. Returns the count."""
    found = [node for node in graph.get_ordered_ops() if node.get_type_name() == "Softmax"]
    for node in found:
        _exp_softmax(node)
    graph.validate_nodes_and_infer_types()
    return len(found)


def _sigmoid_gelu(gelu):
    name = gelu.friendly_name
    readers = _readers(gelu)
    if len(readers) != 1 or readers[0].get_node().get_type_name() != "MatMul":
        raise ValueError(f"expected one dense layer after {name}")
    after = readers[0].get_node()
    _fixed(after)
    for layer in _dense(gelu.input_value(0).get_node(), gelu):
        _scale(layer, LEAD, layer.friendly_name + "/gelu")
    _scale(after, 1 / LEAD, after.friendly_name + "/gelu")

    # With z = LEAD x: weight = CUBE x^2 / LEAD, so z * weight = CUBE x^3 and
    # z * weight^2 * FIFTH LEAD / CUBE^2 = FIFTH x^5.
    z = gelu.input_value(0)
    weight = _named(ops.multiply(_named(ops.multiply(z, z), name + "/square"),
                                 _number(CUBE / LEAD ** 3, name + "/cube")), name + "/weight")
    weight = _named(ops.clamp(weight, 0.0, BOUND ** 2 * CUBE / LEAD), name + "/held")
    third = _named(ops.multiply(z, weight), name + "/third")
    fifth = _named(ops.multiply(_named(ops.multiply(third, weight), name + "/raised"),
                                _number(FIFTH * LEAD / CUBE ** 2, name + "/fifth_scale")), name + "/fifth")
    odd = _named(ops.add(third, fifth), name + "/odd")
    gate = _named(ops.sigmoid(_named(ops.add(z, odd), name + "/argument")), name + "/gate")
    readers[0].replace_source_output(_named(ops.multiply(z, gate), name + "/out").output(0))


def sigmoid_gelu(graph):
    """Rebuild each GELU between two dense layers from sigmoid. Returns the count."""
    found = [node for node in graph.get_ordered_ops() if node.get_type_name() == "Gelu"]
    for node in found:
        _sigmoid_gelu(node)
    graph.validate_nodes_and_infer_types()
    return len(found)


def rebuild_kernels(source):
    """A copy of `source` with every attention and GELU rebuilt, and the number of encoder layers."""
    if source.is_dynamic():
        raise ValueError("expected a static encoder")
    graph = source.clone()
    layers = exact_score_scale(graph)
    if not layers or (exp_softmax(graph), sigmoid_gelu(graph)) != (layers, layers):
        raise ValueError("expected one softmax and one GELU in each encoder layer")
    # A precision mark is matched by layer name, so the next export needs each name once.
    names = [node.friendly_name for node in graph.get_ordered_ops()]
    if len(set(names)) != len(names):
        raise ValueError("a rebuilt layer took a name the encoder already uses")
    return graph, layers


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
        raise ValueError("the source export already marks layers: rebuild the kernels before deberta_stream")
    graph, layers = rebuild_kernels(parent)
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
            row = differences(expected, cpu(inputs)[0][0, :len(expected)])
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
                       cases=checks, rebuilt_layers=layers,
                       kernels={"gelu": [LEAD, CUBE, FIFTH, BOUND], "softmax": [SHIFT, SPREAD]})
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
