"""Emulate on the CPU the precision an Intel NPU compile gives each layer.

The NPU compiler lowers F32 layers to F16. It keeps a layer in F32 only when
the IR marks it and the compile asks for accuracy mode (deberta_stream).
`half_precision` rewrites a copy of a graph so the CPU plugin shows the same
arithmetic: every unmarked float layer rounds its result to 11 significant
bits, and a constant is rounded on its way into an unmarked layer.

This is the best case for a device. Each layer is rounded once, to nearest,
on its result. A kernel that also loses precision inside the layer does
worse, so a graph that fails here has no reason to pass on the device, and
a graph that passes here still has to be measured there.

The NPU keeps no subnormal F16: a result or a converted value below the
smallest normal one, 2^-14, arrives as zero. That was measured on results
and on F32 to F16 conversions, and is assumed here for constants as well.
"""
import numpy as np
import openvino as ov
from openvino import opset8 as ops

from .deberta_rows import precise_layers

# Layers that carry values without computing in floating point.
EXACT = {"Parameter", "Result", "Constant", "Convert", "ShapeOf"}
# Veltkamp's splitter for 24 - 13 = 11 significant bits, the F16 significand.
SPLIT = np.float32(2 ** 13 + 1)
# The smallest normal F16. The device has nothing between it and zero.
TINY = np.float32(np.finfo(np.float16).tiny)


def _round(value):
    # The CPU plugin removes an F32 -> F16 -> F32 Convert pair, so round with
    # F32 arithmetic it has to keep: hi = c + (x - c) with c = x * (2^13 + 1).
    scaled = ops.multiply(value, ops.constant(SPLIT))
    rounded = ops.add(scaled, ops.subtract(value, scaled))
    # A value that is not finite is not below anything, and stays as it is.
    flushed = ops.less(ops.abs(rounded), ops.constant(TINY))
    return ops.select(flushed, ops.constant(np.float32(0)), rounded).output(0)


def nearest_f16(data):
    """F32 `data` as the device holds a constant: each value on its nearest F16, in F32."""
    with np.errstate(over="ignore"):
        lowered = data.astype(np.float16).astype(np.float32)
    # The compiler clamps a finite constant that overflows F16.
    limit = np.float32(np.finfo(np.float16).max)
    lowered = np.where(np.isinf(lowered) & np.isfinite(data), np.sign(data) * limit, lowered)
    return np.where(np.abs(lowered) < TINY, 0, lowered).astype(np.float32)


def _has_constant(node):
    return any(port.get_source_output().get_node().get_type_name() == "Constant" for port in node.inputs())


def half_precision(source):
    """A copy of `source` that computes in F16 everywhere the IR does not mark."""
    graph = source.clone()
    kept = set(precise_layers(graph))

    def lowered(node):
        return node.get_type_name() not in EXACT and node.friendly_name not in kept

    for node in graph.get_ordered_ops():
        kind = node.get_type_name()
        if kind == "Constant":
            if node.output(0).element_type != ov.Type.f32:
                continue
            targets = [port for port in node.output(0).get_target_inputs() if lowered(port.get_node())]
            if targets:
                constant = ops.constant(nearest_f16(node.data))
                constant.set_friendly_name(node.friendly_name + "/f16")
                for port in targets:
                    port.replace_source_output(constant.output(0))
            continue
        if kind in EXACT:
            continue
        for value in node.outputs():
            if value.element_type != ov.Type.f32:
                continue
            targets = list(value.get_target_inputs())
            if not lowered(node):
                # A marked layer hands F32 to marked layers and F16 to the rest.
                targets = [port for port in targets if lowered(port.get_node())]
            elif kind == "MatMul" and len(targets) == 1:
                bias = targets[0].get_node()
                if bias.get_type_name() == "Add" and lowered(bias) and _has_constant(bias):
                    continue  # the device adds a constant bias inside the same layer
            if targets:
                rounded = _round(value)
                for port in targets:
                    port.replace_source_output(rounded)
    graph.validate_nodes_and_infer_types()
    return graph
