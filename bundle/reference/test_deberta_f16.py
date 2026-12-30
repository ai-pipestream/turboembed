"""The CPU emulation of the NPU's per-layer precision rounds what the IR leaves unmarked."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from .deberta_f16 import half_precision
from .deberta_stream import save_marked

# F16 has steps of 2^-10 above 1, so 1 + 2^-12 rounds to 1.
STEP = np.float32(2.0 ** -12)


def run(graph, value):
    return ov.Core().compile_model(graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})([value])[0]


def chain():
    """(x + 1 - 1) * 4096: exact in F32, zero once x + 1 rounds to F16."""
    x = ops.parameter([1, 3], np.float32, name="x")
    one = np.ones((1, 3), np.float32)
    raised = ops.add(x, ops.constant(one), name="raised")
    back = ops.subtract(raised, ops.constant(one), name="back")
    return ov.Model([ops.multiply(back, ops.constant(np.float32(4096)), name="scaled")], [x])


class HalfPrecisionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.x = np.full((1, 3), STEP, np.float32)

    def marked(self, graph, names):
        return save_marked(ov.Core(), graph, names, self.root / "model.xml")

    def test_an_unmarked_layer_rounds_to_f16(self):
        graph = chain()
        np.testing.assert_array_equal(run(graph, self.x), np.ones((1, 3), np.float32))
        np.testing.assert_array_equal(run(half_precision(graph), self.x), np.zeros((1, 3), np.float32))
        # The source graph is left as it was.
        np.testing.assert_array_equal(run(graph, self.x), np.ones((1, 3), np.float32))

    def test_marked_layers_keep_f32_between_them(self):
        both = self.marked(chain(), ["raised", "back"])
        np.testing.assert_array_equal(run(half_precision(both), self.x), np.ones((1, 3), np.float32))

    def test_a_marked_layer_hands_f16_to_an_unmarked_one(self):
        first = self.marked(chain(), ["raised"])
        np.testing.assert_array_equal(run(half_precision(first), self.x), np.zeros((1, 3), np.float32))

    def test_constants_round_on_the_way_into_an_unmarked_layer(self):
        x = ops.parameter([1, 3], np.float32, name="x")
        shared = ops.constant(np.full((1, 3), 1 + STEP, np.float32))
        outputs = [ops.multiply(x, shared, name="lowered"), ops.multiply(x, shared, name="kept")]
        graph = self.marked(ov.Model(outputs, [x]), ["kept"])
        emulated = ov.Core().compile_model(half_precision(graph), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        ones = np.ones((1, 3), np.float32)
        result = emulated([ones])
        np.testing.assert_array_equal(result[0], ones)
        np.testing.assert_array_equal(result[1], ones + STEP)

    def test_a_finite_constant_past_f16_is_clamped(self):
        x = ops.parameter([1, 3], np.float32, name="x")
        low = ops.constant(np.full((1, 3), np.finfo(np.float32).min, np.float32))
        graph = ov.Model([ops.maximum(x, low, name="floor")], [x])
        result = run(half_precision(graph), np.full((1, 3), -np.inf, np.float32))
        np.testing.assert_array_equal(result, np.full((1, 3), np.finfo(np.float16).min, np.float32))

    def test_a_value_below_the_smallest_normal_f16_is_zero(self):
        # The device keeps no subnormals: 2^-14 is the last value above zero.
        tiny = np.float32(2.0 ** -14)
        x = ops.parameter([1, 3], np.float32, name="x")
        graph = ov.Model([ops.multiply(x, ops.constant(np.float32(0.5)), name="halved")], [x])
        values = np.array([[2 * tiny, 1.5 * tiny, -1.5 * tiny]], np.float32)
        np.testing.assert_array_equal(run(graph, values), values / 2)
        np.testing.assert_array_equal(run(half_precision(graph), values), np.array([[tiny, 0, 0]], np.float32))
        # Only a small finite value is flushed. What is not finite must stay visible.
        broken = np.array([[np.nan, np.inf, -np.inf]], np.float32)
        self.assertFalse(np.isfinite(run(half_precision(graph), broken)).any())
        # A constant on its way into an unmarked layer loses its subnormals as well.
        small = ops.constant(np.array([[tiny, tiny / 2, -tiny / 2]], np.float32))
        graph = ov.Model([ops.add(x, small, name="shifted")], [x])
        np.testing.assert_array_equal(run(half_precision(graph), np.zeros((1, 3), np.float32)),
                                      np.array([[tiny, 0, 0]], np.float32))

    def test_a_constant_bias_is_added_before_the_layer_rounds(self):
        x = ops.parameter([1, 1], np.float32, name="x")
        product = ops.matmul(x, ops.constant(np.array([[1]], np.float32)), False, True, name="dense")
        graph = ov.Model([ops.add(product, ops.constant(np.array([[-2048]], np.float32)), name="bias")], [x])
        # F16 has steps of 2 above 2048. Rounding 2049 before the bias would give 0.
        result = run(half_precision(graph), np.array([[2049]], np.float32))
        np.testing.assert_array_equal(result, np.array([[1]], np.float32))
        # A product that something else also reads is a layer of its own.
        graph = ov.Model([graph.output(0).get_node(), product], [x])
        result = ov.Core().compile_model(half_precision(graph), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})(
            [np.array([[2049]], np.float32)])
        np.testing.assert_array_equal(result[0], np.array([[0]], np.float32))
        np.testing.assert_array_equal(result[1], np.array([[2048]], np.float32))
