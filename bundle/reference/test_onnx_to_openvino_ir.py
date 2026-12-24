"""What the embeddings cut reads of an export's attention, the one bias
every Softmax adds, whether or not the scores were scaled first; and that
converting the cut twice gives the same IR.

Needs onnx, openvino and numpy at the pins of requirements.txt."""

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import openvino as ov
from onnx import TensorProto, helper, numpy_helper

import onnx_to_openvino_ir as ir


def attention(scale, bias="mask", inline=False):
    """One layer's attention up to its Softmax: query x key, `scale` (Div,
    Mul or None) by a constant, plus `bias`. The mask is itself a Mul by a
    constant, as an export makes it, of a tensor that is no MatMul."""
    const = [numpy_helper.from_array(np.float32(v), n) for n, v in (("root", 5.0), ("lowest", -1e9))]
    nodes = [helper.make_node("Constant", [], [t.name], value=t) for t in const] if inline else []
    nodes += [
        helper.make_node("Mul", ["dropped", "lowest"], ["mask"]),
        helper.make_node("MatMul", ["query", "key"], ["product"]),
    ]
    scores = "product"
    if scale:
        nodes.append(helper.make_node(scale, ["product", "root"], ["scaled"]))
        scores = "scaled"
    nodes += [helper.make_node("Add", [scores, bias], ["sum"]), helper.make_node("Softmax", ["sum"], ["out"])]
    value = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 1, 2, 2])
    names = ["query", "key", "dropped", "other", "third"]
    return helper.make_graph(nodes, "g", [value(n) for n in names], [value("out")], [] if inline else const)


class AttentionBias(unittest.TestCase):
    def test_the_bias_is_found_beside_scores_scaled_or_not(self):
        for scale in (None, "Div", "Mul"):
            for inline in (False, True):
                with self.subTest(scale=scale, inline=inline):
                    self.assertEqual(ir._attention_bias(attention(scale, inline=inline)), "mask")

    def test_two_scores_or_none_are_refused(self):
        with self.assertRaises(SystemExit):
            ir._attention_bias(attention("Div", bias="product"))
        graph = attention(None)
        # The query-key product becomes an Add: nothing left is scores.
        graph.node[1].op_type = "Add"
        with self.assertRaises(SystemExit):
            ir._attention_bias(graph)

    def test_scores_divided_by_a_tensor_are_not_scaled_scores(self):
        graph = attention("Div")
        graph.node[2].input[1] = "other"
        with self.assertRaises(SystemExit):
            ir._attention_bias(graph)

    def test_a_constant_divided_by_the_scores_is_not_scaled_scores(self):
        graph = attention("Div")
        graph.node[2].input[:] = ["root", "product"]
        with self.assertRaises(SystemExit):
            ir._attention_bias(graph)

    def test_a_constant_times_the_scores_is_scaled_scores(self):
        graph = attention("Mul")
        graph.node[2].input[:] = ["root", "product"]
        self.assertEqual(ir._attention_bias(graph), "mask")


class Reproducible(unittest.TestCase):
    def test_a_graph_converted_twice_is_the_same_ir(self):
        irs = []
        for _ in range(2):
            # In a process of its own, as the bundle tool runs each: the
            # converter numbers its constants from the process's start.
            with tempfile.TemporaryDirectory() as out:
                subprocess.run([sys.executable, "-B", __file__, "convert", out], check=True)
                self.assertEqual(sorted(os.listdir(out)), ["model.bin", "model.xml"])
                irs.append([pathlib.Path(out, f).read_bytes() for f in ("model.xml", "model.bin")])
        self.assertEqual(irs[0], irs[1])


def convert(out):
    model = helper.make_model(attention("Div"), opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    with ir._scratch_onnx(model) as path:
        ov.save_model(ov.convert_model(path), os.path.join(out, "model.xml"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["convert"]:
        convert(sys.argv[2])
    else:
        unittest.main()
