"""Run in the pinned DFC image: python -m unittest test_outliers."""

import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

import outliers

SEQ, HIDDEN, INNER = 5, 12, 20
# The loud neurons planted in every feed-forward block.
NEURONS = [3, 17]


class Encoder:
    """A BERT encoder small enough to read: one head, an exact GELU spelled
    out as the exports spell it, and normalizations after the residual adds.
    With relative it scores positions as DeBERTa's export does (deberta.py):
    two more dense layers read the state, and their rotated sum is added to
    the scores, which token_live clears for a query the mask drops."""

    def __init__(self, layers=2, relative=False):
        self.rng = np.random.default_rng(0)
        self.relative = relative
        self.nodes, self.tables = [], []
        rows = self.node("Add", ["word_rows", self.table("/positions", self.rng.normal(0, 0.1, (1, SEQ, HIDDEN)))], "/embeddings/Add")
        state = self.normalize(rows, "/embeddings")
        for i in range(layers):
            state = self.layer(state, f"/encoder/layer.{i}")
        self.output = state

    def table(self, name, value):
        self.tables.append(numpy_helper.from_array(np.asarray(value, np.float32), name))
        return name

    def node(self, op, inputs, name, **attributes):
        self.nodes.append(helper.make_node(op, inputs, [f"{name}_output_0"], name, **attributes))
        return f"{name}_output_0"

    def dense(self, x, name, size, bias):
        w = self.table(f"{name}.weight", size)
        return self.node("Add", [self.table(f"{name}.bias", bias), self.node("MatMul", [x, w], f"{name}/MatMul")], f"{name}/Add")

    def normalize(self, x, name):
        gain, shift = self.rng.normal(1, 0.1, HIDDEN), self.rng.normal(0, 0.1, HIDDEN)
        return self.node("LayerNormalization", [x, self.table(f"{name}.gain", gain), self.table(f"{name}.shift", shift)], f"{name}/LayerNorm")

    def layer(self, state, name):
        w = lambda *shape: self.rng.normal(0, 0.3, shape)
        q, k, v = (self.dense(state, f"{name}/attention/self/{p}", w(HIDDEN, HIDDEN), w(HIDDEN)) for p in ("query", "key", "value"))
        scores = self.node("MatMul", [q, self.node("Transpose", [k], f"{name}/T", perm=[0, 2, 1])], f"{name}/scores")
        if self.relative:
            turned = [self.node("Mul", [self.dense(state, f"{name}/{p}", w(HIDDEN, SEQ), w(SEQ)), self.table(f"{name}/{p}_shift", w(1, SEQ, SEQ))], f"{name}/{p}/Mul")
                      for p in ("cos", "sin")]
            turned = self.node("Add", turned, f"{name}/turned")
            by_offset = self.node("MatMul", [turned, self.table(f"{name}/offsets", w(SEQ, SEQ))], f"{name}/offset/MatMul")
            scores = self.node("Add", [scores, by_offset], f"{name}/relative")
        masked = self.node("Add", [scores, "attn_bias"], f"{name}/masked")
        if self.relative:
            masked = self.node("Mul", [masked, "token_live"], f"{name}/live")
        share = self.node("Softmax", [masked], f"{name}/Softmax", axis=-1)
        y = self.dense(self.node("MatMul", [share, v], f"{name}/context"), f"{name}/attention/output/dense", w(HIDDEN, HIDDEN), w(HIDDEN))
        state = self.normalize(self.node("Add", [y, state], f"{name}/attention/output/Add"), f"{name}/attention/output")
        first, second = w(HIDDEN, INNER), w(INNER, HIDDEN)
        first[:, NEURONS] *= 40
        h = self.dense(state, f"{name}/intermediate/dense", first, w(INNER))
        act = f"{name}/intermediate/act"
        half = self.node("Add", [self.node("Erf", [self.node("Div", [h, self.table(f"{act}.root", 2**0.5)], f"{act}/Div")], f"{act}/Erf"),
                                 self.table(f"{act}.one", 1)], f"{act}/Add")
        h = self.node("Mul", [self.node("Mul", [h, half], f"{act}/Mul"), self.table(f"{act}.half", 0.5)], f"{act}/Mul_1")
        y = self.dense(h, f"{name}/output/dense", second, w(HIDDEN))
        return self.normalize(self.node("Add", [y, state], f"{name}/output/Add"), f"{name}/output")

    def model(self):
        value = lambda n, shape: helper.make_tensor_value_info(n, TensorProto.FLOAT, shape)
        inputs = [value("word_rows", [1, SEQ, HIDDEN]), value("attn_bias", [1, 1, SEQ])]
        if self.relative:
            inputs.append(value("token_live", [1, SEQ, 1]))
        g = helper.make_graph(self.nodes, "encoder", inputs, [value(self.output, [1, SEQ, HIDDEN])], self.tables)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        onnx.checker.check_model(m)
        return m


def frames(count, seed):
    rng = np.random.default_rng(seed)
    bias = np.zeros((count, 1, SEQ), np.float32)
    bias[1::2, :, -1] = -100
    return rng.normal(0, 1, (count, 1, SEQ, HIDDEN)).astype(np.float32), bias


def feeds(rows, bias, relative=False):
    """The graph's inputs on each frame. A query is live where its key is."""
    inputs = [{"word_rows": r, "attn_bias": b[None]} for r, b in zip(rows, bias)]
    for frame in inputs if relative else ():
        frame["token_live"] = (frame["attn_bias"] == 0).astype(np.float32).reshape(1, SEQ, 1)
    return inputs


def run(model, tensors, frames):
    """These tensors of a model on each frame."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    m.graph.output.extend(helper.make_tensor_value_info(t, TensorProto.FLOAT, None) for t in tensors)
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    got = [s.run(tensors, frame) for frame in frames]
    return [np.concatenate([g[i] for g in got]) for i in range(len(tensors))]


class SplitOutliers(unittest.TestCase):
    relative = False

    def setUp(self):
        self.whole = Encoder(relative=self.relative).model()
        self.frames = feeds(*frames(8, 1), self.relative)
        cut = onnx.ModelProto()
        cut.CopyFrom(self.whole)
        self.split, self.wide = outliers.split(cut, self.frames, neurons=2)

    def test_the_graph_computes_what_it_did(self):
        # On the texts it chose the outliers by, and on others.
        out = self.whole.graph.output[0].name
        for texts in self.frames, feeds(*frames(8, 2), self.relative):
            [want], [got] = run(self.whole, [out], texts), run(self.split, [out], texts)
            self.assertLess(np.abs(want - got).max() / np.abs(want).max(), 1e-5)

    def test_the_loud_neurons_are_zero_in_the_block_and_whole_beside_it(self):
        for layer in range(2):
            act = f"/encoder/layer.{layer}/intermediate/act/Mul_1_output_0"
            [want], [got] = run(self.whole, [act], self.frames), run(self.split, [act], self.frames)
            self.assertEqual(np.abs(got[..., NEURONS]).max(), 0)
            quiet = [i for i in range(INNER) if i not in NEURONS]
            np.testing.assert_allclose(got[..., quiet], want[..., quiet], rtol=1e-4, atol=1e-4)
            self.assertLess(np.abs(got).max() * 5, np.abs(want).max())
            [table] = [t for t in self.split.graph.initializer if t.name.startswith(f"/encoder/layer.{layer}/intermediate/") and t.dims == [HIDDEN, 2]]
            [whole] = [t for t in self.whole.graph.initializer if t.name == f"/encoder/layer.{layer}/intermediate/dense.weight"]
            np.testing.assert_array_equal(numpy_helper.to_array(table), numpy_helper.to_array(whole)[:, NEURONS])

    def test_the_loud_neurons_leave_the_tables_the_others_share(self):
        # A table has one step: its largest weight must not be a loud neuron's.
        for layer in range(2):
            for dense, axis in ("intermediate", 1), ("output", 0):
                name = f"/encoder/layer.{layer}/{dense}/dense"
                [node] = [n for n in self.split.graph.node if n.name == f"{name}/MatMul"]
                got, want = (next(numpy_helper.to_array(t) for t in m.graph.initializer if t.name == i)
                             for m, i in ((self.split, node.input[1]), (self.whole, f"{name}.weight")))
                self.assertEqual(np.abs(np.take(got, NEURONS, axis)).max(), 0)
                quiet = [i for i in range(INNER) if i not in NEURONS]
                np.testing.assert_array_equal(np.take(got, quiet, axis), np.take(want, quiet, axis))
            # The state goes to the residual add, the block and the path.
            state = f"/encoder/layer.{layer}/attention/output/LayerNorm_output_0"
            self.assertEqual(sorted(n.op_type for n in self.split.graph.node if state in n.input), ["Add", "MatMul", "MatMul"])

    def test_what_the_outliers_pass_through_is_kept_at_16_bits(self):
        # The word rows' add; of each encoder layer the two residual adds, the
        # path's two dense layers and its add. Not the attention's own adds.
        named = [n for n in self.split.graph.node if n.name in self.wide]
        self.assertEqual(len(self.wide), 11)
        self.assertEqual(len(named), 11)
        self.assertEqual(sum(n.op_type == "MatMul" for n in named), 4)
        for layer in range(2):
            self.assertIn(f"/encoder/layer.{layer}/attention/output/Add", self.wide)
            self.assertIn(f"/encoder/layer.{layer}/output/Add", self.wide)
            for own in "masked", "relative", "turned":
                self.assertNotIn(f"/encoder/layer.{layer}/{own}", self.wide)
        self.assertIn("/embeddings/Add", self.wide)
        layers = {f"encoder/conv{i}": {"type": "conv", "original_names": [n.name]} for i, n in enumerate(self.split.graph.node)}
        layers["encoder/input_layer1"] = {"type": "input_layer"}
        want = ["{normalization*}", *(f"conv{i}" for i, n in enumerate(self.split.graph.node) if n.name in self.wide)]
        lines = lambda names: [f"quantization_param({n}, precision_mode=a16_w16)" for n in names]
        self.assertEqual(outliers.a16_lines(layers, self.wide), lines(want))
        # A node the parse made two layers of has both at 16 bits.
        layers["encoder/ew_add99"] = {"type": "ew_add", "original_names": self.wide[:1]}
        self.assertEqual(outliers.a16_lines(layers, self.wide), lines([*want, "ew_add99"]))

    def test_a_layer_the_compiler_does_not_name_is_refused(self):
        with self.assertRaises(SystemExit) as refused:
            outliers.a16_lines({"encoder/conv1": {"type": "conv", "original_names": self.wide[:1]}}, self.wide)
        self.assertIn("1 of 11", str(refused.exception))

    def test_a_graph_that_is_not_a_bert_encoder_is_refused(self):
        whole = Encoder(relative=self.relative)
        whole.nodes = [n for n in whole.nodes if n.name.startswith("/embeddings")]
        whole.output = "/embeddings/LayerNorm_output_0"
        with self.assertRaises(SystemExit):
            outliers.split(whole.model(), self.frames)

    def test_as_many_outliers_as_neurons_are_refused(self):
        with self.assertRaises(SystemExit):
            outliers.split(Encoder(relative=self.relative).model(), self.frames, neurons=INNER)


class SplitOutliersOfARelativeEncoder(SplitOutliers):
    """The same of an encoder whose attention scores positions as DeBERTa's."""

    relative = True


if __name__ == "__main__":
    unittest.main()
