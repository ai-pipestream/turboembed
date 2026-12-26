"""Run in the pinned DFC image: python -m unittest test_outliers."""

import unittest
from unittest import mock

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
    the scores, which token_live clears for a query the mask drops. The states
    have a loud channel if one is named."""

    def __init__(self, layers=2, relative=False, channel=None):
        self.rng = np.random.default_rng(0)
        self.relative = relative
        self.channel = channel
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
        if self.channel is not None:
            gain[self.channel] *= 40
            shift[self.channel] = 20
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


def parsed(graph):
    """The compiler's parse of a graph, one layer a node, with a LeakyRelu in
    the layer before it, and the name of the layer that makes each tensor."""
    layers, makers = {}, {}
    for i, node in enumerate(graph.node):
        if node.op_type == "LeakyRelu":
            layers[f"encoder/{makers[node.input[0]]}"]["original_names"].append(node.name)
            makers[node.output[0]] = makers[node.input[0]]
            continue
        kind = "normalization" if node.op_type == "Mul" or node.name.endswith("/outliers/centred/Add") else "conv"
        layers[f"encoder/{kind}{i}"] = {"type": kind, "original_names": [node.name]}
        makers.update({t: f"{kind}{i}" for t in node.output})
    return layers, makers


class SplitOutliers(unittest.TestCase):
    relative = False

    def setUp(self):
        self.whole = Encoder(relative=self.relative).model()
        self.frames = feeds(*frames(8, 1), self.relative)
        cut = onnx.ModelProto()
        cut.CopyFrom(self.whole)
        self.split, self.wide, turned = outliers.split(cut, self.frames, neurons=2)
        self.assertEqual(turned, [])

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


def rounded(x, low, high):
    """x as the compiler keeps an 8-bit tensor of this range."""
    step = (high - low) / 255
    return np.round(x / step) * step


def kept_at_8_bits(state, table):
    """What a dense layer of this table makes of a state when both have 8 bits."""
    largest = np.abs(table).max()
    return rounded(state, state.min(), state.max()) @ rounded(table, -largest, largest)


class LoudChannelsTurnedDown(unittest.TestCase):
    """split with down, of an encoder whose states have a loud channel."""

    LOUD = 5

    def setUp(self):
        self.whole = Encoder(relative=True, channel=self.LOUD).model()
        self.frames = feeds(*frames(8, 1), relative=True)
        self.split, self.wide, self.turned = self.cut(neurons=2, down=True)
        self.tables = {t.name: numpy_helper.to_array(t) for m in (self.whole, self.split) for t in m.graph.initializer}
        self.nodes = {n.name: n for n in self.split.graph.node}
        # The state in front of each layer's attention and of its feed-forward
        # block, and the dense layers that read it.
        self.states = {}
        for layer, before in enumerate(("/embeddings", "/encoder/layer.0/output")):
            name = f"/encoder/layer.{layer}"
            self.states[f"{before}/LayerNorm_output_0"] = [f"{name}/{p}" for p in ("attention/self/query", "attention/self/key", "attention/self/value", "cos", "sin")]
            self.states[f"{name}/attention/output/LayerNorm_output_0"] = [f"{name}/intermediate/dense"]

    def cut(self, **how):
        cut = onnx.ModelProto()
        cut.CopyFrom(self.whole)
        return outliers.split(cut, self.frames, **how)

    def readers(self, tensor, graph=None):
        return [n for n in (graph or self.split).graph.node if tensor in n.input]

    def block(self, layer):
        """The nodes of a block's first dense layer, of its second and of the
        Mul in front, and their tables."""
        name = f"/encoder/layer.{layer}"
        nodes = [self.nodes[n] for n in (f"{name}/intermediate/dense/MatMul", f"{name}/output/dense/MatMul",
                                         f"{name}/intermediate/dense/MatMul_output_0/outliers/down/Mul")]
        return nodes, [self.tables[n.input[1]] for n in nodes]

    def test_the_graph_computes_what_it_did(self):
        out = self.whole.graph.output[0].name
        for texts in self.frames, feeds(*frames(8, 2), relative=True):
            [want], [got] = run(self.whole, [out], texts), run(self.split, [out], texts)
            self.assertLess(np.abs(want - got).max() / np.abs(want).max(), 1e-5)

    def test_only_the_dense_layers_read_a_state_turned_down(self):
        self.assertEqual(len(self.turned), 4)
        for state, layers in self.states.items():
            mul = self.nodes[f"{layers[0]}/MatMul_output_0/outliers/down/Mul"]
            self.assertIn(mul.name, self.turned)
            # Without an activation the compiler takes the Mul out again. This
            # one does nothing.
            [kept] = self.readers(mul.output[0])
            self.assertEqual((kept.op_type, [(a.name, a.f) for a in kept.attribute]), ("LeakyRelu", [("alpha", 1)]))
            self.assertEqual([n.name for n in self.readers(kept.output[0])], [f"{name}/MatMul" for name in layers])
            # And the Mul reads the state at 16 bits. The state itself goes to
            # the residual add and to a block's path as it was.
            self.assertIn(mul.name, self.wide)
            self.assertEqual(mul.input[0], state)
            self.assertEqual(sorted(n.op_type for n in self.readers(state)), ["Add", "MatMul", "Mul"] if len(layers) == 1 else ["Add", "Mul"])
            factors = self.tables[mul.input[1]]
            self.assertLess(factors[self.LOUD], 0.3)
            self.assertLessEqual(factors.max(), 1)
            self.assertGreater(np.median(factors), 0.9)
            # The weights take it back. test_the_neurons_... has a block's.
            for name in layers if len(layers) > 1 else ():
                np.testing.assert_allclose(self.tables[self.nodes[f"{name}/MatMul"].input[1]] * factors[:, None], self.tables[f"{name}.weight"], rtol=1e-6)

    def test_the_neurons_with_the_largest_weights_are_split_off_as_well(self):
        for layer in range(2):
            _, [table, second, factors] = self.block(layer)
            weights = self.tables[f"/encoder/layer.{layer}/intermediate/dense.weight"] / factors[:, None]
            loud = (np.abs(table).max(axis=0) == 0).nonzero()[0].tolist()
            [path] = [t for n, t in self.tables.items() if n.startswith(f"/encoder/layer.{layer}/intermediate/") and t.shape == (HIDDEN, 4)]
            np.testing.assert_allclose(path / factors[:, None], weights[:, loud], rtol=1e-6)
            self.assertEqual(len(loud), 4)
            self.assertTrue(set(NEURONS) <= set(loud))
            # What is left has smaller weights than the two that went for theirs.
            large = [np.abs(weights[:, i]).max() for i in loud if i not in NEURONS]
            self.assertLessEqual(np.abs(table).max(), min(large))
            quiet = np.setdiff1d(np.arange(INNER), loud)
            np.testing.assert_allclose(table[:, quiet], weights[:, quiet], rtol=1e-6)
            self.assertEqual((np.abs(second).max(axis=1) == 0).nonzero()[0].tolist(), loud)

    def lost(self, graph, layers):
        """What 8 bits cost these dense layers of a graph, all together, each
        against what it tells the tokens apart with."""
        tables, lost = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in graph.graph.initializer}, 0
        for name in layers:
            [node] = [n for n in graph.graph.node if n.name == f"{name}/MatMul"]
            [state] = run(graph, [node.input[0]], self.frames)
            sums = state @ tables[node.input[1]]
            lost += ((kept_at_8_bits(state, tables[node.input[1]]) - sums) ** 2).sum() / ((sums - sums.mean(axis=(0, 1))) ** 2).sum()
        return np.sqrt(lost)

    def test_the_dense_layers_lose_less_to_8_bits(self):
        # Against the same graph with only the loudest neurons split off.
        plain, _, _ = self.cut(neurons=4)
        for layers in self.states.values():
            self.assertLess(self.lost(self.split, layers) * 1.5, self.lost(plain, layers), layers)

    def test_an_attentions_layer_that_would_still_lose_too_much_reads_the_state_at_16_bits(self):
        attentions = {state: layers for state, layers in self.states.items() if len(layers) > 1}
        lost = {}
        for state, layers in attentions.items():
            ranges = outliers.channel_ranges(self.whole, [state, *(f"{name}/MatMul_output_0" for name in layers)], self.frames)
            for name in layers:
                _, _, mean, square = ranges[f"{name}/MatMul_output_0"]
                lost[name] = np.sqrt(outliers.turned_down(ranges[state], [(self.tables[f"{name}.weight"], 1 / (square - mean**2).sum())])[1])
        self.assertLess(max(lost.values()), outliers.MOST_LOST)
        *_, second, worst = sorted(lost, key=lost.get)
        self.assertLess(lost[second], lost[worst] * 0.99)
        for most, exact in (lost[worst] * 0.999, [worst]), (0, list(lost)):
            with mock.patch.object(outliers, "MOST_LOST", most):
                graph, wide, turned = self.cut(neurons=2, down=True)
            for state, layers in attentions.items():
                read = [n.name for n in self.readers(state, graph) if n.op_type == "MatMul"]
                self.assertEqual(read, [f"{name}/MatMul" for name in layers if name in exact])
                self.assertEqual([f"{name}/MatMul" for name in layers if f"{name}/MatMul" in wide], read)
                down = [n for n in self.readers(state, graph) if n.op_type == "Mul"]
                self.assertEqual(len(down), not set(layers) <= set(exact))
                self.assertLessEqual({n.name for n in down}, set(turned))
            for name in exact:
                [node] = [n for n in graph.graph.node if n.name == f"{name}/MatMul"]
                self.assertEqual(node.input[1], f"{name}.weight")
            self.assertEqual(len(turned), 4 if exact == [worst] else 2)
            out = self.whole.graph.output[0].name
            [want], [got] = run(self.whole, [out], self.frames), run(graph, [out], self.frames)
            self.assertLess(np.abs(want - got).max() / np.abs(want).max(), 1e-5)

    def test_a_layer_at_16_bits_reads_the_state_without_its_average(self):
        # With no such layer nothing changes, and without centred nothing does.
        self.assertEqual(self.cut(neurons=2, down=True, centred=True)[0], self.split)
        with mock.patch.object(outliers, "MOST_LOST", 0):
            plain, *_ = self.cut(neurons=2, down=True)
            graph, wide, turned = self.cut(neurons=2, down=True, centred=True)
        tables = {t.name: numpy_helper.to_array(t) for t in graph.graph.initializer}
        self.assertFalse([n.name for n in plain.graph.node if "centred" in n.name])
        changed = []
        for state, layers in self.states.items():
            [values] = run(self.whole, [state], self.frames)
            for name in layers if len(layers) > 1 else ():
                [node] = [n for n in graph.graph.node if n.name == f"{name}/MatMul"]
                self.assertEqual(node.input[1], f"{name}.weight")
                add, kept = [n for n in graph.graph.node if n.name.startswith(f"{name}/MatMul_output_0/outliers/centred/")]
                changed.append(add.name)
                self.assertEqual((add.op_type, add.input[0], kept.op_type, [(a.name, a.f) for a in kept.attribute]), ("Add", state, "LeakyRelu", [("alpha", 1)]))
                self.assertEqual((kept.input[0], node.input[0]), (add.output[0], kept.output[0]))
                np.testing.assert_allclose(tables[add.input[1]], -values.mean(axis=(0, 1)), rtol=1e-5, atol=1e-6)
                # Its constant is the average of what it computes.
                [behind] = [n for n in graph.graph.node if node.output[0] in n.input]
                [whole] = run(self.whole, behind.output, self.frames)
                np.testing.assert_allclose(tables[behind.input[0]], whole.mean(axis=(0, 1)), atol=1e-4)
        self.assertEqual(changed, [n for n in turned if "centred" in n])
        self.assertLessEqual(set(changed), set(wide))
        layers, makers = parsed(graph.graph)
        states = outliers.plain_states_line(layers, turned)
        for n in graph.graph.node:
            if n.name in changed:
                self.assertIn(makers[n.output[0]], states)
        out = self.whole.graph.output[0].name
        for texts in self.frames, feeds(*frames(8, 2), relative=True):
            [want], [got] = run(self.whole, [out], texts), run(graph, [out], texts)
            self.assertLess(np.abs(want - got).max() / np.abs(want).max(), 1e-5)

    def test_the_compiler_leaves_the_states_turned_down_as_they_are(self):
        # It wants the layers that make them: those of the Muls.
        layers, makers = parsed(self.split.graph)
        muls = [makers[n.output[0]] for n in self.split.graph.node if n.name in self.turned]
        self.assertEqual(len(muls), 4)
        self.assertEqual(outliers.plain_states_line(layers, self.turned),
                         f"pre_quantization_optimization(equalization, layers=[{', '.join(muls)}], policy=disabled)")
        # A Mul the compiler worked into the tables behind it.
        layers[f"encoder/{muls[1]}"]["type"] = "conv"
        with self.assertRaises(SystemExit) as refused:
            outliers.plain_states_line(layers, self.turned)
        self.assertIn("kept 3 of the 4 layers", str(refused.exception))
        with self.assertRaises(SystemExit):
            outliers.plain_states_line(layers, [])

    def test_twice_as_many_neurons_are_needed(self):
        with self.assertRaises(SystemExit):
            outliers.split(Encoder(relative=True).model(), self.frames, neurons=INNER // 2, down=True)

    def test_the_ranges_are_those_of_all_frames(self):
        state = "/encoder/layer.0/attention/output/LayerNorm_output_0"
        [x] = run(self.whole, [state], self.frames)
        x = x.reshape(-1, HIDDEN).astype(np.float64)
        [ranges] = outliers.channel_ranges(self.whole, [state], self.frames).values()
        for got, want in zip(ranges, (x.min(axis=0), x.max(axis=0), x.mean(axis=0), (x**2).mean(axis=0)), strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


class TurnedDown(unittest.TestCase):
    """outliers.turned_down, of a state with one loud channel."""

    LOUD = 5

    def setUp(self):
        rng = np.random.default_rng(3)
        self.state, self.tables = rng.normal(0, 1, (4096, HIDDEN)), rng.normal(0, 1, (3, HIDDEN, INNER))

    def ranges(self):
        x = self.state
        return x.min(axis=0), x.max(axis=0), x.mean(axis=0), (x**2).mean(axis=0)

    def test_a_rare_loud_value_of_either_sign_is_turned_down(self):
        # It costs the other channels their precision, and its own weights,
        # as large as any, are the only ones to grow. So not all the way.
        for side in range(2):
            ranges = -np.ones(HIDDEN), np.ones(HIDDEN), np.zeros(HIDDEN), np.ones(HIDDEN)
            ranges[side][self.LOUD] *= 100
            down, _ = outliers.turned_down(ranges, [(np.ones((HIDDEN, INNER)), np.ones(INNER))])
            self.assertEqual(np.delete(down, self.LOUD).tolist(), [1] * (HIDDEN - 1))
            self.assertTrue(5 < down[self.LOUD] < 10, down[self.LOUD])

    def test_a_state_without_a_loud_channel_stays_as_it_is(self):
        down, _ = outliers.turned_down((-np.ones(HIDDEN), np.ones(HIDDEN), np.zeros(HIDDEN), np.ones(HIDDEN)), [(np.eye(HIDDEN), np.ones(HIDDEN))])
        self.assertEqual(down.tolist(), [1] * HIDDEN)

    def test_the_error_to_expect_is_the_one_8_bits_make(self):
        # The outputs with the largest weights, so the largest errors, count most.
        self.state[:, self.LOUD] *= 30
        counts = np.arange(INNER) ** 2
        tables = self.tables * np.arange(INNER) / INNER
        down, lost = outliers.turned_down(self.ranges(), [(table, counts) for table in tables])
        self.assertGreater(down[self.LOUD], 5)
        made = sum((((kept_at_8_bits(self.state / down, table * down[:, None]) - self.state @ table) ** 2) * counts).sum(axis=1).mean() for table in tables)
        self.assertAlmostEqual(lost / made, 1, delta=0.2)

    def test_a_layer_whose_errors_count_more_has_more_say(self):
        # The first table reads hardly anything of the loud channel, so its
        # weights stay small however far that is turned down.
        self.state[:, self.LOUD] *= 30
        little, much, _ = self.tables
        little[self.LOUD] /= 100
        down = lambda *readers: outliers.turned_down(self.ranges(), readers)[0][self.LOUD]
        self.assertGreater(down((little, 1)), down((much, 1)) * 1.5)
        self.assertEqual(down((little, 1), (much, 0)), down((little, 1)))
        self.assertEqual(down((little, 0), (much, 1)), down((much, 1)))
        self.assertTrue(down((much, 1)) < down((little, 1), (much, 0.1)) < down((little, 1)))

    def test_a_blocks_errors_count_by_its_second_table(self):
        self.assertEqual(outliers.behind(np.array([[3, 4], [0, 1]], np.float32)).tolist(), [25, 1])


if __name__ == "__main__":
    unittest.main()
