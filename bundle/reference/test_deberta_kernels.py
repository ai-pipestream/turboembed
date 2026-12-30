"""CPU regressions for the rebuilt attention and GELU, on a small encoder with the sealed layout."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from . import deberta_stream
from .deberta_f16 import half_precision
from .deberta_kernels import (BOUND, SPREAD, exact_score_scale, exp_softmax, export, rebuild_kernels,
                              sigmoid_gelu)
from .deberta_rows import digest, frame, precise_layers
from .deberta_stages import finite_mask

SEQ, HEADS, WIDTH = 6, 2, 4
HIDDEN = HEADS * WIDTH
# 1 / sqrt(3 * width). The sealed width of 64 gives this value over 4, so F16 rounds both the same way.
SCALE = np.float32(1 / math.sqrt(3 * WIDTH))
F32 = {"INFERENCE_PRECISION_HINT": "f32"}
LOWEST = np.array(np.finfo(np.float32).min, np.float32)


class Tables:
    """Seeded constants for the layers of a fixture."""

    def __init__(self, seed=11):
        self.rng = np.random.default_rng(seed)

    def __call__(self, *shape):
        return ops.constant((0.5 * self.rng.standard_normal(shape)).astype(np.float32))

    def dense(self, value, name, width=HIDDEN):
        product = ops.matmul(value, self(width, value.shape[2]), False, True, name=name + "/MatMul")
        return ops.add(self(1, 1, width), product, name=name + "/Add")


def self_attention(table, hidden, mask, prefix, damage=None):
    """Disentangled attention as the sealed export lays it out. Returns the context of each head."""
    seq = hidden.shape[1]

    def heads(value, name):
        split = ops.transpose(ops.reshape(value, [1, seq, HEADS, WIDTH], False), [0, 2, 1, 3])
        return ops.reshape(split, [HEADS, seq, WIDTH], False, name=name)

    def scale(value, name, factor=SCALE):
        return ops.multiply(value, ops.constant(np.full((1, 1, 1), factor, np.float32)), name=name)

    def position(value, name):
        # A bank of 2 * seq - 1 distances, cut to the seq columns a row sees.
        wide = ops.matmul(value, table(HEADS, 2 * seq - 1, WIDTH), False, True, name=name)
        return ops.slice(wide, [0], [seq], [1], [2])

    live = ops.convert(mask, np.float32)
    pair = ops.multiply(ops.reshape(live, [1, 1, 1, seq], False), ops.reshape(live, [1, 1, seq, 1], False))
    seen = ops.convert(pair, "boolean")
    hide = ops.logical_xor(seen, ops.constant(True)) if damage == "mask" else ops.logical_not(seen)
    query, key, value = (heads(table.dense(hidden, prefix + part), prefix + part + "/heads")
                         for part in ("query", "key", "value"))
    content = ops.matmul(query, scale(ops.transpose(key, [0, 2, 1]), prefix + "key/scale"), False, False,
                         name=prefix + "content")
    c2p = scale(position(query, prefix + "c2p"), prefix + "c2p/scale", SCALE * (2 if damage == "scale" else 1))
    p2c = scale(ops.transpose(position(query if damage == "keys" else key, prefix + "p2c"), [0, 2, 1]),
                prefix + "p2c/scale")
    scores = content if damage == "terms" else ops.add(content, ops.add(c2p, p2c))
    fill = ops.constant(np.array(-1e4, np.float32) if damage == "fill" else LOWEST)
    weights = ops.softmax(ops.select(hide, fill, ops.reshape(scores, [1, HEADS, seq, seq], False)), -1,
                          name=prefix + "softmax")
    if damage == "weights":
        weights = ops.add(weights, weights)
    return ops.matmul(ops.reshape(weights, [HEADS, seq, seq], False), value, False, False, name=prefix + "context")


def encoder(layers=1, *, damage=None):
    """Embeddings, then post-norm blocks of that attention and a GELU feed-forward."""
    table = Tables()

    def norm(value, name):
        scaled = ops.multiply(ops.mvn(value, ops.constant(np.array([-1], np.int64)), True, 1e-7, "inside_sqrt",
                                      name=name + "/mvn"), table(HIDDEN), name=name + "/gain")
        return ops.add(scaled, table(HIDDEN), name=name + "/bias")

    ids = ops.parameter([1, SEQ], np.int32, name="input_ids")
    mask = ops.parameter([1, SEQ], np.int32, name="attention_mask")
    hidden = norm(ops.gather(table(11, HIDDEN), ids, ops.constant(np.int64(0))), "embeddings")
    hidden = ops.multiply(hidden, ops.unsqueeze(ops.convert(mask, np.float32), np.array([2], np.int64)),
                          name="embeddings/mask")
    for layer in range(layers):
        prefix = f"layer.{layer}/"
        context = self_attention(table, hidden, mask, prefix, damage)
        merged = ops.transpose(ops.reshape(context, [1, HEADS, SEQ, WIDTH], False), [0, 2, 1, 3])
        attention = table.dense(ops.reshape(merged, [1, SEQ, HIDDEN], False), prefix + "attention")
        hidden = norm(ops.add(attention, hidden, name=prefix + "attention/residual"), prefix + "attention/norm")
        before = table.dense(hidden, prefix + "inner", 2 * HIDDEN)
        inner = ops.gelu(before, "erf", name=prefix + "gelu")
        if damage == "gelu":
            inner = ops.add(inner, inner)
        branch = table.dense(inner, prefix + "output")
        if damage == "dense":
            branch = ops.add(branch, ops.reduce_mean(before, ops.constant(np.array([2], np.int64)), True))
        hidden = norm(ops.add(branch, hidden, name=prefix + "output/residual"), prefix + "output/norm")
    last = ops.convert(hidden, "f16")
    last.output(0).tensor.set_names({"last_hidden_state"})
    return ov.Model([last], [ids, mask])


def scored(seq):
    """That attention alone, reading its hidden states, with its scores as a second output."""
    hidden = ops.parameter([1, seq, HIDDEN], np.float32, name="hidden")
    mask = ops.parameter([1, seq], np.int32, name="attention_mask")
    context = self_attention(Tables(), hidden, mask, "")
    select = context.input_value(0).get_node().input_value(0).get_node().input_value(0).get_node()
    return ov.Model([context, select.input_value(2).get_node()], [hidden, mask])


def rows(graph, lengths=(2, SEQ), device=F32):
    compiled = ov.Core().compile_model(graph, "CPU", device)
    return [compiled(frame(np.arange(1, n + 1, dtype=np.int32), SEQ))[0] for n in lengths]


def kinds(graph):
    found = [node.get_type_name() for node in graph.get_ordered_ops()]
    return {kind: found.count(kind) for kind in ("Softmax", "Gelu", "LogicalNot", "Exp", "Sigmoid")}


def attention(row=256):
    """One masked attention of two queries over `row` keys, and a context of one value per key."""
    scores = ops.parameter([1, 1, 2, row], np.float32, name="scores")
    mask = ops.parameter([1, 1, 1, row], np.int32, name="mask")
    values = ops.parameter([row, 1], np.float32, name="values")
    hide = ops.logical_not(ops.convert(mask, "boolean"))
    weights = ops.softmax(ops.select(hide, ops.constant(LOWEST), scores), -1, name="softmax")
    context = ops.matmul(ops.reshape(weights, [2, row], False), values, False, False, name="context")
    return ov.Model([context], [scores, mask, values])


def feed_forward(count):
    """A GELU between two dense layers of one unit each: weights of one, no bias."""
    x = ops.parameter([1, count, 1], np.float32, name="x")
    one = np.ones((1, 1), np.float32)
    before = ops.add(ops.constant(np.zeros((1, 1, 1), np.float32)), ops.matmul(x, ops.constant(one), False, True))
    after = ops.matmul(ops.gelu(before, "erf", name="gelu"), ops.constant(one), False, True)
    return ov.Model([after], [x])


def sealed(root, layers=1):
    """A sealed export of that encoder under `root`, with two reference cases, and its receipt."""
    source = root / "source"
    source.mkdir()
    graph = encoder(layers)
    ov.serialize(graph, str(source / "model.xml"))
    lengths = (2, SEQ)
    expected = [row[0, :n].astype(np.float32) for row, n in zip(rows(graph, lengths), lengths, strict=True)]
    np.savez(source / "cases.npz", ids=np.concatenate([np.arange(1, n + 1, dtype=np.int32) for n in lengths]),
             expected=np.concatenate(expected))
    receipt = {
        "device": "CPU", "model": "test", "manifest_sha256": "0" * 64, "fixed_batch": 1, "fixed_seq": SEQ,
        "xml_sha256": digest(source / "model.xml"), "bin_sha256": digest(source / "model.bin"),
        "cases_sha256": digest(source / "cases.npz"),
        "cases": [{"length": n, "min_cosine": 1, "max_abs": 0} for n in lengths],
    }
    (source / "cpu.json").write_text(json.dumps(receipt), encoding="utf-8")
    return source, receipt


class KernelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_the_rebuilt_encoder_keeps_its_rows(self):
        for layers in (1, 2):
            with self.subTest(layers=layers):
                parent = encoder(layers)
                graph, found = rebuild_kernels(parent)
                self.assertEqual(found, layers)
                self.assertEqual(kinds(graph), {"Softmax": 0, "Gelu": 0, "LogicalNot": 0, "Exp": layers,
                                                "Sigmoid": layers})
                self.assertEqual(kinds(parent), {"Softmax": layers, "Gelu": layers, "LogicalNot": layers,
                                                 "Exp": 0, "Sigmoid": 0})
                names = [node.friendly_name for node in graph.get_ordered_ops()]
                self.assertEqual(len(set(names)), len(names), "a mark is matched by layer name")
                # Padded queries included: a fully masked row is uniform before and after.
                for original, candidate in zip(rows(parent), rows(graph), strict=True):
                    self.assertEqual(candidate.dtype, np.float16)
                    self.assertTrue(np.isfinite(candidate).all())
                    np.testing.assert_allclose(candidate.astype(np.float32), original.astype(np.float32),
                                               rtol=0, atol=2e-3)

    def test_a_thin_row_keeps_its_weight_on_the_emulated_device(self):
        # One key at 0 and 255 keys at -10: each of those has weight 4.5e-5,
        # below the smallest normal F16, and together they hold 1.1% of the row.
        scores = np.full((1, 1, 2, 256), -10, np.float32)
        scores[..., 0] = 0
        values = np.ones((256, 1), np.float32)
        values[0] = 0
        every = np.ones((1, 1, 1, 256), np.int32)
        half = (np.arange(256) < 128).astype(np.int32).reshape(1, 1, 1, 256)
        none = np.zeros((1, 1, 1, 256), np.int32)

        def run(graph, mask):
            return ov.Core().compile_model(graph, "CPU", F32)([scores, mask, values])[0].reshape(-1)

        def exact(mask):
            weights = np.exp(scores.astype(np.float64).reshape(2, 256)) * mask.reshape(1, 256)
            return (weights / weights.sum(axis=1, keepdims=True) @ values.astype(np.float64)).reshape(-1)

        parent = attention()
        graph = parent.clone()
        self.assertEqual(exp_softmax(graph), 1)
        self.assertEqual(kinds(graph)["Softmax"], 0)
        self.assertEqual(kinds(parent)["Softmax"], 1)
        for mask in (every, half):
            with self.subTest(kept=int(mask.sum())):
                self.assertGreater(exact(mask).min(), 5e-3)
                np.testing.assert_allclose(run(parent, mask), exact(mask), rtol=1e-5)
                np.testing.assert_allclose(run(graph, mask), exact(mask), rtol=1e-5)
                # The device's softmax hands every thin weight on as zero. The rebuilt one keeps the row.
                np.testing.assert_array_equal(run(half_precision(finite_mask(parent)), mask), [0, 0])
                np.testing.assert_allclose(run(half_precision(graph), mask), exact(mask), rtol=2e-3)
        # A padded query sees no key at all, and must still give finite, uniform weights.
        for candidate in (graph, half_precision(graph)):
            np.testing.assert_allclose(run(candidate, none), [255 / 256] * 2, rtol=2e-3)

    def test_a_rebuilt_attention_carries_its_finite_mask(self):
        graph = attention(8)
        exp_softmax(graph)
        fills = [node for node in graph.get_ordered_ops() if node.friendly_name == "softmax/fill"]
        self.assertEqual([fill.data.item() for fill in fills], [np.finfo(np.float16).min])
        # The probe and the stream export ask for a finite mask: there is nothing left to change.
        again = finite_mask(graph)
        self.assertEqual([node.get_type_name() for node in again.get_ordered_ops()],
                         [node.get_type_name() for node in graph.get_ordered_ops()])
        # Any other fill is refused: the F32 minimum is not an F16 value.
        select = next(node for node in graph.get_ordered_ops() if node.get_type_name() == "Select")
        select.input(2).replace_source_output(ops.constant(LOWEST).output(0))
        with self.assertRaisesRegex(ValueError, "unexpected attention mask constant"):
            finite_mask(graph)
        # An exp that reads no masked scores is not an attention this knows.
        x = ops.parameter([1, 2], np.float32, name="x")
        with self.assertRaisesRegex(ValueError, "expected masked attention"):
            finite_mask(ov.Model([ops.exp(x)], [x]))

    def test_the_sigmoid_gelu_follows_the_exact_one(self):
        x = np.arange(-4000, 4001, dtype=np.float32).reshape(1, -1, 1) / 100
        parent = feed_forward(x.shape[1])
        graph = parent.clone()
        self.assertEqual(sigmoid_gelu(graph), 1)
        self.assertEqual(kinds(graph), {"Softmax": 0, "Gelu": 0, "LogicalNot": 0, "Exp": 0, "Sigmoid": 1})
        wide = x.astype(np.float64).reshape(-1)
        exact = wide * 0.5 * (1 + np.array([math.erf(value / math.sqrt(2)) for value in wide]))
        original, rebuilt = (ov.Core().compile_model(g, "CPU", F32)([x])[0].reshape(-1) for g in (parent, graph))
        self.assertLess(np.abs(original - exact).max(), 1e-5)
        near = np.abs(wide) <= BOUND
        self.assertLess(np.abs(rebuilt - exact)[near].max(), 3e-5)
        # Past the bound the polynomial would turn over. Held, the gate stays shut or open.
        self.assertLess(np.abs(rebuilt - exact)[~near].max(), 1e-5)

    def test_the_score_scale_is_not_rounded_on_the_emulated_device(self):
        parent = scored(64)
        graph = parent.clone()
        self.assertEqual(exact_score_scale(graph), 1)
        feed = {"hidden": np.random.default_rng(3).standard_normal((1, 64, HIDDEN)).astype(np.float32),
                "attention_mask": np.ones((1, 64), np.int32)}

        def scores(candidate):
            return ov.Core().compile_model(candidate, "CPU", F32)(feed)[1].astype(np.float64).reshape(-1)

        def scales(candidate):
            return sorted({node.data.item() for node in candidate.get_ordered_ops()
                           if node.get_type_name() == "Constant" and node.data.shape == (1, 1, 1)})

        # F16 has 0.28857 for 0.28868, so the device multiplies every score by 3.5e-4 too little.
        rounded = float(SCALE.astype(np.float16))
        self.assertAlmostEqual(rounded / float(SCALE) - 1, -3.5e-4, delta=1e-5)
        self.assertEqual((scales(parent), scales(half_precision(parent))), ([float(SCALE)], [rounded]))
        self.assertEqual((scales(graph), scales(half_precision(graph))), ([0.25], [0.25]))
        exact = scores(parent)
        np.testing.assert_allclose(scores(graph), exact, rtol=1e-5, atol=1e-5)
        slopes = [float(emulated @ exact / (exact @ exact)) - 1
                  for emulated in (scores(half_precision(parent)), scores(half_precision(graph)))]
        # What is left is rounding that differs from weight to weight.
        self.assertLess(slopes[0], -2.5e-4)
        self.assertLess(abs(slopes[1]), 1e-4)
        # Two layers fewer: the position scores are scaled in their tables.
        multiplies = [sum(node.get_type_name() == "Multiply" for node in g.get_ordered_ops())
                      for g in (parent, graph)]
        self.assertEqual(multiplies[0] - multiplies[1], 2)

    def test_an_unexpected_encoder_is_refused(self):
        for damage in ("mask", "scale", "keys", "terms", "fill", "weights", "gelu", "dense"):
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                rebuild_kernels(encoder(damage=damage))
        dynamic = encoder()
        dynamic.reshape({"input_ids": [1, -1], "attention_mask": [1, -1]})
        with self.assertRaisesRegex(ValueError, "static"):
            rebuild_kernels(dynamic)
        taken = encoder()
        next(node for node in taken.get_ordered_ops() if node.get_type_name() == "Gather").set_friendly_name(
            "layer.0/gelu/gate")
        with self.assertRaisesRegex(ValueError, "name"):
            rebuild_kernels(taken)
        # Nothing to rebuild is not an export either.
        x = ops.parameter([1, 2], np.float32, name="x")
        with self.assertRaisesRegex(ValueError, "each encoder layer"):
            rebuild_kernels(ov.Model([ops.relu(x)], [x]))

    def test_export_writes_the_rebuilt_ir_for_the_stream_export(self):
        source, parent = sealed(self.root, 2)
        sha = digest(source / "cpu.json")
        out = self.root / "kernels"
        receipt = export(source, out, sha)
        self.assertEqual(json.loads((out / "cpu.json").read_bytes()), receipt)
        self.assertEqual(receipt["rebuilt_layers"], 2)
        self.assertEqual(receipt["kernels"]["softmax"], [4.0, SPREAD])
        self.assertEqual((receipt["parent_cpu_sha256"], receipt["parent_xml_sha256"], receipt["parent_bin_sha256"]),
                         (sha, parent["xml_sha256"], parent["bin_sha256"]))
        self.assertEqual((receipt["cases_sha256"], digest(out / "cases.npz")), (parent["cases_sha256"],) * 2)
        self.assertEqual((receipt["xml_sha256"], receipt["bin_sha256"]),
                         (digest(out / "model.xml"), digest(out / "model.bin")))
        self.assertEqual([row["length"] for row in receipt["cases"]], [2, SEQ])
        saved = ov.Core().read_model(str(out / "model.xml"))
        self.assertEqual(kinds(saved), {"Softmax": 0, "Gelu": 0, "LogicalNot": 0, "Exp": 2, "Sigmoid": 2})
        self.assertEqual(precise_layers(saved), [])
        del saved
        with self.assertRaises(FileExistsError):
            export(source, out, sha)
        with self.assertRaisesRegex(ValueError, "each encoder layer"):
            export(out, self.root / "again", digest(out / "cpu.json"))
        # The stream export takes it from here, and the emulated device keeps its rows.
        stream = self.root / "stream"
        marked = deberta_stream.export(out, stream, digest(out / "cpu.json"))
        self.assertEqual(marked["parent_xml_sha256"], receipt["xml_sha256"])
        self.assertEqual(marked["precise_layers"], 24)
        self.assertTrue(all(row["failed_limits"] == [] for row in marked["f16_cases"]))
        with self.assertRaisesRegex(ValueError, "already marks"):
            export(stream, self.root / "again", digest(stream / "cpu.json"))
        self.assertFalse((self.root / "again").exists())


if __name__ == "__main__":
    unittest.main()
