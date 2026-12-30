"""CPU regressions for the F32 residual stream export, on a small encoder with the sealed layout."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from .deberta_f16 import half_precision
from .deberta_rows import digest, frame, precise_layers
from .deberta_stages import finite_mask
from .deberta_stream import (LEGACY, MARK, export, find_stream, lift_stream, mark_layers, marked_layers, save_marked,
                             unit_rows)

SEQ, HIDDEN = 4, 8
F32 = {"INFERENCE_PRECISION_HINT": "f32"}


def encoder(layers=1, *, damage=None):
    """Embedding, layer norm and mask, then post-norm blocks of masked attention and feed-forward."""
    rng = np.random.default_rng(7)

    real = np.float16 if damage == "half" else np.float32

    def table(*shape):
        return ops.constant((0.5 * rng.standard_normal(shape)).astype(real))

    def norm(value, name):
        axes = np.array([1 if damage == "axis" else -1], np.int64)
        mode = "outside_sqrt" if damage == "eps" else "inside_sqrt"
        scaled = ops.multiply(ops.mvn(value, ops.constant(axes), True, 1e-7, mode, name=name + "/mvn"),
                              value if damage == "gain" else table(HIDDEN), name=name + "/gain")
        return ops.add(scaled, table(HIDDEN), name=name + "/bias")

    def dense(value, name, width=HIDDEN):
        product = ops.matmul(value, table(width, value.shape[2]), False, True, name=name + "/MatMul")
        return ops.add(product, table(width), name=name + "/Add")

    ids = ops.parameter([1, SEQ], np.int32, name="input_ids")
    mask = ops.parameter([1, SEQ], np.int32, name="attention_mask")
    live = ops.convert(mask, real)
    hidden = norm(ops.gather(table(11, HIDDEN), ids, ops.constant(np.int64(0))), "embeddings")
    if damage != "mask":
        hidden = ops.multiply(hidden, ops.unsqueeze(live, np.array([2], np.int64)), name="embeddings/mask")
    padded = ops.unsqueeze(ops.logical_not(ops.convert(mask, "boolean")), np.array([1], np.int64))
    for layer in range(layers):
        prefix = f"layer.{layer}/"
        scores = ops.matmul(dense(hidden, prefix + "query"), dense(hidden, prefix + "key"), False, True)
        lowest = ops.constant(np.array(np.finfo(real).min, real))
        weights = ops.softmax(ops.select(padded, lowest, scores), -1)
        context = ops.matmul(weights, dense(hidden, prefix + "value"), False, False)
        attention = dense(context, prefix + "attention")
        skip = table(1, SEQ, HIDDEN) if damage == "residual" else hidden
        hidden = norm(ops.add(attention, skip, name=prefix + "attention/residual"), prefix + "attention/norm")
        inner = ops.gelu(dense(hidden, prefix + "inner", 2 * HIDDEN), "erf")
        hidden = norm(ops.add(dense(inner, prefix + "output"), hidden, name=prefix + "output/residual"),
                      prefix + "output/norm")
    last = ops.convert(hidden, "f16")
    last.output(0).tensor.set_names({"last_hidden_state"})
    return ov.Model([last], [ids, mask])


def rows(graph, lengths=(2, SEQ)):
    compiled = ov.Core().compile_model(graph, "CPU", F32)
    return [compiled(frame(np.arange(1, n + 1, dtype=np.int32), SEQ))[0] for n in lengths]


class StreamTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_the_stream_runs_at_rank_four_with_the_same_rows(self):
        for layers in (1, 2):
            with self.subTest(layers=layers):
                parent = encoder(layers)
                graph, names = lift_stream(parent, layers)
                # Per block: two residual adds with their branch's bias, two norms of three layers.
                self.assertEqual(len(names), 4 + 10 * layers)
                self.assertEqual(len(set(names)), len(names))
                stream = [node for node in graph.get_ordered_ops() if node.friendly_name in set(names)]
                self.assertEqual(len(stream), len(names))
                for node in stream:
                    self.assertEqual(list(node.output(0).shape), [1, SEQ, *unit_rows(HIDDEN)], node.friendly_name)
                    # The stream is F32 at every step, constants included.
                    self.assertEqual(node.output(0).element_type, ov.Type.f32, node.friendly_name)
                    for value in node.input_values():
                        self.assertEqual(value.element_type, ov.Type.f32, node.friendly_name)
                        producer = value.get_node()
                        if producer.get_type_name() != "Constant" and producer.friendly_name not in names:
                            # The stream is entered once, and never left and entered again.
                            self.assertEqual(producer.get_type_name(), "Reshape")
                            self.assertNotIn(producer.input_value(0).get_node().friendly_name, names)
                    for port in node.output(0).get_target_inputs():
                        if port.get_node().friendly_name not in names:
                            self.assertEqual(port.get_node().friendly_name, node.friendly_name + "/rank3")
                every = [node.friendly_name for node in graph.get_ordered_ops()]
                self.assertEqual(len(set(every)), len(every), "a mark is matched by layer name")
                norms = [node for node in graph.get_ordered_ops() if node.get_type_name() == "MVN"]
                self.assertEqual({node.get_type_info().version_id for node in norms}, {"opset2"})
                self.assertEqual(len(norms), 2 * layers + 1)
                # The parent is untouched, and both give the same F16 rows.
                self.assertEqual(len(find_stream(parent, layers)), len(names))
                for original, candidate in zip(rows(parent), rows(graph), strict=True):
                    self.assertEqual(candidate.dtype, np.float16)
                    # One F16 step: the two MVN versions may differ in the last F32 bit.
                    np.testing.assert_allclose(candidate.astype(np.float32), original.astype(np.float32),
                                               rtol=2.0 ** -10, atol=1e-6)

    def test_no_stream_layer_ends_in_an_axis_of_one(self):
        # The driver's compiler adds F32 values one by one over such an axis.
        self.assertEqual([unit_rows(hidden) for hidden in (768, 1024, 384, 100, 8)],
                         [(3, 256), (4, 256), (2, 192), (1, 100), (1, 8)])
        with self.assertRaisesRegex(ValueError, "257 hidden units"):
            unit_rows(257)
        graph, names = lift_stream(encoder(), 1)
        for node in graph.get_ordered_ops():
            if node.friendly_name in names:
                self.assertEqual(node.output(0).shape[-1], HIDDEN, node.friendly_name)

    def test_an_unexpected_stream_is_refused(self):
        for damage in ("axis", "eps", "gain", "mask", "residual", "half"):
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                lift_stream(encoder(damage=damage), 1)
        # A new layer may not take a name the graph already uses: an entry, an exit, a lifted constant.
        for suffix in ("embeddings/mask/rank4_1", "embeddings/mask/rank3", None):
            taken = encoder()
            layers = {node.friendly_name: node for node in taken.get_ordered_ops()}
            if suffix is None:
                # Constants are named by the build, so read this graph's own gain.
                suffix = next(value.get_node().friendly_name for value in layers["embeddings/gain"].input_values()
                              if value.get_node().get_type_name() == "Constant") + "/rank4"
            next(node for node in layers.values() if node.get_type_name() == "Gather").set_friendly_name(suffix)
            with self.subTest(taken=suffix), self.assertRaisesRegex(ValueError, f"{suffix} is taken"):
                lift_stream(taken, 1)
        for layers in (0, 2):
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                lift_stream(encoder(1), layers)

    def test_marks_are_written_read_back_and_survive_a_copy(self):
        graph, names = lift_stream(encoder(), 1)
        xml = self.root / "model.xml"
        loaded = save_marked(ov.Core(), graph, names, xml)
        self.assertEqual(sorted(precise_layers(loaded)), sorted(names))
        # Both spellings, so a compiler that looks only for the older one finds it.
        self.assertEqual([sorted(found) for found in marked_layers(xml)], [sorted(names)] * 2)
        text = xml.read_text(encoding="utf-8")
        self.assertEqual([text.count(f'<attribute name="{mark["name"]}"') for mark in (MARK, LEGACY)],
                         [len(names)] * 2)
        # The probe compiles a masked copy.
        self.assertEqual(sorted(precise_layers(finite_mask(loaded))), sorted(names))
        self.assertEqual(precise_layers(graph), [])
        del loaded
        for bad in (["missing"], [names[0], names[0]], names[:1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mark_layers(xml, bad)

    def test_the_marked_stream_is_what_the_emulated_device_keeps(self):
        parent = encoder(2)
        graph, names = lift_stream(parent, 2)
        marked = save_marked(ov.Core(), graph, names, self.root / "model.xml")
        exact, lowered, kept = (rows(g, (SEQ,))[0].astype(np.float64)
                                for g in (parent, half_precision(parent), half_precision(marked)))
        self.assertGreater(np.abs(lowered - exact).max(), 0)
        self.assertLess(np.abs(kept - exact).max(), np.abs(lowered - exact).max())

    def sealed(self, layers=1):
        source = self.root / "source"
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

    def test_export_writes_a_marked_ir_and_its_receipt(self):
        source, parent = self.sealed()
        sha = digest(source / "cpu.json")
        out = self.root / "stream"
        receipt = export(source, out, sha)
        self.assertEqual(json.loads((out / "cpu.json").read_bytes()), receipt)
        self.assertEqual(receipt["precise_layers"], 14)
        self.assertEqual((receipt["parent_cpu_sha256"], receipt["parent_xml_sha256"], receipt["parent_bin_sha256"]),
                         (sha, parent["xml_sha256"], parent["bin_sha256"]))
        self.assertEqual((receipt["cases_sha256"], digest(out / "cases.npz")), (parent["cases_sha256"],) * 2)
        self.assertEqual((receipt["xml_sha256"], receipt["bin_sha256"]),
                         (digest(out / "model.xml"), digest(out / "model.bin")))
        self.assertEqual(len(precise_layers(ov.Core().read_model(str(out / "model.xml")))), 14)
        self.assertEqual(receipt["mark_spellings"], ["DisablePrecisionConversion", "precise"])
        self.assertEqual([len(found) for found in marked_layers(out / "model.xml")], [14, 14])
        for key in ("cases", "f16_cases", "parent_f16_cases"):
            self.assertEqual([row["length"] for row in receipt[key]], [2, SEQ])
        self.assertTrue(all(row["failed_limits"] == [] for row in receipt["f16_cases"]))
        with self.assertRaises(FileExistsError):
            export(source, out, sha)
        with self.assertRaisesRegex(ValueError, "already marks"):
            export(out, self.root / "again", digest(out / "cpu.json"))
        self.assertFalse((self.root / "again").exists())
