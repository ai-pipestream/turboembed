"""Host tests for the DeBERTa compile. Run in the pinned DFC image: python -m unittest test_compile_deberta."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx

import outliers
from compile_deberta import checked_graph, feed_forward_script
from test_outliers import Encoder, feeds, frames, run


CONTEXT = (
    "context_switch_param(auto_partition_to_buckets=true, berkitizer_min_size=16, "
    "berkitizer_bucket_size=64, slotter_chances=3)"
)


def encoder(first=0):
    layers = {}
    for block in range(first, first + 6):
        for part, op in (("i", "intermediate/dense"), ("o", "feed_forward/dense")):
            layers[f"encoder/{part}{block}"] = {
                "type": "conv",
                "original_names": [f"/layers.{block}/{op}/MatMul", f"/layers.{block}/{op}/Add"],
            }
    return layers


class CheckedGraph(unittest.TestCase):
    """The graph the compiler gets, against the original encoder's states."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model, self.path = Path(folder.name, "export.onnx"), Path(folder.name, "encoder.onnx")
        model = Encoder(relative=True).model()
        onnx.save(model, str(self.model))
        texts = feeds(*frames(8, 1), relative=True)
        self.frames = {key: np.concatenate([t[key] for t in texts]) for key in texts[0]}
        [self.frames["reference"]] = run(model, [model.graph.output[0].name], texts)

    def test_the_loud_neurons_get_layers_of_their_own(self):
        self.assertEqual(checked_graph(self.model, self.frames, self.path), [])
        whole = {n.name for n in onnx.load(str(self.path)).graph.node}
        wide = checked_graph(self.model, self.frames, self.path, split=True)
        split = {n.name for n in onnx.load(str(self.path)).graph.node}
        self.assertEqual(sum("/outliers/" in n for n in whole), 0)
        self.assertLessEqual(set(wide), split)
        self.assertEqual(sum(n.endswith("/outliers/out/Add") for n in wide), 2)

    def test_a_split_that_changes_the_states_is_refused(self):
        true_split = outliers.split

        def halved(model, frames):
            graph, wide = true_split(model, frames)
            table = next(t for t in graph.graph.initializer if t.name.endswith("/outliers/out/table"))
            table.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(table) / 2, table.name))
            return graph, wide

        with mock.patch.object(outliers, "split", halved), self.assertRaisesRegex(ValueError, "frame 0: a token's state"):
            checked_graph(self.model, self.frames, self.path, split=True)

    def test_a_state_is_judged_by_its_length(self):
        # In one value, 5e-5 of the length is rounding and 2e-4 another state.
        state = self.frames["reference"][3, 2]
        value, length = state[0], np.linalg.norm(state)
        state[0] = value + 5e-5 * length
        checked_graph(self.model, self.frames, self.path)
        state[0] = value + 2e-4 * length
        with self.assertRaisesRegex(ValueError, "frame 3: a token's state is 0.0002 of its length"):
            checked_graph(self.model, self.frames, self.path)

    def test_every_frame_needs_its_reference(self):
        self.frames["reference"] = self.frames["reference"][:-1]
        with self.assertRaisesRegex(ValueError, "one reference state tensor for every frame"):
            checked_graph(self.model, self.frames, self.path)


class FeedForwardScript(unittest.TestCase):
    def test_valid_script_preserves_recipe_order(self):
        self.assertEqual(feed_forward_script(encoder()), [
            f"quantization_param({part}{block}, precision_mode=a16_w16)"
            for block in range(6) for part in ("i", "o")
        ] + [CONTEXT])

    def test_duplicate_projection_does_not_hide_missing_projection(self):
        layers = encoder()
        layers["encoder/o5"] = layers["encoder/o4"].copy()
        with self.assertRaisesRegex(ValueError, "duplicate feed-forward projection"):
            feed_forward_script(layers)

    def test_convolution_with_only_bias_does_not_count(self):
        layers = encoder()
        layers["encoder/o5"]["original_names"].pop(0)
        with self.assertRaisesRegex(ValueError, "expected distinct feed-forward projections"):
            feed_forward_script(layers)

    def test_shifted_block_numbers_are_not_the_original_six(self):
        with self.assertRaisesRegex(ValueError, "expected distinct feed-forward projections"):
            feed_forward_script(encoder(first=6))

    def test_duplicate_script_layer_names_are_refused(self):
        layers = encoder()
        layers["other/i3"] = layers.pop("encoder/o5")
        with self.assertRaisesRegex(ValueError, "expected distinct feed-forward projections"):
            feed_forward_script(layers)

    def test_a_projection_of_a_seventh_block_is_refused(self):
        # A larger encoder would otherwise get the six-block script and keep
        # its later projections at the default precision without a word.
        for extra in ("i6", "o6", "i11"):
            block = int(extra[1:])
            for first in (True, False):
                with self.subTest(extra=extra, first=first):
                    one = {f"encoder/{extra}": encoder(first=block)[f"encoder/{extra}"]}
                    layers = one | encoder() if first else encoder() | one
                    with self.assertRaisesRegex(ValueError, rf"unexpected \['/layers\.{block}/"):
                        feed_forward_script(layers)
        with self.assertRaisesRegex(ValueError, "found 24"):
            feed_forward_script(encoder() | encoder(first=6))

    def test_the_script_follows_block_order_whatever_the_graph_order(self):
        expected = feed_forward_script(encoder())
        backwards = dict(reversed(encoder().items()))
        self.assertNotEqual(list(backwards), list(encoder()))
        self.assertEqual(feed_forward_script(backwards), expected)
        for layer in backwards.values():
            layer["original_names"].reverse()
        self.assertEqual(feed_forward_script(backwards), expected)

    def test_a_refusal_names_what_is_missing(self):
        layers = encoder()
        del layers["encoder/i2"]
        layers["encoder/o4"]["type"] = "dense"
        message = (r"missing \['/layers\.2/intermediate/dense/MatMul', "
                   r"'/layers\.4/feed_forward/dense/MatMul'\], unexpected \[\], found 10")
        with self.assertRaisesRegex(ValueError, message):
            feed_forward_script(layers)
        layers = encoder()
        layers["other/i3"] = layers.pop("encoder/o5")
        with self.assertRaisesRegex(ValueError, r"found 12, repeated layer names \['i3'\]"):
            feed_forward_script(layers)
        layers = encoder() | encoder(first=6)
        del layers["encoder/o11"]
        in_block_order = r"unexpected \['/layers\.6/feed_forward.*'/layers\.11/intermediate"
        with self.assertRaisesRegex(ValueError, in_block_order):
            feed_forward_script(layers)

    def test_names_that_only_resemble_a_projection_are_ignored(self):
        layers = encoder()
        for index, name in enumerate((
                "/layers.6/intermediate/dense/Add", "/layers.6/attention/dense/MatMul",
                "/other/layers.6/intermediate/dense/MatMul", "/layers.x/feed_forward/dense/MatMul",
                "/layers.6/feed_forward/dense/MatMul/extra")):
            layers[f"encoder/other{index}"] = {"type": "conv", "original_names": [name]}
        layers["encoder/dense6"] = {"type": "dense", "original_names": ["/layers.6/intermediate/dense/Add"]}
        self.assertEqual(feed_forward_script(layers), feed_forward_script(encoder()))

    def test_extra_exact_projections_are_refused_regardless_of_layer_type(self):
        for layer_type in ("dense", "activation", "matmul"):
            for block in (6, 11):
                for first in (True, False):
                    with self.subTest(layer_type=layer_type, block=block, first=first):
                        source = f"/layers.{block}/intermediate/dense/MatMul"
                        extra = {"encoder/extra": {"type": layer_type, "original_names": [source]}}
                        layers = extra | encoder() if first else encoder() | extra
                        with self.assertRaisesRegex(ValueError, rf"unexpected \['/layers\.{block}/"):
                            feed_forward_script(layers)
        later = encoder(first=6)
        for layer in later.values():
            layer["type"] = "dense"
        with self.assertRaisesRegex(ValueError, "found 24"):
            feed_forward_script(encoder() | later)
