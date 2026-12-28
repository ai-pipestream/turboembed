"""Host tests for the DeBERTa compile. Run in the pinned DFC image: python -m unittest test_compile_deberta."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import onnx

import compile_deberta
import outliers
from compile_deberta import checked_graph, compile_model, feed_forward_script
from hef_compile import MODEL_SCRIPT
from test_outliers import Encoder, feeds, frames, parsed, run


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

    def test_suffix_writes_drift_for_every_reference_frame(self):
        self.assertEqual(checked_graph(self.model, self.frames, self.path, segment="suffix"), ([], []))
        rows = json.loads(self.path.with_name("ort-drift.json").read_text())
        self.assertEqual(len(rows), len(self.frames["reference"]))
        for maximum, relative, outside in rows:
            self.assertGreaterEqual(maximum, 0)
            self.assertLess(relative, 1e-4)
            self.assertEqual(outside, 0)

    def test_the_loud_neurons_get_layers_of_their_own(self):
        self.assertEqual(checked_graph(self.model, self.frames, self.path), ([], []))
        whole = {n.name for n in onnx.load(str(self.path)).graph.node}
        wide, turned = checked_graph(self.model, self.frames, self.path, split=True)
        split = {n.name for n in onnx.load(str(self.path)).graph.node}
        self.assertEqual(sum("/outliers/" in n for n in whole), 0)
        self.assertLessEqual({*wide, *turned}, split)
        self.assertEqual(sum(n.endswith("/outliers/out/Add") for n in wide), 2)
        # The states are turned down in front of both attentions and both blocks.
        self.assertEqual(len(turned), 4)
        self.assertEqual({n for n in split if n.endswith("/outliers/down/Mul")}, set(turned))

    def test_a_split_that_changes_the_states_is_refused(self):
        true_split = outliers.split

        def halved(model, frames, **how):
            graph, *names = true_split(model, frames, **how)
            table = next(t for t in graph.graph.initializer if t.name.endswith("/outliers/out/table"))
            table.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(table) / 2, table.name))
            return graph, *names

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


class WhatTheCompilerGets(unittest.TestCase):
    """compile_model, with a stand-in for the compiler that keeps what it is given."""

    def compile(self, target="hailo10h", **how):
        given = {}

        class Runner:
            def __init__(self, hw_arch):
                given["target"] = hw_arch

            def translate_onnx_model(self, path, name, net_input_format):
                given["graph"] = onnx.load(path).graph

            def save_har(self, path):
                pass

            def infer_context(self, kind):
                return contextlib.nullcontext()

            def infer(self, context, inputs, batch_size):
                return given["reference"][:, None]

            def get_hn_dict(self):
                return {"layers": parsed(given["graph"])[0]}

            def load_model_script(self, script):
                given["script"] = script.splitlines()

            def optimize(self, inputs):
                given.update(inputs)

            def compile(self):
                return b"a HEF"

        dims = SimpleNamespace(BATCH="b", WIDTH="w", CHANNELS="c", GROUPS="g")
        modules = {
            "hailo_sdk_client": SimpleNamespace(ClientRunner=Runner, InferenceContext=SimpleNamespace(SDK_NATIVE="native")),
            "hailo_sdk_client.exposed_definitions": SimpleNamespace(Dims=dims),
        }
        model = Encoder(relative=True).model()
        texts = feeds(*frames(8, 1), relative=True)
        [given["reference"]] = run(model, [model.graph.output[0].name], texts)
        inputs = {key: np.concatenate([t[key] for t in texts]) for key in texts[0]}
        inputs["attn_bias"] = inputs["attn_bias"][:, None]

        def one_head(model, frames, *more):
            """The small encoder has one head and takes its bias without that axis."""
            return checked_graph(model, {**frames, "attn_bias": frames["attn_bias"][:, 0]}, *more)

        with (tempfile.TemporaryDirectory() as folder, mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ),
              mock.patch.object(compile_deberta, "checked_graph", one_head)):
            onnx.save(model, str(Path(folder, "export.onnx")))
            np.savez(Path(folder, "frames.npz"), reference=given["reference"], **inputs)
            compile_model(Path(folder, "export.onnx"), Path(folder, "frames.npz"), target, Path(folder, "build"), **how)
            self.assertEqual(given["target"], target)
            self.assertEqual(Path(folder, "build", "model.hef").read_bytes(), b"a HEF")
            self.assertEqual(Path(folder, "build", "model.alls").read_text().splitlines(), given["script"])
        return given

    def test_a_split_reaches_the_script(self):
        general = [line.format(calibset=8) for line in MODEL_SCRIPT]
        self.assertEqual(self.compile()["script"], general)
        given = self.compile(split=True)
        self.assertEqual(given["script"][:len(general)], general)
        *wide, states, last = given["script"][len(general):]
        self.assertEqual(last, CONTEXT)
        layers, makers = parsed(given["graph"])
        turned = [f"/encoder/layer.{layer}/{first}/MatMul_output_0/outliers/down" for layer in range(2) for first in ("attention/self/query", "intermediate/dense")]
        self.assertEqual(states, outliers.plain_states_line(layers, [f"{name}/Mul" for name in turned]))
        self.assertEqual(len(wide), 16)  # test_outliers.py has their names
        for name in turned:
            self.assertIn(makers[name], states)
            self.assertIn(f"quantization_param({makers[name]}, precision_mode=a16_w16)", wide)
        self.assertTrue(all(line.endswith("precision_mode=a16_w16)") for line in wide))
        # The compiler of the Hailo-8 refuses the last line.
        self.assertEqual(self.compile(target="hailo8", split=True)["script"], given["script"][:-1])

    def test_only_the_hailo_8_gets_a_state_without_its_average(self):
        for target, centred in ("hailo8", True), ("hailo10h", False):
            with mock.patch.object(outliers, "split", wraps=outliers.split) as cut:
                self.compile(target=target, split=True)
            self.assertEqual(cut.call_args.kwargs, {"down": True, "centred": centred})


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
