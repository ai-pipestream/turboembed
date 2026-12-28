"""Run in the pinned DFC image: python -m unittest test_cut_validation."""

import contextlib
import inspect
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxsim import simplify
from tokenizers import Tokenizer, models, pre_tokenizers

import onnxruntime as ort

import hef_compile
import outliers
from hef_compile import MASKED, SCORE_ROOM, bias_queries, check_cut, classifier_input, frames, hidden_output, with_score_room
from test_outliers import Encoder, feeds, frames as random_frames, run


def graph(path, values, cut):
    """Actual ONNX graphs exercise both runtime sessions, without a shim."""
    inputs = (
        [("word_rows", TensorProto.FLOAT, [1, 1, 3]),
         ("attn_bias", TensorProto.FLOAT, [1, 1, 1, 1])]
        if cut else
        [("input_ids", TensorProto.INT64, [1, 1]),
         ("attention_mask", TensorProto.INT64, [1, 1])]
    )
    values = np.asarray(values, dtype=np.float32)
    node = helper.make_node("Constant", [], ["states"], value=numpy_helper.from_array(values))
    model = helper.make_model(helper.make_graph(
        [node], "validation", [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info("states", TensorProto.FLOAT, list(values.shape))],
    ), opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


class CutValidation(unittest.TestCase):
    def test_empty_calibration_cannot_report_success(self):
        with self.assertRaises(SystemExit):
            self.compare([[[1, 2, 3]]], [[[1, 2, 3]]], count=0, row_count=0)

    def test_mismatched_calibration_counts_refuse(self):
        with self.assertRaises(SystemExit):
            self.compare([[[1, 2, 3]]], [[[1, 2, 3]]], row_count=2)

    def compare(self, reference, candidate, live=True, count=1, row_count=1):
        with tempfile.TemporaryDirectory() as directory:
            full = str(Path(directory) / "full.onnx")
            cut = str(Path(directory) / "cut.onnx")
            graph(full, reference, False)
            graph(cut, candidate, True)
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
            return check_cut(full, cut, tok, ["x"] * count, np.zeros((row_count, 1, 1, 3), np.float32),
                             np.zeros((count, 1, 1, 1), np.float32), np.full((count, 1), int(live)))

    def test_finite_identical_states_pass(self):
        self.assertEqual(self.compare([[[1, 2, 3]]], [[[1, 2, 3]]]), 0.0)

    def test_nan_reference_is_not_zero_difference(self):
        with self.assertRaises(SystemExit):
            self.compare([[[float("nan"), 2, 3]]], [[[1, 2, 3]]])

    def test_nan_candidate_is_not_zero_difference(self):
        with self.assertRaises(SystemExit):
            self.compare([[[1, 2, 3]]], [[[float("nan"), 2, 3]]])

    def test_matching_infinities_do_not_pass(self):
        with self.assertRaises(SystemExit):
            self.compare([[[float("inf"), 2, 3]]], [[[float("inf"), 2, 3]]])

    def test_logits_cannot_masquerade_as_hidden_states(self):
        with self.assertRaises(SystemExit):
            self.compare([[[1, 2]]], [[[1, 2]]])

    def test_extra_batch_is_not_silently_discarded(self):
        with self.assertRaises(SystemExit):
            self.compare([[[1, 2, 3]], [[4, 5, 6]]], [[[1, 2, 3]], [[4, 5, 6]]])

    def test_no_live_positions_refuses_explicitly(self):
        with self.assertRaises(SystemExit) as refusal:
            self.compare([[[1, 2, 3]]], [[[1, 2, 3]]], live=False)
        self.assertIn("no kept positions", str(refusal.exception))

    def test_finite_difference_still_obeys_existing_bound(self):
        with self.assertRaises(SystemExit):
            self.compare([[[1, 2, 3]]], [[[1, 2, 4]]])

    def test_large_finite_difference_does_not_overflow_comparison(self):
        with self.assertRaises(SystemExit) as refusal:
            self.compare([[[3e38, 2, 3]]], [[[-3e38, 2, 3]]])
        self.assertIn("over", str(refusal.exception))
        self.assertNotIn("inf", str(refusal.exception))


def tagger(labels, bias_first=False, extra_output=False, shape="matmul"):
    """An encoder layer (MatMul, Relu) and a token classifier over it, as a
    token-classification export ends: Add of a bias and a MatMul by a
    [hidden, labels] table. `shape` gives the classifier in a form the cut
    does not take: "constant_bias" (the bias from a Constant node),
    "weight_first" (the table as the MatMul's first operand, over one
    token's [hidden, 1] column) or "gemm"."""
    hidden = 4
    rng = np.random.default_rng(7)
    table = (labels, hidden) if shape == "weight_first" else (hidden, labels)
    bias = rng.standard_normal((labels, 1) if shape == "weight_first" else labels).astype(np.float32)
    inits = [
        numpy_helper.from_array(rng.standard_normal((hidden, hidden)).astype(np.float32), "encoder.w"),
        numpy_helper.from_array(rng.standard_normal(table).astype(np.float32), "classifier.w"),
    ]
    add = ["classifier.b", "scores"] if bias_first else ["scores", "classifier.b"]
    nodes = [
        helper.make_node("MatMul", ["x", "encoder.w"], ["pre"]),
        helper.make_node("Relu", ["pre"], ["states"]),
    ]
    if shape == "constant_bias":
        nodes.append(helper.make_node("Constant", [], ["classifier.b"], value=numpy_helper.from_array(bias)))
    else:
        inits.append(numpy_helper.from_array(bias, "classifier.b"))
    if shape == "gemm":
        nodes.append(helper.make_node("Gemm", ["states", "classifier.w", "classifier.b"], ["logits"]))
    else:
        operands = ["classifier.w", "states"] if shape == "weight_first" else ["states", "classifier.w"]
        nodes += [helper.make_node("MatMul", operands, ["scores"]), helper.make_node("Add", add, ["logits"])]
    if shape in ("weight_first", "gemm"):
        model = helper.make_model(helper.make_graph(
            nodes, "tagger", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [hidden, hidden])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, list(table))], inits),
            opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        return model
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2, labels])]
    if extra_output:
        outputs.append(helper.make_tensor_value_info("states", TensorProto.FLOAT, [1, 2, hidden]))
    model = helper.make_model(helper.make_graph(
        nodes, "tagger", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, hidden])], outputs, inits),
        opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


class ClassifierOutput(unittest.TestCase):
    def test_a_classifier_export_gives_its_classifier_input(self):
        self.assertEqual(classifier_input(tagger(9).graph, 4), "states")
        self.assertEqual(classifier_input(tagger(9, bias_first=True).graph, 4), "states")

    def test_an_encoder_export_is_left_alone(self):
        model = tagger(9)
        model.graph.output[0].name = "states"
        del model.graph.output[0].type.tensor_type.shape.dim[2]
        self.assertIsNone(classifier_input(model.graph, 4))

    def test_a_square_projection_is_not_taken_for_a_classifier(self):
        self.assertIsNone(classifier_input(tagger(4).graph, 4))

    def test_a_table_of_another_width_is_not_this_encoders_classifier(self):
        self.assertIsNone(classifier_input(tagger(9).graph, 8))

    def test_a_classifier_in_another_shape_refuses_and_is_not_read_as_an_encoder(self):
        for shape, named in [("constant_bias", "bias"), ("weight_first", "first operand"), ("gemm", "Gemm")]:
            with self.subTest(shape=shape):
                with self.assertRaises(SystemExit) as refusal:
                    classifier_input(tagger(9, shape=shape).graph, 4)
                self.assertIn(named, str(refusal.exception))
                self.assertIn("Add(MatMul(x, W), b)", str(refusal.exception))

    def test_two_outputs_refuse(self):
        with self.assertRaises(SystemExit):
            classifier_input(tagger(9, extra_output=True).graph, 4)

    def test_the_rerouted_export_gives_the_states_and_drops_the_classifier(self):
        model = tagger(9)
        x = np.random.default_rng(3).standard_normal((1, 2, 4)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            full, part = str(Path(directory) / "full.onnx"), str(Path(directory) / "states.onnx")
            onnx.save(model, full)
            onnx.save(hidden_output(tagger(9), "states", 4), part)
            onnx.checker.check_model(part)
            (logits,) = ort.InferenceSession(full, providers=["CPUExecutionProvider"]).run(None, {"x": x})
            states = ort.InferenceSession(part, providers=["CPUExecutionProvider"]).run(None, {"x": x})
            kept = onnx.load(part)
        self.assertEqual(len(states), 1)
        expected = np.maximum(x @ numpy_helper.to_array(model.graph.initializer[0]), 0)
        np.testing.assert_array_equal(states[0], expected)
        self.assertEqual(logits.shape, (1, 2, 9))
        self.assertEqual([n.op_type for n in kept.graph.node], ["MatMul", "Relu"])
        self.assertEqual([t.name for t in kept.graph.initializer], ["encoder.w"])


class CalibrationFrames(unittest.TestCase):
    def test_a_frame_is_what_the_backend_writes(self):
        # Past its text a frame repeats the first row, never the padding's,
        # and the bias drops those keys for every head.
        tok = Tokenizer(models.WordLevel({"[PAD]": 0, "a": 1, "b": 2}, unk_token="[PAD]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tok.enable_padding(length=5, pad_id=0)
        table = np.arange(9).reshape(3, 3)
        rows, bias, masks = frames(tok, table, ["b a", "a a b b a"], 5, 2, 1)
        np.testing.assert_array_equal(rows, table[[[2, 1, 2, 2, 2], [1, 1, 2, 2, 1]]][:, None])
        np.testing.assert_array_equal(masks, [[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
        self.assertEqual(bias.shape, (2, 2, 1, 5))
        for head in range(2):
            np.testing.assert_array_equal(bias[:, head, 0], [[0, 0, MASKED, MASKED, MASKED], [0, 0, 0, 0, 0]])

    def test_every_frame_comes_a_second_time_with_its_kept_keys_lower(self):
        rows = np.arange(12, dtype=np.float32).reshape(2, 1, 3, 2)
        bias = np.array([[[[0, 0, MASKED]]], [[[0, 0, 0]]]], np.float32)
        twice, lower = with_score_room(rows, bias)
        np.testing.assert_array_equal(twice, [*rows, *rows])
        low = -SCORE_ROOM
        np.testing.assert_array_equal(lower, [*bias, [[[low, low, MASKED]]], [[[low, low, low]]]])
        self.assertEqual((twice.dtype, lower.dtype), (np.float32, np.float32))

    def test_the_second_time_only_the_attention_scores_are_lower(self):
        # The compiler takes every range from these frames, so any other tensor
        # that came out different would get another range too.
        encoder, count = Encoder().model(), 8
        scores = [n.input[0] for n in encoder.graph.node if n.op_type == "Softmax"]
        others = [o for n in encoder.graph.node for o in n.output if o not in scores]
        got = run(encoder, scores + others, feeds(*with_score_room(*random_frames(count, 1))))
        self.assertEqual(len(scores), 2)
        for x in got[len(scores):]:
            np.testing.assert_allclose(x[count:], x[:count], rtol=1e-4, atol=1e-4)
        for x in got[:len(scores)]:
            best = x.max(axis=-1)
            np.testing.assert_allclose(best[count:], best[:count] - SCORE_ROOM, atol=1e-4)


def one_block_export(path, words, hidden=4, neurons=12):
    """An export with one encoder block over the word embeddings, reading ids
    and a mask as a BERT export does: an attention with one head, then a
    feed-forward block with more neurons than --outliers split takes out."""
    rng = np.random.default_rng(3)
    nodes, tables = [], []

    def table(name, value, kind=np.float32):
        tables.append(numpy_helper.from_array(np.asarray(value, kind), name))
        return name

    def node(op, inputs, output, **more):
        nodes.append(helper.make_node(op, inputs, [output], output, **more))
        return output

    def dense(x, name, *shape):
        return node("MatMul", [x, table(name, rng.normal(0, 1, shape))], f"by_{name}")

    rows = node("Gather", [table("words", rng.normal(0, 1, (words, hidden))), "input_ids"], "rows")
    kept = node("Cast", ["attention_mask"], "kept", to=TensorProto.FLOAT)
    dropped = node("Mul", [node("Sub", [table("one", 1), kept], "dropped"), table("masked", MASKED)], "flat")
    bias = node("Unsqueeze", [dropped, table("head_and_query", [1, 2], np.int64)], "bias")
    head = table("head", [1], np.int64)
    q, k, v = (node("Unsqueeze", [dense(rows, name, hidden, hidden), head], f"one_{name}") for name in ("query", "key", "value"))
    scores = node("MatMul", [q, node("Transpose", [k], "keys", perm=[0, 1, 3, 2])], "scores")
    shares = node("Softmax", [node("Add", [scores, bias], "masked_scores")], "shares", axis=-1)
    mixed = node("Squeeze", [node("MatMul", [shares, v], "context"), head], "mixed")
    state = node("Add", [mixed, rows], "after_attention")
    inner = node("Add", [dense(state, "first", hidden, neurons), table("first_bias", rng.normal(0, 1, neurons))], "neurons")
    block = node("Add", [dense(node("Relu", [inner], "active"), "second", neurons, hidden), table("second_bias", rng.normal(0, 1, hidden))], "block")
    node("Add", [block, state], "last_hidden_state")
    ids = [helper.make_tensor_value_info(n, TensorProto.INT64, [1, "seq"]) for n in ("input_ids", "attention_mask")]
    states = helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, [1, "seq", hidden])
    model = helper.make_model(helper.make_graph(nodes, "export", ids, [states], tables),
                              opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, path)


def at_16_bits(layers):
    return [f"quantization_param({layer}, precision_mode=a16_w16)" for layer in layers]


class WhatTheCompilerGets(unittest.TestCase):
    """The script from its arguments to its report, with stand-ins for the
    compiler's modules that keep what they are given."""

    def compile(self, *more, failures=()):
        """What each run of the compiler was given, and the report's settings.
        The first runs end with these failures."""
        runs, failures = [], list(failures)

        class Runner:
            def __init__(self, hw_arch):
                self.given = {"target": hw_arch}
                runs.append(self.given)

            def translate_onnx_model(self, path, name, net_input_format):
                self.given["graph"] = onnx.load(path).graph

            def get_hn_dict(self):
                return {"layers": {f"encoder/{n.name}": {"original_names": [n.name]} for n in self.given["graph"].node}}

            def load_model_script(self, script):
                self.given["script"] = script.splitlines()

            def optimize(self, inputs):
                self.given.update(inputs)

            def compile(self):
                if failures:
                    raise RuntimeError(failures.pop(0))
                return b"a HEF"

        dims = SimpleNamespace(BATCH="b", WIDTH="w", CHANNELS="c", GROUPS="g")
        modules = {
            "tensorflow": SimpleNamespace(random=SimpleNamespace(set_seed=lambda seed: None)),
            "torch": SimpleNamespace(manual_seed=lambda seed: None),
            "hailo_sdk_client": SimpleNamespace(ClientRunner=Runner, __version__="0"),
            "hailo_sdk_client.exposed_definitions": SimpleNamespace(Dims=dims),
        }
        with tempfile.TemporaryDirectory() as directory:
            at = lambda name: str(Path(directory) / name)
            one_block_export(at("export.onnx"), 3)
            tok = Tokenizer(models.WordLevel({"[PAD]": 0, "a": 1, "b": 2}, unk_token="[PAD]"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            tok.save(at("tokenizer.json"))
            Path(at("texts.jsonl")).write_text("".join(json.dumps({"text": t}) + "\n" for t in ("b a", "a a b", "b")))
            arguments = ["hef_compile.py", at("export.onnx"), at("model.hef"), at("report.json"), "--tokenizer", at("tokenizer.json"),
                         "--calibration", at("texts.jsonl"), "--target", "hailo10h", "--seq", "4", "--heads", "1", *more]
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ), mock.patch.object(sys, "argv", arguments):
                hef_compile.main()
            self.assertEqual(Path(at("model.hef")).read_bytes(), b"a HEF")
            settings = json.loads(Path(at("report.json")).read_text())["settings"]
        self.assertEqual(settings[-len(runs[-1]["script"]):], runs[-1]["script"])
        return runs, settings

    def test_the_compiler_gets_every_frame_twice_and_the_report_says_so(self):
        [given], settings = self.compile()
        rows, bias = given["encoder/input_layer1"], given["encoder/input_layer2"]
        self.assertEqual((rows.shape, bias.shape), ((6, 1, 4, 4), (6, 1, 1, 4)))
        np.testing.assert_array_equal(rows[3:], rows[:3])
        np.testing.assert_array_equal(bias[:3, 0, 0], [[0, 0, MASKED, MASKED], [0, 0, 0, MASKED], [0, MASKED, MASKED, MASKED]])
        np.testing.assert_array_equal(bias[3:], np.where(bias[:3] == 0, -SCORE_ROOM, MASKED))
        self.assertIn("calibset_size=6)", given["script"][0])
        self.assertEqual(given["script"], [line.format(calibset=6) for line in hef_compile.MODEL_SCRIPT])
        for row in ("calibration_texts=3", f"score_room={SCORE_ROOM!r}", "bias_queries=1", "seq=4", "outliers=keep", "a16=", "compiler_optimization=default"):
            self.assertIn(row, settings)

    @unittest.skipIf("gemm_fusion_backend" in inspect.signature(simplify).parameters,
                     "this onnxsim writes a dense layer as a Gemm, the image's does not")
    def test_a_split_reaches_the_graph_and_the_script_the_compiler_gets(self):
        def small(graph):
            return sorted(tuple(t.dims) for t in graph.initializer if outliers.NEURONS in t.dims and len(t.dims) == 2)

        [plain], _ = self.compile()
        [given], settings = self.compile("--outliers", "split")
        self.assertEqual(small(plain["graph"]), [])
        self.assertEqual(small(given["graph"]), [(4, outliers.NEURONS), (outliers.NEURONS, 4)])
        # The normalizations, both residual adds, and the path's two tables and its add.
        path = [n.name for n in given["graph"].node if n.op_type in ("MatMul", "Add") and "/outliers/" in n.name and not n.name.endswith("/in/Add")]
        self.assertEqual(len(path), 3)
        wide = ["{normalization*}", *(n.rpartition("/")[2] for n in [*path, "after_attention", "last_hidden_state"])]
        self.assertCountEqual(given["script"][len(hef_compile.MODEL_SCRIPT):], at_16_bits(wide))
        self.assertIn("outliers=split", settings)

    def test_the_kinds_kept_at_16_bits_and_the_long_search_reach_the_script(self):
        [given], settings = self.compile("--a16", "ew_add,normalization", "--compiler-optimization", "max")
        self.assertEqual(given["script"][len(hef_compile.MODEL_SCRIPT):],
                         [*at_16_bits(["{ew_add*}", "{normalization*}"]), "performance_param(compiler_optimization_level=max)"])
        for row in ("a16=ew_add,normalization", "compiler_optimization=max", "outliers=keep"):
            self.assertIn(row, settings)

    def test_a_graph_without_a_context_order_is_compiled_again_in_buckets(self):
        with contextlib.redirect_stderr(io.StringIO()) as said:
            (first, second), _ = self.compile("--compiler-optimization", "max", failures=[f"no: {hef_compile.PARTITION_ERROR}, sorry"])
        self.assertIn("compiling again", said.getvalue())
        self.assertEqual(second["script"], [*first["script"], hef_compile.CONTEXT_BUCKETS])
        for tensor in "encoder/input_layer1", "encoder/input_layer2":
            np.testing.assert_array_equal(second[tensor], first[tensor])

    def test_any_other_failure_of_the_compiler_ends_the_script(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.compile(failures=["out of memory"])

    def test_the_room_covers_the_lowest_scores_measured(self):
        # Over 899 words and short texts, no query's best score was more than
        # 2.3 below the lowest of the calibration texts (docs/hailo.md).
        self.assertGreater(SCORE_ROOM, 2.3)


class BiasQueries(unittest.TestCase):
    def test_a_window_up_to_128_tokens_takes_one_row_of_keys(self):
        for target in ("hailo10h", "hailo8", "hailo8l"):
            for seq in (32, 64, 128):
                self.assertEqual(bias_queries(target, seq), 1)

    def test_a_longer_window_takes_the_scores_shape(self):
        # Dataflow Compiler 5.5.0 cannot place the repeat of one row at 256.
        for target in ("hailo10h", "hailo8", "hailo8l"):
            for seq in (129, 256, 512):
                self.assertEqual(bias_queries(target, seq), seq)

    def test_an_unknown_target_takes_the_scores_shape(self):
        self.assertEqual(bias_queries("hailo15h", 128), 128)


if __name__ == "__main__":
    unittest.main()
