"""Run in the pinned DFC image: python -m unittest test_cut_validation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, pre_tokenizers

import onnxruntime as ort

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
