"""CPU regressions for the calibrated constants, on the small encoder of the kernel tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from . import deberta_kernels, deberta_stream
from .deberta_calibrate import calibrated, export, feedback_round, feedback_weights, pieces, read_frames, row_offsets
from .deberta_f16 import nearest_f16
from .deberta_rows import digest, frame, precise_layers
from .test_deberta_kernels import F32, HEADS, SEQ, encoder, sealed

# The fixture's vocabulary has eleven pieces.
FRAMES = [np.array(ids, np.int32) for ids in ([1, 4, 2], [1, 9, 3, 7, 5, 2], [1, 6, 6, 8, 2], [1, 10, 2, 3],
                                                [1, 5, 8, 4, 7, 2], [3, 3], [2, 7, 7, 1, 9, 10], [4, 1, 8])]
OTHERS = [np.array(ids, np.int32) for ids in ([5, 5, 1], [10, 9, 8, 7, 6, 5], [2, 4])]


def rebuilt(layers=2):
    return deberta_kernels.rebuild_kernels(encoder(layers))[0]


def observed(graph, values, frames):
    """Each frame's length and `values` on the CPU in F32."""
    compiled = ov.Core().compile_model(ov.Model(list(values), graph.get_parameters()), "CPU", F32)
    for ids in frames:
        result = compiled(frame(ids, SEQ))
        yield len(ids), [np.asarray(result[index], np.float64) for index in range(len(values))]


def exact_rows(graph, frames):
    """The live rows before the F16 output, so a difference is not hidden under its rounding."""
    last = graph.output(0).get_node().input_value(0).get_node().input_value(0)
    return [got[0][0, :length] for length, got in observed(graph, [last], frames)]


def attended(graph, frames):
    """For each attention, the mean square of its attended scores at the four places they are rounded.

    Read off the graph apart from the code under test: the content score, the first
    position score, the sum of the position scores and the total, each as the mean a
    row sees when it weights the keys by its attention.
    """
    values = []
    for node in graph.get_ordered_ops():
        if node.get_type_name() == "Exp":
            select = node.input_value(0).get_node().input_value(0).get_node()
            total = select.input_value(1).get_node().input_value(0).get_node()
            content, positions = total.input_value(0), total.input_value(1)
            values += [content, positions.get_node().input_value(0), positions, total.output(0)]
    sizes = [0.0] * (len(values) // 4)
    for length, got in observed(graph, values, frames):
        for index in range(len(sizes)):
            live = [value.reshape(HEADS, SEQ, SEQ)[:, :length, :length] for value in got[4 * index:4 * index + 4]]
            share = np.exp(live[3] - live[3].max(-1, keepdims=True))
            share /= share.sum(-1, keepdims=True)
            sizes[index] += sum(float(np.sum((share * value).sum(-1) ** 2)) for value in live)
    return sizes


def dense_weights(graph):
    return {node.friendly_name: node.input_value(1).get_node().data.copy() for node in graph.get_ordered_ops()
            if node.get_type_name() == "MatMul" and node.input_value(1).get_node().get_type_name() == "Constant"
            and node.input_value(1).get_node().data.ndim == 2}


class CalibrateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.core = ov.Core()

    def test_row_offsets_keep_the_rows_and_shrink_the_attended_scores(self):
        parent = rebuilt()
        graph = parent.clone()
        shares = row_offsets(self.core, graph, FRAMES, SEQ)
        self.assertEqual(len(shares), 2)
        # Softmax ignores what a row offset adds, on the calibration frames and off them.
        for frames in (FRAMES, OTHERS):
            for original, candidate in zip(exact_rows(parent, frames), exact_rows(graph, frames), strict=True):
                np.testing.assert_allclose(candidate, original, rtol=0, atol=2e-5)
        for was, now, share in zip(attended(parent, FRAMES), attended(graph, FRAMES), shares, strict=True):
            self.assertLess(share, 0.8)
            self.assertAlmostEqual(now / was, share, delta=1e-3)
        # A wrong sign would keep the rows too, and grow the scores instead.
        self.assertTrue(all(now < was for was, now in zip(attended(parent, OTHERS), attended(graph, OTHERS))))

    def test_row_offsets_leave_every_dense_weight_alone(self):
        # Folding the keys' scale into their projection would save the subtraction's
        # layer and push the projection's small weights under the least F16 value.
        parent = rebuilt()
        graph = parent.clone()
        row_offsets(self.core, graph, FRAMES, SEQ)
        before, after = dense_weights(parent), dense_weights(graph)
        self.assertEqual(before.keys(), after.keys())
        for name, weights in before.items():
            np.testing.assert_array_equal(after[name], weights, err_msg=name)
        kinds = [node.get_type_name() for node in graph.get_ordered_ops()]
        was = [node.get_type_name() for node in parent.get_ordered_ops()]
        self.assertEqual((kinds.count("Subtract") - was.count("Subtract"), len(kinds) - len(was)), (2, 4))

    def test_feedback_rounding_cancels_errors_on_inputs_that_move_together(self):
        rng = np.random.default_rng(5)
        weights = 0.3 * rng.standard_normal((4, 24))
        mixing = rng.standard_normal((6, 24))

        def inputs(count):
            return rng.standard_normal((count, 6)) @ mixing + 0.05 * rng.standard_normal((count, 24))

        seen, fresh = inputs(400), inputs(400)
        fed = feedback_round(weights, seen.T @ seen)
        nearest = nearest_f16(weights.astype(np.float32))
        self.assertEqual((fed.dtype, fed.shape), (np.float32, weights.shape))
        np.testing.assert_array_equal(nearest_f16(fed), fed, "every weight is on an F16 value")
        self.assertFalse(np.array_equal(fed, nearest))
        # No weight leaves its neighbourhood: a step of F16 at this size is 2.4e-4 at most.
        self.assertLess(np.abs(fed - weights).max(), 2e-3)
        for rows in (seen, fresh):
            lost, plain = (np.sum((rows @ (rounded - weights).T) ** 2) for rounded in (fed, nearest))
            self.assertLess(lost, 0.25 * plain)
        # Inputs that do not move together leave nothing to feed back.
        np.testing.assert_array_equal(feedback_round(weights, np.eye(24)), nearest)

    def test_every_dense_layer_is_rounded_once(self):
        parent = rebuilt()
        graph = parent.clone()
        shares = feedback_weights(self.core, graph, FRAMES, SEQ)
        # Query, key, value, attention output, and the two around the GELU, in each layer.
        self.assertEqual(len(shares), 12)
        self.assertEqual(set(shares), set(dense_weights(parent)) - {"layer.0/softmax/sum", "layer.1/softmax/sum"})
        self.assertTrue(all(0 < share < 1 for share in shares.values()), shares)
        for name, weights in dense_weights(graph).items():
            np.testing.assert_array_equal(nearest_f16(weights), weights, err_msg=name)
            self.assertLess(np.abs(weights - dense_weights(parent)[name]).max(), 5e-3, name)
        for original, candidate in zip(exact_rows(parent, OTHERS), exact_rows(graph, OTHERS), strict=True):
            np.testing.assert_allclose(candidate, original, rtol=0, atol=5e-3)
        with self.assertRaisesRegex(ValueError, "dense layers to round"):
            feedback_weights(self.core, graph, FRAMES, SEQ)

    def test_the_calibrated_encoder_is_a_copy_that_keeps_its_rows(self):
        parent = rebuilt()
        names = [node.friendly_name for node in parent.get_ordered_ops()]
        graph, scores, shares = calibrated(self.core, parent, FRAMES, SEQ)
        self.assertEqual((len(scores), len(shares)), (2, 12))
        self.assertEqual([node.friendly_name for node in parent.get_ordered_ops()], names)
        found = [node.friendly_name for node in graph.get_ordered_ops()]
        self.assertEqual(len(set(found)), len(found), "a mark is matched by layer name")
        for original, candidate in zip(exact_rows(parent, OTHERS), exact_rows(graph, OTHERS), strict=True):
            np.testing.assert_allclose(candidate, original, rtol=0, atol=5e-3)
        with self.assertRaisesRegex(ValueError, "scaled keys"):
            calibrated(self.core, graph, FRAMES, SEQ)

    def test_an_unexpected_encoder_is_refused(self):
        with self.assertRaisesRegex(ValueError, "deberta_kernels first"):
            calibrated(self.core, encoder(), FRAMES, SEQ)
        with self.assertRaisesRegex(ValueError, "calibration frames"):
            calibrated(self.core, rebuilt(), [], SEQ)
        dynamic = rebuilt()
        dynamic.reshape({"input_ids": [1, -1], "attention_mask": [1, -1]})
        with self.assertRaisesRegex(ValueError, "static"):
            calibrated(self.core, dynamic, FRAMES, SEQ)
        taken = rebuilt()
        next(node for node in taken.get_ordered_ops() if node.get_type_name() == "Gather").set_friendly_name(
            "layer.0/key/scale/row_offset")
        with self.assertRaisesRegex(ValueError, "name"):
            calibrated(self.core, taken, FRAMES, SEQ)
        # An exp that no rebuilt attention reads its scores through.
        x = ops.parameter([1, 2], np.float32, name="x")
        with self.assertRaisesRegex(ValueError, "rebuilt masked attention"):
            row_offsets(self.core, ov.Model([ops.exp(x)], [x]), FRAMES, SEQ)

    def test_frames_are_read_from_their_lines(self):
        path = self.root / "frames"
        path.write_text("# seq 6\n1 4 2\n# a note\n1 9 3 7 5 2\n", encoding="ascii")
        frames = read_frames(path, SEQ)
        self.assertEqual([ids.tolist() for ids in frames], [[1, 4, 2], [1, 9, 3, 7, 5, 2]])
        self.assertTrue(all(ids.dtype == np.int32 for ids in frames))
        for text in ("# nothing\n", "1\n", "1 2 3 4 5 6 7\n", "1 -2 3\n", "1 two 3\n"):
            path.write_text(text, encoding="ascii")
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_frames(path, SEQ)

    def test_a_longer_frame_is_cut_and_keeps_its_ends(self):
        ids = np.array([1, 11, 12, 13, 14, 15, 2], np.int32)
        for seq, want in ((8, [ids]), (7, [ids]), (6, [[1, 11, 12, 13, 14, 2], [1, 12, 13, 14, 15, 2]]),
                          (4, [[1, 11, 12, 2], [1, 13, 14, 2], [1, 14, 15, 2]]), (3, [[1, k, 2] for k in range(11, 16)])):
            with self.subTest(seq=seq):
                found = pieces(ids, seq)
                self.assertEqual([piece.tolist() for piece in found], [list(piece) for piece in want])
                self.assertTrue(all(piece.dtype == np.int32 for piece in found))

    def test_export_writes_the_calibrated_ir_for_the_stream_export(self):
        source, _ = sealed(self.root, 2)
        kernels = self.root / "kernels"
        parent = deberta_kernels.export(source, kernels, digest(source / "cpu.json"))
        frames = self.root / "frames"
        # One frame is longer than the encoder's: two pieces, which share its ends.
        longer = [*FRAMES, np.concatenate((FRAMES[1][:1], *(FRAMES[1][1:-1],) * 2, FRAMES[1][-1:]))]
        frames.write_text("# test\n" + "".join(" ".join(str(piece) for piece in ids) + "\n" for ids in longer),
                          encoding="ascii")
        used = [piece for ids in longer for piece in pieces(ids, SEQ)]
        self.assertGreater(len(used), len(longer))
        sha = digest(kernels / "cpu.json")
        out = self.root / "calibrated"
        receipt = export(kernels, out, sha, frames)
        self.assertEqual(json.loads((out / "cpu.json").read_bytes()), receipt)
        self.assertEqual((receipt["parent_cpu_sha256"], receipt["parent_xml_sha256"], receipt["parent_bin_sha256"]),
                         (sha, parent["xml_sha256"], parent["bin_sha256"]))
        self.assertEqual((receipt["cases_sha256"], digest(out / "cases.npz")), (parent["cases_sha256"],) * 2)
        self.assertEqual((receipt["xml_sha256"], receipt["bin_sha256"]),
                         (digest(out / "model.xml"), digest(out / "model.bin")))
        self.assertEqual([row["length"] for row in receipt["cases"]], [2, SEQ])
        fitted = receipt["calibration"]
        self.assertEqual((fitted["frames_sha256"], fitted["frames"], fitted["tokens"]),
                         (digest(frames), len(used), sum(len(ids) for ids in used)))
        self.assertEqual((fitted["offset_layers"], fitted["fed_layers"]), (2, 12))
        self.assertLess(fitted["attended_score_share"], 0.8)
        self.assertLess(fitted["weight_error_share"], fitted["worst_weight_error_share"][1])
        self.assertLess(fitted["worst_weight_error_share"][1], 1)
        saved = self.core.read_model(str(out / "model.xml"))
        self.assertEqual(precise_layers(saved), [])
        for name, weights in dense_weights(saved).items():
            np.testing.assert_array_equal(nearest_f16(weights), weights, err_msg=name)
        del saved
        with self.assertRaises(FileExistsError):
            export(kernels, out, sha, frames)
        with self.assertRaisesRegex(ValueError, "scaled keys"):
            export(out, self.root / "again", digest(out / "cpu.json"), frames)
        # The stream export takes it from here, and the emulated device keeps its rows.
        stream = self.root / "stream"
        marked = deberta_stream.export(out, stream, digest(out / "cpu.json"))
        self.assertEqual(marked["parent_xml_sha256"], receipt["xml_sha256"])
        self.assertEqual(marked["precise_layers"], 24)
        self.assertTrue(all(row["failed_limits"] == [] for row in marked["f16_cases"]))
        with self.assertRaisesRegex(ValueError, "already marks"):
            export(stream, self.root / "again", digest(stream / "cpu.json"), frames)
        self.assertFalse((self.root / "again").exists())


if __name__ == "__main__":
    unittest.main()
