"""CPU regressions for the sealed static relative-position IR transformation."""
import unittest

import numpy as np
import openvino as ov
from openvino import opset8 as ops

from .deberta_relative_shift import ENCODERS, LENGTHS, encoder, relative_shift


def projection_pair(seq=5, heads=2, width=3, *, clip=3, damage=None):
    """Both projections with a bucket for each distance up to `clip` either way."""
    q = ops.parameter([heads, seq, width], np.float32, name="query")
    k = ops.parameter([heads, seq, width], np.float32, name="key")
    dist = np.arange(seq)[None, :] - np.arange(seq)[:, None]
    size = 2 * clip + 1
    outputs = []
    for side, parameter in enumerate((q, k)):
        table = np.arange(heads * size * width, dtype=np.float32).reshape(heads, size, width) + side
        scores = ops.matmul(parameter, ops.constant(table), False, True)
        prefix = "/encoder/layer.0/attention/self/"
        scores.set_friendly_name(prefix + f"MatMul_{side + 1}")
        bucket = (np.clip((1 if side else -1) * dist, -clip, clip) + clip).astype(np.int64)
        ids = np.broadcast_to(bucket, (heads, seq, seq)).copy()
        if side and damage == "head":
            ids[-1, 1, 1] += 1
        if side and damage == "diagonal":
            ids[:, 1, 1] += 1
        if side and damage == "range":
            ids[:, 0, -1] = size
        name = "GatherElements" + ("_1" if side else "")
        if side and damage == "name":
            name = "unrelated"
        outputs.append(ops.gather_elements(scores, ops.constant(ids), -1, name=prefix + name))
    return ov.Model(outputs, [q, k])


class RelativeShiftTest(unittest.TestCase):
    def test_both_directions_and_bounds(self):
        for seq in (2, 5):
            with self.subTest(seq=seq):
                parent = projection_pair(seq)
                graph = relative_shift(parent, seq, heads=2, width=3, layers=1)
                self.assertEqual(sum(n.get_type_name() == "GatherElements" for n in graph.get_ordered_ops()), 0)
                self.assertEqual(sum(n.get_type_name() == "GatherElements" for n in parent.get_ordered_ops()), 2)
                opts = {"INFERENCE_PRECISION_HINT": "f32"}
                models = [ov.Core().compile_model(g, "CPU", opts) for g in (parent, graph)]
                x = np.arange(2 * seq * 3, dtype=np.float32).reshape(2, seq, 3)
                original, candidate = (model([x, x + 1]) for model in models)
                for port in range(2):
                    np.testing.assert_array_equal(original[port], candidate[port])

    def test_the_exported_lengths_keep_every_distance(self):
        # The slice bounds, the stride and the reshapes all follow from the
        # length. With 2 * seq - 1 buckets each distance has a score of its
        # own in every row, so a column taken one off changes the output.
        # Seven buckets repeat the small case at these lengths, with far
        # distances sharing a bucket. The inputs are small whole numbers, so
        # every sum is exact in F32.
        for seq in LENGTHS:
            x = (np.arange(2 * seq * 3) % 7).astype(np.float32).reshape(2, seq, 3)
            for clip in (seq - 1, 3):
                with self.subTest(seq=seq, clip=clip):
                    parent = projection_pair(seq, clip=clip)
                    graph = relative_shift(parent, seq, heads=2, width=3, layers=1)
                    self.assertEqual(sum(n.get_type_name() == "GatherElements" for n in graph.get_ordered_ops()), 0)
                    opts = {"INFERENCE_PRECISION_HINT": "f32"}
                    models = [ov.Core().compile_model(g, "CPU", opts) for g in (parent, graph)]
                    original, candidate = (model([x, x + 1]) for model in models)
                    for port in range(2):
                        self.assertEqual(original[port].shape, (2, seq, seq))
                        np.testing.assert_array_equal(original[port], candidate[port])
                        if clip == seq - 1:
                            # Each row of the parent holds a different score at
                            # each key, so the comparison sees any shifted column.
                            self.assertTrue(np.all(np.diff(original[port], axis=-1) != 0))

    def test_unmatched_or_inconsistent_projection_is_refused(self):
        for damage in ("head", "diagonal", "range", "name"):
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                relative_shift(projection_pair(damage=damage), 5, heads=2, width=3, layers=1)
        for seq, heads, width, layers in ((1, 2, 3, 1), (5, 1, 3, 1), (5, 2, 4, 1), (5, 2, 3, 2)):
            with self.subTest(seq=seq, heads=heads, width=width, layers=layers), self.assertRaises(ValueError):
                relative_shift(projection_pair(), seq, heads=heads, width=width, layers=layers)

    def test_only_a_known_encoder_and_length_is_exported(self):
        for model, (hidden, heads, layers) in ENCODERS.items():
            for seq in LENGTHS:
                with self.subTest(model=model, seq=seq):
                    self.assertEqual(encoder({"model": model, "fixed_seq": seq}), (seq, hidden, heads, layers))
                    self.assertEqual(hidden, 64 * heads)
        for model, seq in (("urchade/gliner_small-v2.1", 128), ("urchade/gliner_large-v2.1", 256)):
            with self.subTest(model=model, seq=seq), self.assertRaisesRegex(ValueError, f"{model} at {seq}"):
                encoder({"model": model, "fixed_seq": seq})
