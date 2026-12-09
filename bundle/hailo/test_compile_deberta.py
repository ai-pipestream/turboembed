"""Check mixed-precision placement on the DFC's DeBERTa layer names."""
import unittest

from compile_deberta import feed_forward_script, segment_script


def encoder(blocks):
    layers = {}
    for block in range(blocks):
        for op in ("query", "intermediate/dense", "feed_forward/dense"):
            name = f"encoder/conv{len(layers) + 1}"
            sources = [f"/layers.{block}/{op}/{part}" for part in ("MatMul", "Add")]
            layers[name] = {"type": "conv", "original_names": sources}
    layers["encoder/softmax42"] = {"type": "softmax", "original_names": [f"/layers.{blocks - 1}/Softmax"]}
    return layers


class FeedForwardTest(unittest.TestCase):
    def test_projection_and_softmax_precision(self):
        for count in (6, 12):
            with self.subTest(blocks=count):
                lines = feed_forward_script(encoder(count))
                expected = [
                    f"quantization_param(conv{i}, precision_mode=a16_w16)"
                    for i in range(1, 3 * count + 1) if i % 3 != 1
                ]
                if count == 12:
                    expected.append("quantization_param(ew_sub_softmax42, precision_mode=a16_w16)")
                self.assertEqual(lines[:-1], expected)
                self.assertTrue(lines[-1].startswith("context_switch_param("))

    def test_missing_final_softmax_is_rejected(self):
        layers = encoder(12)
        del layers["encoder/softmax42"]
        with self.assertRaisesRegex(ValueError, "final attention softmax"):
            feed_forward_script(layers)

    def test_half_a_multilingual_encoder_cannot_pass_as_small(self):
        layers = encoder(12)
        for i in range(19, 37):
            if i % 3 != 1:
                del layers[f"encoder/conv{i}"]
        with self.assertRaisesRegex(ValueError, "two distinct"):
            feed_forward_script(layers)

    def test_duplicate_cannot_replace_a_missing_projection(self):
        layers = encoder(6)
        layers["encoder/conv18"] = layers["encoder/conv17"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            feed_forward_script(layers)


class SegmentTest(unittest.TestCase):
    def test_only_suffix_widens_its_final_subtraction(self):
        layers = {f"encoder/softmax{k + 1}": {"type": "softmax", "original_names": [f"/layers.{j}/Softmax"]}
                  for k, j in enumerate(range(6, 12))}
        layers["encoder/slice"] = {"type": "slice", "original_names": ["/layers.0/Slice"]}
        self.assertEqual(segment_script("suffix", layers)[0],
                         "quantization_param(ew_sub_softmax6, precision_mode=a16_w16)")
        with self.assertRaisesRegex(ValueError, "prefix blocks"):
            segment_script("prefix", layers)
        with self.assertRaisesRegex(ValueError, "both feed-forward"):
            segment_script("suffix", layers, wide=True)
        del layers["encoder/softmax4"]
        with self.assertRaisesRegex(ValueError, "suffix blocks"):
            segment_script("suffix", layers)


if __name__ == "__main__":
    unittest.main()
