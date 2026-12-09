"""Check mixed-precision placement on the DFC's DeBERTa layer names."""
import unittest

from compile_deberta import feed_forward_script


def encoder(blocks):
    layers = {}
    for block in range(blocks):
        for op in ("query", "intermediate/dense", "feed_forward/dense"):
            name = f"encoder/conv{len(layers) + 1}"
            sources = [f"/layers.{block}/{op}/{part}" for part in ("MatMul", "Add")]
            layers[name] = {"type": "conv", "original_names": sources}
    return layers


class FeedForwardTest(unittest.TestCase):
    def test_only_the_two_dense_projections_per_block_use_16_bits(self):
        for count in (6, 12):
            with self.subTest(blocks=count):
                lines = feed_forward_script(encoder(count))
                self.assertEqual(lines[:-1], [
                    f"quantization_param(conv{i}, precision_mode=a16_w16)"
                    for i in range(1, 3 * count + 1) if i % 3 != 1
                ])
                self.assertTrue(lines[-1].startswith("context_switch_param("))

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


if __name__ == "__main__":
    unittest.main()
