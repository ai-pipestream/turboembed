"""Host tests for the existing opt-in six-block Hailo-10H recipe."""
import unittest

from compile_deberta import feed_forward_script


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
