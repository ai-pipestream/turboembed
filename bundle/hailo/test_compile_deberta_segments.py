"""Check mixed-precision placement on the DFC's DeBERTa layer names."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from compile_deberta import (
    attention_script, feed_forward_residual, check_position_operands, check_residual, compile_model,
    experimental_feed_forward_script as feed_forward_script, prefix_path, segment_script,
)
from hef_compile import MODEL_SCRIPT


# The six-block Hailo-10H script. A twelve-block encoder adds one subtraction
# after these projection lines; a six-block encoder must not.
SMALL_CONTEXT = (
    "context_switch_param(auto_partition_to_buckets=true, berkitizer_min_size=16, "
    "berkitizer_bucket_size=64, slotter_chances=3)"
)
SEGMENT_CONTEXT = "context_switch_param(mode=enabled, slotter_chances=6)"


def encoder(blocks):
    layers = {}
    for block in range(blocks):
        for op in ("query", "intermediate/dense", "feed_forward/dense"):
            name = f"encoder/conv{len(layers) + 1}"
            sources = [f"/layers.{block}/{op}/{part}" for part in ("MatMul", "Add")]
            layers[name] = {"type": "conv", "original_names": sources}
    layers["encoder/softmax42"] = {"type": "softmax", "original_names": [f"/layers.{blocks - 1}/Softmax"]}
    return layers


def projection_lines(count):
    return [
        f"quantization_param(conv{i}, precision_mode=a16_w16)"
        for i in range(1, 3 * count + 1) if i % 3 != 1
    ]


def six_blocks(start):
    layers = {}
    for block in range(start, start + 6):
        for op in ("intermediate/dense", "feed_forward/dense"):
            name = f"encoder/conv{len(layers) + 1}"
            layers[name] = {
                "type": "conv",
                "original_names": [f"/layers.{block}/{op}/MatMul", f"/layers.{block}/{op}/Add"],
            }
        layers[f"encoder/softmax{block}"] = {
            "type": "softmax",
            "original_names": [f"/layers.{block}/Softmax"],
        }
    return layers


def shifted(blocks):
    layers = {}
    for i in blocks:
        root = f"/layers.{i}/"
        operand = f"encoder/conv{i}"
        layers[operand] = {"type": "conv", "original_names": [root + "p2c/MatMul_1"],
                           "quantization_params": {"signed_output": True}}
        layers[f"encoder/shift{i}"] = {"type": "conv", "original_names": [root + "p2c/shifts.0/MatMul"]}
        for j, suffix in enumerate(("", "_1", "_2")):
            layers[f"encoder/matmul{3*i+j}"] = {
                "type": "matmul", "original_names": [root + "MatMul" + suffix],
                "input": ["lhs", operand if not j else "rhs"],
            }
    return layers


def norm_path():
    layers = {}

    def add(name, kind, source):
        layers[f"encoder/{name}"] = {"type": kind, "original_names": [source],
                                    "quantization_params": {"precision_mode": "a16_w16_a16"}}

    add("words", "input_layer", "word_rows")
    add("embedding", "normalization", "/embedding_norm/LayerNormalization")
    add("mask", "ew_mult", "/Mul")
    for block in range(6):
        root = f"/layers.{block}/"
        add(f"attention{block}", "ew_add", root + "output/Add")
        add(f"norm{block}", "normalization", root + "output/LayerNorm/LayerNormalization")
        add(f"ff{block}", "normalization", root + "feed_forward/LayerNorm/LayerNormalization")
    return layers


class AttentionScriptTest(unittest.TestCase):
    def test_only_split_fixed_shifts_narrow_correction(self):
        original = [line.format(calibset=128) for line in MODEL_SCRIPT]
        for layers, stage in [(encoder(12), None), (six_blocks(6), "suffix"), (encoder(6), None)]:
            self.assertEqual(attention_script(layers, stage, 128), (original, []))
        self.assertEqual(attention_script(shifted(range(12)), None, 128)[0], original)
        for stage, blocks in [("prefix", range(6)), ("suffix", range(6, 12))]:
            layers = dict(reversed(list(shifted(blocks).items())))
            lines, operands = attention_script(layers, stage, 128)
            names = ", ".join(f"matmul{3*i+1}" for i in blocks)
            self.assertEqual(lines, [line.replace("layers={matmul*}", f"layers=[{names}]") for line in original])
            self.assertEqual(operands, [f"encoder/conv{i}" for i in blocks])
            check_position_operands(layers, operands)
            layers[operands[-1]]["quantization_params"]["signed_output"] = False
            with self.assertRaisesRegex(ValueError, "signed"):
                check_position_operands(layers, operands)

    def test_block10_residual_requires_wide_inputs(self):
        layers = {"encoder/ew_add5": {"type": "ew_add", "original_names": ["/layers.9/feed_forward/Add"]},
                  "encoder/ew_add6": {"type": "ew_add", "original_names": ["/layers.9/output/Add"]}}
        name = feed_forward_residual(layers, 10)
        self.assertEqual(name, "encoder/ew_add5")
        for params in ({}, {"precision_mode": "a8_w8_a16"}):
            layers[name]["quantization_params"] = params
            with self.assertRaisesRegex(ValueError, "16-bit"):
                check_residual(layers, name)
        layers[name]["quantization_params"] = {"precision_mode": "a16_w16_a16"}
        check_residual(layers, name)
        layers["encoder/ew_add7"] = layers[name]
        with self.assertRaisesRegex(ValueError, "one block 10"):
            feed_forward_residual(layers, 10)
        with self.assertRaisesRegex(ValueError, "one block 10"):
            feed_forward_residual({}, 10)
        for target, stage, wide in [("hailo8", "prefix", True), ("hailo10h", None, False)]:
            with self.assertRaisesRegex(ValueError, "requires wide"):
                compile_model(None, None, target, None, wide, segment=stage, residual_16=True)

    def test_block12_residual_is_separate_from_block10(self):
        layers = {"encoder/ew_add60": {"type": "ew_add", "original_names": ["/layers.9/feed_forward/Add"]},
                  "encoder/ew_add89": {"type": "ew_add", "original_names": ["/layers.11/output/Add"]}}
        with self.assertRaisesRegex(ValueError, "one block 12"):
            feed_forward_residual(layers, 12)
        layers["encoder/ew_add90"] = {"type": "ew_add", "original_names": ["/layers.11/feed_forward/Add"]}
        self.assertEqual(feed_forward_residual(layers, 12), "encoder/ew_add90")
        self.assertEqual(feed_forward_residual(layers, 10), "encoder/ew_add60")
        for target, stage, wide in [("hailo8", "prefix", True), ("hailo10h", None, False)]:
            with self.assertRaisesRegex(ValueError, "requires wide"):
                compile_model(None, None, target, None, wide, segment=stage, block12_residual_16=True)

    def test_prefix_residuals_require_matching_graph_and_target(self):
        for target, stage, wide in (("hailo8", "suffix", True), ("hailo8", "prefix", False),
                                    ("hailo10h", None, False), ("hailo10h", "10h-prefix", False),
                                    ("hailo8", "10h-prefix", True), ("hailo10h", "prefix", True)):
            with self.subTest(target=target, stage=stage, wide=wide), self.assertRaises(ValueError):
                compile_model(None, None, target, None, wide, segment=stage, prefix_precision="residual")
        with self.assertRaisesRegex(ValueError, "suffix"):
            compile_model(None, None, "hailo10h", None, True, segment="10h-prefix", residual_16=True)
        with self.assertRaisesRegex(ValueError, "first six"):
            feed_forward_script(encoder(12), prefix=True)
        with self.assertRaisesRegex(ValueError, "position operand"):
            attention_script(shifted(range(6)), None, 128)
        lines, operands = attention_script(shifted(range(6)), "10h-prefix", 128)
        self.assertEqual(lines, [line.format(calibset=128) for line in MODEL_SCRIPT])
        self.assertEqual(len(operands), 6)

    def test_prefix_path_uses_source_operations(self):
        layers = norm_path()
        self.assertEqual(len(layers), 21)
        self.assertEqual(prefix_path(layers | shifted(range(12)), "hailo10h"), list(layers))
        self.assertEqual(prefix_path(layers, "hailo8"), [k for k in layers if k != "encoder/words"])
        for name in layers:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    prefix_path({k: v for k, v in layers.items() if k != name}, "hailo10h")
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    prefix_path(layers | {"copy": layers[name]}, "hailo10h")
        with self.assertRaisesRegex(ValueError, "prefix precision"):
            compile_model(None, None, "hailo10h", None, True, prefix_precision="invalid")

    @patch.dict("sys.modules", hailo_sdk_client=SimpleNamespace(InferenceContext=SimpleNamespace(SDK_NATIVE="native")))
    def test_residuals_are_requested_and_checked_after_optimization(self):
        with (TemporaryDirectory() as tmp, patch("compile_deberta.translate") as translate,
              patch("compile_deberta.checked_graph", return_value=([], []))):
            root = Path(tmp)
            zeros = np.zeros((1, 2, 4), dtype=np.float32)
            np.savez(root / "frames.npz", word_rows=zeros, attn_bias=zeros.reshape(1, 2, 2, 2),
                     token_live=zeros, reference=zeros)
            for target, segment, layers, blocks, wide in (
                ("hailo10h", None, encoder(12), range(12), (10, 12)),
                ("hailo10h", None, encoder(12), range(12), (*range(1, 7), 10, 12)),
                ("hailo10h", "10h-prefix", encoder(6), range(6), range(1, 7)),
                ("hailo8", "prefix", six_blocks(0), range(6), range(1, 7)),
                ("hailo8", "suffix", six_blocks(6), range(6, 12), (10, 12)),
            ):
                layers = {k.replace("conv", "dense"): v for k, v in layers.items()} | shifted(blocks)
                for block in wide:
                    layers[f"encoder/add{block}"] = {
                        "type": "ew_add", "original_names": [f"/layers.{block - 1}/feed_forward/Add"],
                        "quantization_params": {"precision_mode": "a16_w16_a16"},
                    }
                options = dict(residual_16=10 in wide, block12_residual_16=12 in wide,
                               prefix_precision="residual" if 1 in wide else None)
                path = norm_path() if segment in ("prefix", "10h-prefix") else {}
                if path:
                    layers.update(path)
                    if target == "hailo8":
                        path.pop("encoder/words")
                    options["prefix_precision"] = "path"
                for narrow in (*wide, *path, None):
                    runner = translate.return_value = MagicMock()
                    runner.infer.return_value = zeros[:, None]
                    runner.get_hn_dict.return_value = {"layers": layers}
                    runner.compile.return_value = b"test"
                    out = root / f"{target}-{segment}-{len(wide)}-{narrow}"
                    args = (root / "encoder.onnx", root / "frames.npz", target, out, True)
                    options["segment"] = segment
                    if narrow:
                        name = narrow if narrow in path else f"encoder/add{narrow}"
                        params = layers[name]["quantization_params"]
                        params["precision_mode"] = "a8_w8_a16"
                        with self.assertRaisesRegex(ValueError, f"16-bit .*{name}"):
                            compile_model(*args, **options)
                        runner.compile.assert_not_called()
                        params["precision_mode"] = "a16_w16_a16"
                    else:
                        compile_model(*args, **options)
                        runner.compile.assert_called_once()
                    script = runner.load_model_script.call_args.args[0].splitlines()
                    if segment == "prefix":
                        self.assertFalse(any("quantization_param(words," in line for line in script))
                    for name in path:
                        directive = f"quantization_param({name.split('/')[-1]}, precision_mode=a16_w16)"
                        self.assertEqual(script.count(directive), 1)
                    for block in wide:
                        self.assertEqual(script.count(f"quantization_param(add{block}, precision_mode=a16_w16)"), 1)

    def test_reject_ambiguous_or_missing_products(self):
        layers = shifted(range(6))
        with self.assertRaisesRegex(ValueError, "position operand"):
            attention_script(layers, "suffix", 128)
        layers["encoder/duplicate"] = layers["encoder/matmul1"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            attention_script(layers, "prefix", 128)
        del layers["encoder/duplicate"], layers["encoder/matmul1"]
        with self.assertRaisesRegex(ValueError, "content scores"):
            attention_script(layers, "prefix", 128)
        layers["encoder/matmul0"]["input"].reverse()
        with self.assertRaisesRegex(ValueError, "position operand"):
            attention_script(layers, "prefix", 128)


class FeedForwardTest(unittest.TestCase):
    @patch.dict("sys.modules", hailo_sdk_client=SimpleNamespace(InferenceContext=SimpleNamespace(SDK_NATIVE="native")))
    def test_compiler_widens_the_multilingual_softmax_without_fixed_shifts(self):
        with (TemporaryDirectory() as tmp, patch("compile_deberta.translate") as translate,
              patch("compile_deberta.checked_graph", return_value=([], []))):
            root = Path(tmp)
            zeros = np.zeros((1, 2, 4), dtype=np.float32)
            np.savez(root / "frames.npz", word_rows=zeros, attn_bias=zeros.reshape(1, 2, 2, 2),
                     token_live=zeros, reference=zeros)
            runner = translate.return_value
            runner.infer.return_value = zeros[:, None]
            runner.compile.return_value = b"test"
            for blocks in (6, 12):
                runner.get_hn_dict.return_value = {"layers": encoder(blocks)}
                out = root / str(blocks)
                compile_model(root / "encoder.onnx", root / "frames.npz", "hailo10h", out, feed_forward_16=True)
                lines = (out / "model.alls").read_text().splitlines()
                self.assertEqual(lines[len(MODEL_SCRIPT):], feed_forward_script(encoder(blocks)))


    def test_projection_and_softmax_precision(self):
        for count in (6, 12):
            with self.subTest(blocks=count):
                lines = feed_forward_script(encoder(count))
                expected = projection_lines(count)
                if count == 12:
                    expected.append("quantization_param(ew_sub_softmax42, precision_mode=a16_w16)")
                self.assertEqual(lines[:-1], expected)
                self.assertEqual(lines[-1], SMALL_CONTEXT)
                if count == 6:
                    self.assertFalse(any("ew_sub_" in line for line in lines))

    def test_other_block_counts_and_gaps_are_rejected(self):
        for count in (0, 1, 5, 7, 8, 11, 13, 24):
            with self.subTest(blocks=count):
                with self.assertRaisesRegex(ValueError, "six or twelve"):
                    feed_forward_script(encoder(count))
        with self.assertRaisesRegex(ValueError, "six or twelve"):
            feed_forward_script({})
        gapped = encoder(6)
        for layer in gapped.values():
            layer["original_names"] = [s.replace("/layers.5/", "/layers.6/") for s in layer["original_names"]]
        with self.assertRaisesRegex(ValueError, "six or twelve"):
            feed_forward_script(gapped)
        # A Hailo-8 suffix is blocks 6-11. It must not pass as the six-block 10H recipe.
        suffix = encoder(6)
        for layer in suffix.values():
            renamed = []
            for source in layer["original_names"]:
                block, _, rest = source.removeprefix("/layers.").partition("/")
                renamed.append(f"/layers.{int(block) + 6}/{rest}")
            layer["original_names"] = renamed
        with self.assertRaisesRegex(ValueError, "six or twelve"):
            feed_forward_script(suffix)

    def test_one_projection_cannot_stand_in_for_both(self):
        for dropped in ("intermediate/dense", "feed_forward/dense"):
            with self.subTest(dropped=dropped):
                layers = encoder(12)
                for name, layer in list(layers.items()):
                    if any(f"/{dropped}/MatMul" in source for source in layer["original_names"]):
                        del layers[name]
                with self.assertRaisesRegex(ValueError, "two distinct"):
                    feed_forward_script(layers)
        add_only = encoder(6)
        for layer in add_only.values():
            if any(source.endswith("/feed_forward/dense/MatMul") for source in layer["original_names"]):
                layer["original_names"] = [s for s in layer["original_names"] if not s.endswith("MatMul")]
        with self.assertRaisesRegex(ValueError, "missing .*feed_forward"):
            feed_forward_script(add_only)

    def test_missing_final_softmax_is_rejected(self):
        layers = encoder(12)
        del layers["encoder/softmax42"]
        with self.assertRaisesRegex(ValueError, "final attention softmax"):
            feed_forward_script(layers)

    def test_final_subtraction_is_the_decomposed_block_eleven_softmax(self):
        layers = encoder(12)
        layers["encoder/softmax_early"] = {"type": "softmax", "original_names": ["/layers.0/Softmax"]}
        layers["encoder/softmax_late"] = {"type": "softmax", "original_names": ["/layers.5/Softmax"]}
        lines = feed_forward_script(layers)
        widened = [line for line in lines if "ew_sub_" in line]
        self.assertEqual(widened, ["quantization_param(ew_sub_softmax42, precision_mode=a16_w16)"])
        self.assertNotIn("softmax_early", "".join(lines))
        self.assertNotIn("softmax_late", "".join(lines))
        # The layer may be named like the last softmax and still be the wrong block.
        wrong = encoder(12)
        wrong["encoder/softmax42"] = {"type": "softmax", "original_names": ["/layers.5/Softmax"]}
        with self.assertRaisesRegex(ValueError, "final attention softmax"):
            feed_forward_script(wrong)
        nested = encoder(12)
        nested["encoder/softmax42"]["original_names"] = ["/layers.11/attention/Softmax"]
        with self.assertRaisesRegex(ValueError, "final attention softmax"):
            feed_forward_script(nested)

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
        layers["encoder/softmax_late"] = {"type": "softmax", "original_names": ["/layers.8/Softmax"]}
        self.assertEqual(segment_script("suffix", layers), [
            "quantization_param(ew_sub_softmax6, precision_mode=a16_w16)",
            SEGMENT_CONTEXT,
        ])
        with self.assertRaisesRegex(ValueError, "prefix blocks"):
            segment_script("prefix", layers)
        with self.assertRaisesRegex(ValueError, "both feed-forward"):
            segment_script("suffix", layers, wide=True)
        del layers["encoder/softmax4"]
        with self.assertRaisesRegex(ValueError, "suffix blocks"):
            segment_script("suffix", layers)

    def test_prefix_does_not_widen_a_softmax_subtraction(self):
        layers = {f"encoder/softmax{j}": {"type": "softmax", "original_names": [f"/layers.{j}/Softmax"]}
                  for j in range(6)}
        self.assertEqual(segment_script("prefix", layers), [SEGMENT_CONTEXT])
        with self.assertRaisesRegex(ValueError, "suffix blocks"):
            segment_script("suffix", layers)

    def test_wide_stage_checks_both_projections_and_only_block_eleven(self):
        suffix = six_blocks(6)
        suffix["encoder/softmax_late"] = {"type": "softmax", "original_names": ["/layers.9/Softmax"]}
        lines = segment_script("suffix", suffix, wide=True)
        self.assertEqual(
            [line for line in lines if "ew_sub_" in line],
            ["quantization_param(ew_sub_softmax11, precision_mode=a16_w16)"],
        )
        self.assertEqual(len([line for line in lines if line.startswith("quantization_param(conv")]), 12)
        self.assertEqual(lines[-1], SEGMENT_CONTEXT)
        self.assertNotIn("softmax_late", "".join(lines))
        self.assertNotIn("softmax6", "".join(lines))
        del suffix["encoder/conv2"]
        with self.assertRaisesRegex(ValueError, "both feed-forward"):
            segment_script("suffix", suffix, wide=True)
        prefix = six_blocks(0)
        prefix_lines = segment_script("prefix", prefix, wide=True)
        self.assertFalse(any("ew_sub_" in line for line in prefix_lines))
        self.assertEqual(len([line for line in prefix_lines if "precision_mode=a16_w16" in line]), 12)
        self.assertEqual(prefix_lines[-1], SEGMENT_CONTEXT)


class TargetTest(unittest.TestCase):
    def test_outlier_splitting_is_a_separate_recipe(self):
        for options in (dict(feed_forward_16=True), dict(segment="prefix"), dict(segment="suffix")):
            with self.assertRaisesRegex(ValueError, "outlier splitting"):
                compile_model(None, None, "hailo8", None, split=True, **options)

    def test_segment_and_mixed_precision_stay_on_their_devices(self):
        with self.assertRaisesRegex(ValueError, "Hailo-8"):
            compile_model(Path("model"), Path("frames"), "hailo10h", Path("out"), segment="suffix")
        with self.assertRaisesRegex(ValueError, "Hailo-8"):
            compile_model(Path("model"), Path("frames"), "hailo10h", Path("out"), True, segment="prefix")
        with self.assertRaisesRegex(ValueError, "Hailo-10H"):
            compile_model(Path("model"), Path("frames"), "hailo8", Path("out"), feed_forward_16=True)


if __name__ == "__main__":
    unittest.main()
