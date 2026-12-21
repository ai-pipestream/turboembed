"""Compile a fixed DeBERTa export with the target architecture's Hailo DFC.

Use the frames written by export_deberta.py --frames. Every calibration
example is checked against the original encoder before quantization.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify

from hef_compile import MODEL_SCRIPT


def translate(model, frames, target, directory):
    from hailo_sdk_client import ClientRunner
    from hailo_sdk_client.exposed_definitions import Dims

    inputs = ("word_rows", "attn_bias", "token_live")
    count = len(frames["reference"])
    if not count or any(len(frames[key]) != count for key in inputs):
        raise ValueError("expected one reference state tensor for every frame")
    graph, valid = simplify(str(model))
    if not valid:
        raise ValueError("ONNX simplification failed verification")
    path = directory / "encoder.onnx"
    onnx.save(graph, str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for i in range(count):
        feed = {key: frames[key][i : i + 1] for key in inputs}
        (actual,) = session.run(None, feed)
        reference = frames["reference"][i : i + 1]
        if actual.shape != reference.shape or not np.isfinite(reference).all():
            raise ValueError(f"invalid reference or output shape for frame {i}")
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-4, equal_nan=False)
    runner = ClientRunner(hw_arch=target)
    image = [Dims.BATCH, Dims.WIDTH, Dims.CHANNELS]
    runner.translate_onnx_model(str(path), "encoder", net_input_format={
        "word_rows": image, "attn_bias": [Dims.BATCH, Dims.GROUPS, Dims.WIDTH, Dims.CHANNELS],
        "token_live": image,
    })
    runner.save_har(str(directory / "parsed.har"))
    return runner


def feed_forward_script(layers):
    names = []
    for name, layer in layers.items():
        if layer["type"] != "conv":
            continue
        if any(part in source for source in layer.get("original_names", ())
               for part in ("/intermediate/dense/", "/feed_forward/dense/")):
            names.append(name.rsplit("/", 1)[-1])
    if len(names) != 12:
        raise ValueError(f"expected two feed-forward projections per block of DeBERTa small, found {len(names)}")
    return [f"quantization_param({name}, precision_mode=a16_w16)" for name in names] + [
        "context_switch_param(auto_partition_to_buckets=true, berkitizer_min_size=16, "
        "berkitizer_bucket_size=64, slotter_chances=3)"
    ]


BERT_RECIPE_GROUPS = {
    "a": (
        "pre_quantization_optimization(layer_norm_decomposition, equalization=disabled, "
        "bit_decomposition_mode=uniform_precision)",
        "quantization_param({ew_add*}, precision_mode=a16_w16)",
    ),
    "b": ("post_quantization_optimization(finetune, policy=enabled, batch_size=2)",),
    "c": (
        "allocator_param(enable_unite_soft_blocks_optimization=False, enable_automatic_wgq=fast, "
        "enable_automatic_features_chunks=True, automatic_l4_portals=False, automatic_ddr=False, "
        "automatic_reshapes=disabled, disable_row_per_cut=False, enable_auto_spatial_reshapes=True, "
        "enable_fixer=max_adjcents, enable_partial_row_buffers=disabled, enable_post_split_average_buffers=False, "
        "splitter_timeout=400, timeout=3600)",
        "resources_param(max_compute_16bit_utilization=1.0, max_compute_utilization=0.9, "
        "max_control_utilization=1.0, max_memory_utilization=0.85)",
        "context_switch_param(mode=enabled, slotter_chances=200, toposort_mode=pushdown)",
    ),
    "d": ("performance_param(compiler_optimization_level=1, optimize_for_batch=1)",),
}
RECIPE_ORDER = ("baseline", "a", "b", "c", "d")


def bert_recipe(group):
    if group not in RECIPE_ORDER:
        raise ValueError(f"unknown BERT recipe group {group}")
    lines = []
    for name in RECIPE_ORDER[1 : RECIPE_ORDER.index(group) + 1]:
        lines.extend(BERT_RECIPE_GROUPS[name])
    return lines


def compile_model(model, frames_path, target, directory, feed_forward_16=False, recipe_group="baseline",
                  translate_only=False):
    if feed_forward_16 and target != "hailo10h":
        raise ValueError("the mixed 16-bit recipe requires a Hailo-10H target")
    if feed_forward_16 and recipe_group in ("c", "d"):
        raise ValueError("feed-forward bucketing cannot be combined with the BERT context-switch recipe")
    os.environ.setdefault("USER", "turbo")
    directory.mkdir(parents=True, exist_ok=False)
    with np.load(frames_path, allow_pickle=False) as archive:
        frames = dict(archive)
    runner = translate(model, frames, target, directory)
    rows, bias, live = (frames[key] for key in ("word_rows", "attn_bias", "token_live"))
    count, seq, hidden = rows.shape
    inputs = {
        "encoder/input_layer1": rows.reshape(count, 1, seq, hidden),
        "encoder/input_layer2": bias.transpose(0, 2, 1, 3).reshape(count, 1, seq, -1),
        "encoder/input_layer3": live[:, None, :, :],
    }
    # A successful parse can still change a transpose or broadcasting rule.
    # Compare the DFC's floating-point graph before calibrating that graph.
    from hailo_sdk_client import InferenceContext
    with runner.infer_context(InferenceContext.SDK_NATIVE) as context:
        actual = np.asarray(runner.infer(context, inputs, batch_size=1))
    if actual.shape != (count, 1, seq, hidden):
        raise ValueError(f"unexpected DFC hidden-state shape {actual.shape}")
    np.testing.assert_allclose(actual[:, 0], frames["reference"], rtol=1e-3, atol=1e-3, equal_nan=False)
    np.save(directory / "native.npy", actual[:, 0])
    if translate_only:
        return
    lines = [line.format(calibset=count) for line in MODEL_SCRIPT]
    if feed_forward_16:
        lines.extend(feed_forward_script(runner.get_hn_dict()["layers"]))
    lines.extend(bert_recipe(recipe_group))
    script = "\n".join(lines)
    (directory / "model.alls").write_text(script)
    runner.load_model_script(script)
    runner.optimize(inputs)
    runner.save_har(str(directory / "quantized.har"))
    hef = runner.compile()
    (directory / "model.hef").write_bytes(hef)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("target", choices=["hailo8", "hailo10h"])
    parser.add_argument("output_directory", type=Path, help="new directory for intermediate stages and HEF")
    parser.add_argument("--feed-forward-16", action="store_true",
                        help="use 16-bit feed-forward projections in the six-block Hailo-10H encoder")
    parser.add_argument("--recipe-group", choices=RECIPE_ORDER, default="baseline",
                        help="add BERT recipe settings cumulatively through this group")
    parser.add_argument("--translate-only", action="store_true",
                        help="save DFC-native outputs and stop before model optimization")
    args = parser.parse_args()
    compile_model(args.model, args.frames, args.target, args.output_directory, args.feed_forward_16, args.recipe_group,
                  args.translate_only)
