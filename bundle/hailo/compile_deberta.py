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
    blocks = set()
    projections = {}
    for name, layer in layers.items():
        for source in layer.get("original_names", ()):
            block, _, operation = source.removeprefix("/layers.").partition("/")
            if not source.startswith("/layers.") or not block.isdecimal():
                continue
            blocks.add(int(block))
            if layer["type"] != "conv" or operation not in ("intermediate/dense/MatMul", "feed_forward/dense/MatMul"):
                continue
            key = (int(block), operation)
            if key in projections:
                raise ValueError(f"duplicate feed-forward projection for {source}")
            projections[key] = name.rsplit("/", 1)[-1]
    if len(blocks) not in (6, 12) or blocks != set(range(len(blocks))):
        raise ValueError("expected six or twelve consecutive DeBERTa blocks")
    names = list(projections.values())
    if len(set(names)) != 2 * len(blocks):
        raise ValueError("expected two distinct feed-forward projections per DeBERTa block")
    # DFC 5.4 decomposes softmax before it applies quantization parameters.
    # In the multilingual checkpoint the last subtraction needs a nine-bit
    # shift. Address its decomposed layer, as the softmax itself is gone.
    if len(blocks) == 12:
        final = [name.rsplit("/", 1)[-1] for name, layer in layers.items()
                 if layer["type"] == "softmax" and "/layers.11/Softmax" in layer.get("original_names", ())]
        if len(final) != 1:
            raise ValueError("expected one final attention softmax in block 12")
        names.append(f"ew_sub_{final[0]}")
    return [f"quantization_param({name}, precision_mode=a16_w16)" for name in names] + [
        "context_switch_param(auto_partition_to_buckets=true, berkitizer_min_size=16, "
        "berkitizer_bucket_size=64, slotter_chances=3)"
    ]


def compile_model(model, frames_path, target, directory, feed_forward_16=False):
    if feed_forward_16 and target != "hailo10h":
        raise ValueError("the mixed 16-bit recipe requires a Hailo-10H target")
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
    lines = [line.format(calibset=count) for line in MODEL_SCRIPT]
    if feed_forward_16:
        lines.extend(feed_forward_script(runner.get_hn_dict()["layers"]))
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
                        help="use 16-bit feed-forward projections on Hailo-10H and the final softmax "
                             "subtraction for the twelve-block multilingual encoder")
    args = parser.parse_args()
    compile_model(args.model, args.frames, args.target, args.output_directory, args.feed_forward_16)
