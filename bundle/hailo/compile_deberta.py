"""Compile a fixed DeBERTa export with the target architecture's Hailo DFC.

Use the frames written by export_deberta.py --frames. Every calibration
example is checked against the original encoder before quantization.
"""
import argparse
import os
from pathlib import Path
import re

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify

import outliers
from hef_compile import CONTEXT_BUCKETS, MODEL_SCRIPT

# The MatMul of either feed-forward projection, in any block.
FEED_FORWARD = re.compile(r"/layers\.(\d+)/(?:intermediate|feed_forward)/dense/MatMul")

# How far a token's state may be from the original encoder's: export_deberta.py's rule.
STATE_TOLERANCE = 1e-4

# The graph's inputs, as export_deberta.py --frames records them.
INPUTS = ("word_rows", "attn_bias", "token_live")


def checked_graph(model, frames, path, split=False, centred=False):
    """Writes the simplified encoder to path, with split its loudest neurons
    in layers of their own and with centred what outliers.split makes of it,
    and refuses it unless it gives the original encoder's states on every
    frame. Returns the names of the nodes to keep at 16 bits, and those of the
    nodes that change a state in front of dense layers."""
    count = len(frames["reference"])
    if not count or any(len(frames[key]) != count for key in INPUTS):
        raise ValueError("expected one reference state tensor for every frame")
    feeds = [{key: frames[key][i : i + 1] for key in INPUTS} for i in range(count)]
    graph, valid = simplify(str(model))
    if not valid:
        raise ValueError("ONNX simplification failed verification")
    graph, wide, turned = outliers.split(graph, feeds, down=True, centred=centred) if split else (graph, [], [])
    onnx.save(graph, str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for i, feed in enumerate(feeds):
        (actual,) = session.run(None, feed)
        reference = frames["reference"][i : i + 1]
        if actual.shape != reference.shape or not np.isfinite(reference).all():
            raise ValueError(f"invalid reference or output shape for frame {i}")
        error = np.linalg.norm(actual - reference, axis=-1) / np.maximum(np.linalg.norm(reference, axis=-1), 1e-30)
        if not (error <= STATE_TOLERANCE).all():
            raise ValueError(f"frame {i}: a token's state is {error.max():.2g} of its length away from the original encoder's")
    return wide, turned


def translate(path, target, directory):
    from hailo_sdk_client import ClientRunner
    from hailo_sdk_client.exposed_definitions import Dims

    runner = ClientRunner(hw_arch=target)
    image = [Dims.BATCH, Dims.WIDTH, Dims.CHANNELS]
    runner.translate_onnx_model(str(path), "encoder", net_input_format={
        "word_rows": image, "attn_bias": [Dims.BATCH, Dims.GROUPS, Dims.WIDTH, Dims.CHANNELS],
        "token_live": image,
    })
    runner.save_har(str(directory / "parsed.har"))
    return runner


def feed_forward_script(layers):
    ops = ("intermediate/dense/MatMul", "feed_forward/dense/MatMul")
    expected = [f"/layers.{block}/{op}" for block in range(6) for op in ops]
    expected_sources = set(expected)
    projections = {}
    unexpected_sources = set()
    for name, layer in layers.items():
        for source in layer.get("original_names", ()):
            if not FEED_FORWARD.fullmatch(source):
                continue
            # Refuse exact projections outside the six blocks regardless of
            # the parsed layer type. Only conv layers are recipe targets.
            if source not in expected_sources:
                unexpected_sources.add(source)
            if layer["type"] != "conv":
                continue
            if source in projections:
                raise ValueError(f"duplicate feed-forward projection for {source}")
            projections[source] = name.rsplit("/", 1)[-1]
    missing = [source for source in expected if source not in projections]
    unexpected = sorted(unexpected_sources,
                        key=lambda source: (int(FEED_FORWARD.fullmatch(source)[1]), source))
    # The script follows block order, whatever order the graph lists its layers in.
    names = [projections[source] for source in expected if source in projections]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if missing or unexpected or repeated:
        raise ValueError(
            "expected distinct feed-forward projections in all six DeBERTa blocks: "
            f"missing {missing}, unexpected {unexpected}, found {len(projections.keys() | unexpected_sources)}, "
            f"repeated layer names {repeated}")
    return [f"quantization_param({name}, precision_mode=a16_w16)" for name in names] + [CONTEXT_BUCKETS]


def compile_model(model, frames_path, target, directory, feed_forward_16=False, split=False):
    if feed_forward_16 and target != "hailo10h":
        raise ValueError("the mixed 16-bit recipe requires a Hailo-10H target")
    os.environ.setdefault("USER", "turbo")
    directory.mkdir(parents=True, exist_ok=False)
    with np.load(frames_path, allow_pickle=False) as archive:
        frames = dict(archive)
    path = directory / "encoder.onnx"
    # What does not fit the formats of the Hailo-8 fits the Hailo-10H's.
    wide, turned = checked_graph(model, frames, path, split, target == "hailo8")
    runner = translate(path, target, directory)
    rows, bias, live = (frames[key] for key in INPUTS)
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
    if split:
        layers = runner.get_hn_dict()["layers"]
        lines += [*outliers.a16_lines(layers, wide), outliers.plain_states_line(layers, turned)]
        # The compiler of the Hailo-8 does not know this setting.
        if target == "hailo10h":
            lines.append(CONTEXT_BUCKETS)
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
    wide = parser.add_mutually_exclusive_group()
    wide.add_argument("--feed-forward-16", action="store_true",
                      help="use 16-bit feed-forward projections in the six-block Hailo-10H encoder")
    wide.add_argument("--outliers", choices=["keep", "split"], default="keep",
                      help="split: only the loudest neurons of each feed-forward block at 16 bits, in layers of their own")
    args = parser.parse_args()
    compile_model(args.model, args.frames, args.target, args.output_directory, args.feed_forward_16, args.outliers == "split")
