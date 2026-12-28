"""Compile a fixed DeBERTa export with the target architecture's Hailo DFC.

Use the frames written by export_deberta.py --frames. Every calibration
example is checked against the original encoder before quantization.
"""
import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify

import outliers
from deberta_segments import read_inputs, record_compilation
from hef_compile import CONTEXT_BUCKETS, MODEL_SCRIPT

# The MatMul of either feed-forward projection, in any block.
FEED_FORWARD = re.compile(r"/layers\.(\d+)/(?:intermediate|feed_forward)/dense/MatMul")

# How far a token's state may be from the original encoder's: export_deberta.py's rule.
STATE_TOLERANCE = 1e-4

# The graph's inputs, as export_deberta.py --frames records them.
INPUTS = ("word_rows", "attn_bias", "token_live")


def attention_script(layers, segment, count):
    """Keep DFC 3 from treating the signed relative scores as unsigned."""
    lines = [line.format(calibset=count) for line in MODEL_SCRIPT]
    if not any("/shifts." in source for layer in layers.values() for source in layer.get("original_names", ())):
        return lines, []

    # The fixed-shift export has three dynamic products per block: the
    # positional transpose, content scores and value mixing, in that order.
    products = {}
    for name, layer in layers.items():
        if layer["type"] != "matmul":
            continue
        for source in layer.get("original_names", ()):
            if source in products:
                raise ValueError(f"duplicate fixed-shift product {source}")
            products[source] = name
    blocks = {None: range(12), "prefix": range(6), "10h-prefix": range(6), "suffix": range(6, 12)}[segment]
    content, operands = [], []
    for block in blocks:
        root = f"/layers.{block}/"
        transpose = layers.get(products.get(root + "MatMul"), {})
        inputs = transpose.get("input", ())
        operand = layers.get(inputs[1], {}) if len(inputs) == 2 else {}
        if root + "p2c/MatMul_1" not in operand.get("original_names", ()):
            raise ValueError(f"missing fixed-shift position operand in block {block}")
        operands.append(inputs[1])
        query_key = products.get(root + "MatMul_1")
        if not query_key or query_key in {products[root + "MatMul"], products.get(root + "MatMul_2")}:
            raise ValueError(f"missing fixed-shift content scores in block {block}")
        content.append(query_key.rsplit("/", 1)[-1])
    if len(set(content)) != len(blocks) or len(set(operands)) != len(blocks):
        raise ValueError("expected distinct fixed-shift products for each block")
    if segment in ("prefix", "suffix"):
        # The wildcard also corrects the identity product in DFC 3.34.
        # Its unsigned input then clips at 127 before transposing.
        wildcard = "layers={matmul*}"
        if sum(line.count(wildcard) for line in lines) != 1:
            raise ValueError("expected one matmul correction rule")
        lines = [line.replace(wildcard, f"layers=[{', '.join(content)}]") for line in lines]
    return lines, operands


def check_position_operands(layers, operands):
    for name in operands:
        if not layers.get(name, {}).get("quantization_params", {}).get("signed_output"):
            raise ValueError(f"expected signed fixed-shift position scores from {name}")


def feed_forward_residual(layers, block):
    """Identify the add that otherwise requantizes both 16-bit branches to eight bits."""
    adds = [name for name, layer in layers.items() if layer["type"] == "ew_add"
            and f"/layers.{block - 1}/feed_forward/Add" in layer.get("original_names", ())]
    if len(adds) != 1:
        raise ValueError(f"expected one block {block} feed-forward residual addition")
    return adds[0]


def prefix_path(layers, target):
    """Keep normalized states wide through the skip connections of blocks 1-6."""
    expected = {("normalization", "/embedding_norm/LayerNormalization"), ("ew_mult", "/Mul")}
    # The Hailo-8 input layout conversion rejects 16-bit word rows during mapping.
    if target == "hailo10h":
        expected.add(("input_layer", "word_rows"))
    for block in range(6):
        root = f"/layers.{block}/"
        expected.add(("ew_add", root + "output/Add"))
        for branch in ("output", "feed_forward"):
            expected.add(("normalization", root + branch + "/LayerNorm/LayerNormalization"))
    found = {}
    for name, layer in layers.items():
        for source in layer.get("original_names", ()):
            key = (layer["type"], source)
            if key in expected:
                if key in found:
                    raise ValueError(f"duplicate prefix operation {source}")
                found[key] = name
    if set(found) != expected or len(set(found.values())) != len(expected):
        raise ValueError("expected distinct input, mask, normalization and attention additions in the prefix")
    return list(found.values())


def check_residual(layers, name):
    precision = layers.get(name, {}).get("quantization_params", {}).get("precision_mode")
    if precision != "a16_w16_a16":
        raise ValueError(f"expected a 16-bit feed-forward residual addition at {name}")


def segment_script(stage, layers, wide=False):
    indices = set()
    final = []
    projections = {}
    for name, layer in layers.items():
        for source in layer.get("original_names", ()):
            block, _, op = source.removeprefix("/layers.").partition("/")
            # The shared attention mask in the suffix retains a block-zero name.
            if source.startswith("/layers.") and block.isdecimal() and op == "Softmax" and layer["type"] == "softmax":
                indices.add(int(block))
            if wide and source.startswith("/layers.") and block.isdecimal() and layer["type"] == "conv" and op in (
                    "intermediate/dense/MatMul", "feed_forward/dense/MatMul"):
                key = (int(block), op)
                if key in projections:
                    raise ValueError(f"duplicate six-block projection {source}")
                projections[key] = name.rsplit("/", 1)[-1]
            if source == "/layers.11/Softmax" and layer["type"] == "softmax":
                final.append(name.rsplit("/", 1)[-1])
    expected = {"prefix": set(range(6)), "suffix": set(range(6, 12))}
    if indices != expected[stage] or len(final) != int(stage == "suffix"):
        raise ValueError(f"expected the six {stage} blocks and their original softmax names")
    if wide and (len(set(projections.values())) != 12 or {i for i, _ in projections} != expected[stage]):
        raise ValueError("expected both feed-forward projections in every compiled block")
    names = [f"ew_sub_{name}" for name in final] + list(projections.values())
    return [f"quantization_param({name}, precision_mode=a16_w16)" for name in names] + [
        "context_switch_param(mode=enabled, slotter_chances=6)"
    ]


def checked_graph(model, frames, path, split=False, centred=False, segment=None):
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
    multilingual = any(node.name.startswith("/layers.11/") for node in graph.graph.node)
    diagnostics = []
    for i, feed in enumerate(feeds):
        (actual,) = session.run(None, feed)
        reference = frames["reference"][i : i + 1]
        if actual.shape != reference.shape or not np.isfinite(reference).all():
            raise ValueError(f"invalid reference or output shape for frame {i}")
        error = np.linalg.norm(actual - reference, axis=-1) / np.maximum(np.linalg.norm(reference, axis=-1), 1e-30)
        if not (error <= STATE_TOLERANCE).all():
            raise ValueError(f"frame {i}: a token's state is {error.max():.2g} of its length away from the original encoder's")
        if segment == "suffix":
            # This explicit experiment has a double-precision reference. Record
            # every failure of the usual per-component criterion as well.
            delta = np.abs(actual - reference)
            relative = np.linalg.norm(delta, axis=-1) / np.maximum(1e-9, np.linalg.norm(reference, axis=-1))
            if not np.isfinite(relative).all() or relative.max() >= 1e-4:
                raise ValueError(f"experimental suffix failed relative row comparison at frame {i}")
            diagnostics.append([float(delta.max()), float(relative.max()),
                                int((delta > 1e-4 + 1e-4 * np.abs(reference)).sum())])
        elif segment or multilingual:
            np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-4, equal_nan=False)
    if diagnostics:
        (path.parent / "ort-drift.json").write_text(json.dumps(diagnostics) + "\n")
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


def feed_forward_script(layers, *, blocks=6):
    ops = ("intermediate/dense/MatMul", "feed_forward/dense/MatMul")
    expected = [f"/layers.{block}/{op}" for block in range(blocks) for op in ops]
    expected_sources = set(expected)
    projections = {}
    unexpected_sources = set()
    for name, layer in layers.items():
        for source in layer.get("original_names", ()):
            if not FEED_FORWARD.fullmatch(source):
                continue
            # Refuse exact projections outside the expected blocks regardless of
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
            ("expected distinct feed-forward projections in all six DeBERTa blocks: " if blocks == 6 else
             "expected two distinct feed-forward projections per DeBERTa block: ") +
            f"missing {missing}, unexpected {unexpected}, found {len(projections.keys() | unexpected_sources)}, "
            f"repeated layer names {repeated}")
    return [f"quantization_param({name}, precision_mode=a16_w16)" for name in names] + [CONTEXT_BUCKETS]


def experimental_feed_forward_script(layers, *, prefix=False):
    blocks = set()
    for layer in layers.values():
        for source in layer.get("original_names", ()):
            match = re.match(r"/layers\.(\d+)/", source)
            if match:
                blocks.add(int(match[1]))
    if len(blocks) not in (6, 12) or blocks != set(range(len(blocks))):
        raise ValueError("expected six or twelve consecutive DeBERTa blocks")
    if prefix and len(blocks) != 6:
        raise ValueError("expected only the first six blocks in the 10H prefix")
    lines = feed_forward_script(layers, blocks=len(blocks))
    # DFC 5.4 decomposes softmax before it applies quantization parameters.
    # In the multilingual checkpoint the last subtraction needs a nine-bit
    # shift. Address its decomposed layer, as the softmax itself is gone.
    if len(blocks) == 12:
        final = [name.rsplit("/", 1)[-1] for name, layer in layers.items()
                 if layer["type"] == "softmax" and "/layers.11/Softmax" in layer.get("original_names", ())]
        if len(final) != 1:
            raise ValueError("expected one final attention softmax in block 12")
        lines.insert(-1, f"quantization_param(ew_sub_{final[0]}, precision_mode=a16_w16)")
    return lines


def compile_model(model, frames_path, target, directory, feed_forward_16=False, split=False, *, segment=None,
                  residual_16=False, block12_residual_16=False, prefix_precision=None):
    if split and (feed_forward_16 or segment):
        raise ValueError("outlier splitting cannot be combined with a wide recipe or an experimental stage")
    ten_prefix = segment == "10h-prefix"
    if ten_prefix and (target != "hailo10h" or not feed_forward_16):
        raise ValueError("the experimental 10H prefix requires wide feed-forward layers on Hailo-10H")
    if segment and not ten_prefix and (segment not in {"prefix", "suffix"} or target != "hailo8"):
        raise ValueError("the experimental six-block stages require a Hailo-8")
    if feed_forward_16 and not segment and target != "hailo10h":
        raise ValueError("the mixed 16-bit recipe requires a Hailo-10H target")
    wide_blocks = [block for block, enabled in ((10, residual_16), (12, block12_residual_16)) if enabled]
    if wide_blocks and (not feed_forward_16 or segment in ("prefix", "10h-prefix")):
        raise ValueError("a wide residual requires wide feed-forward layers and a graph containing the suffix")
    if prefix_precision is not None:
        if prefix_precision not in ("residual", "path"):
            raise ValueError("expected residual or path for prefix precision")
        if not feed_forward_16 or segment == "suffix":
            raise ValueError("wide prefix residuals require wide feed-forward layers and the first six blocks")
        wide_blocks = list(range(1, 7)) + wide_blocks
    binding = read_inputs(model, frames_path) if segment in ("prefix", "suffix") else None
    os.environ.setdefault("USER", "turbo")
    directory.mkdir(parents=True, exist_ok=False)
    with np.load(frames_path, allow_pickle=False) as archive:
        frames = dict(archive)
    path = directory / "encoder.onnx"
    # What does not fit the formats of the Hailo-8 fits the Hailo-10H's.
    wide, turned = checked_graph(model, frames, path, split, target == "hailo8", segment)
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
    layers = runner.get_hn_dict()["layers"]
    lines, operands = attention_script(layers, segment, count)
    if segment and not ten_prefix:
        lines.extend(segment_script(segment, layers, feed_forward_16))
    elif feed_forward_16 and (ten_prefix or operands or any(
            "/layers.11/Softmax" in layer.get("original_names", ()) for layer in layers.values())):
        lines.extend(experimental_feed_forward_script(layers, prefix=ten_prefix))
    elif feed_forward_16:
        lines.extend(feed_forward_script(layers))
    if (wide_blocks or ten_prefix) and not operands:
        raise ValueError("the residual trial requires fixed shifts")
    residuals = [feed_forward_residual(layers, block) for block in wide_blocks]
    if len(set(residuals)) != len(residuals):
        raise ValueError("expected distinct feed-forward residual additions")
    path = prefix_path(layers, target) if prefix_precision == "path" else []
    for name in residuals + path:
        lines.append(f"quantization_param({name.rsplit('/', 1)[-1]}, precision_mode=a16_w16)")
    if split:
        lines += [*outliers.a16_lines(layers, wide), outliers.plain_states_line(layers, turned)]
        # The compiler of the Hailo-8 does not know this setting.
        if target == "hailo10h":
            lines.append(CONTEXT_BUCKETS)
    script = "\n".join(lines)
    (directory / "model.alls").write_text(script)
    runner.load_model_script(script)
    runner.optimize(inputs)
    runner.save_har(str(directory / "quantized.har"))
    if operands:
        optimized = runner.get_hn_dict()["layers"]
        check_position_operands(optimized, operands)
        for residual in residuals:
            check_residual(optimized, residual)
        for name in path:
            if optimized.get(name, {}).get("quantization_params", {}).get("precision_mode") != "a16_w16_a16":
                raise ValueError(f"expected a 16-bit prefix operation at {name}")
    hef = runner.compile()
    (directory / "model.hef").write_bytes(hef)
    if binding is not None:
        record_compilation(segment, target, binding, directory / "model.hef")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("target", choices=["hailo8", "hailo10h"])
    parser.add_argument("output_directory", type=Path, help="new directory for intermediate stages and HEF")
    wide = parser.add_mutually_exclusive_group()
    wide.add_argument("--outliers", choices=["keep", "split"], default="keep",
                      help="split: only the loudest neurons of each feed-forward block at 16 bits, in layers of their own")
    wide.add_argument("--feed-forward-16", action="store_true",
                        help="widen feed-forward projections on Hailo-10H or a split Hailo-8 stage, and the final softmax "
                             "subtraction for the twelve-block multilingual encoder")
    parser.add_argument("--block10-residual-16", action="store_true",
                        help="experimental fixed-shift S32 trial with wide block 10 residual inputs")
    parser.add_argument("--block12-residual-16", action="store_true",
                        help="experimental fixed-shift S32 trial with wide block 12 residual inputs")
    parser.add_argument("--prefix-precision", choices=("residual", "path"),
                        help="widen feed-forward additions in the first six fixed-shift blocks. The path trial "
                             "also widens the embedding mask, normalizations, attention additions and 10H word input")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--experimental-hailo8-segment", dest="segment", choices=("prefix", "suffix"),
                       help="compile a stage from split_deberta_h8.py, without qualifying the checkpoint")
    stage.add_argument("--experimental-hailo10h-prefix", dest="segment", action="store_const", const="10h-prefix",
                       help="isolate the first six fixed-shift blocks with Hailo-10H matrix correction")
    args = parser.parse_args()
    compile_model(args.model, args.frames, args.target, args.output_directory, args.feed_forward_16,
                  args.outliers == "split", segment=args.segment, residual_16=args.block10_residual_16,
                  block12_residual_16=args.block12_residual_16, prefix_precision=args.prefix_precision)
