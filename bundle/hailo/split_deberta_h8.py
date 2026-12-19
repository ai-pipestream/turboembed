"""Split the experimental multilingual S32 export into two Hailo-8 encoder stages.

Pass the full ONNX graph and the same word rows, masks, attention bias and
high-precision reference states used for the unsplit multilingual trial.
Both emitted ONNX graphs preserve the three-input Hailo calling convention.
This is a diagnostic export. It cannot qualify a checkpoint for the zoo.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.utils import Extractor
import onnxruntime as ort

from deberta_segments import read_inputs, record_split


def split(model, frames, output):
    export = read_inputs(model, frames)
    graph = onnx.load(model)
    names = [v.name for v in graph.graph.input]
    if names != ["word_rows", "attn_bias", "token_live"] or len(graph.graph.output) != 1:
        raise ValueError("expected a three-input DeBERTa graph with one hidden-state output")
    last = {f"/layers.{i}/feed_forward/LayerNorm/LayerNormalization" for i in range(12)}
    cuts = {n.name: n.output[0] for n in graph.graph.node if n.name in last}
    if set(cuts) != last:
        raise ValueError("expected all twelve multilingual encoder blocks")
    mid = cuts["/layers.5/feed_forward/LayerNorm/LayerNormalization"]
    end = graph.graph.output[0].name
    if mid not in {v.name for v in graph.graph.value_info}:
        graph.graph.value_info.append(helper.make_tensor_value_info(mid, TensorProto.FLOAT, [1, 32, 768]))
    extraction = Extractor(graph)
    first = extraction.extract_model(names, [mid])
    second = extraction.extract_model([mid, *names[1:]], [end])
    for v in second.graph.input:
        if v.name == mid:
            v.name = names[0]
    for n in second.graph.node:
        for i, name in enumerate(n.input):
            if name == mid:
                n.input[i] = names[0]
    output.mkdir(exist_ok=False)
    sessions = []
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    for label, segment in zip(("prefix", "suffix"), (first, second)):
        path = output / label
        path.mkdir()
        onnx.checker.check_model(segment)
        onnx.save(segment, path / "encoder.onnx")
        sessions.append(ort.InferenceSession(str(path / "encoder.onnx"), options, providers=["CPUExecutionProvider"]))
    with np.load(frames, allow_pickle=False) as archive:
        data = {name: archive[name] for name in [*names, "reference"]}
    count = len(data["reference"])
    shapes = ((32, 768), (12, 32, 32), (32, 768), (32, 768))
    if not count or any(data[key].shape != (count, *shape) for key, shape in zip([*names, "reference"], shapes)):
        raise ValueError("expected fixed S32 inputs and 768 output values per token")
    intermediate = np.empty_like(data["word_rows"])
    maximum = 0.
    for i in range(count):
        feed = {k: data[k][i:i + 1] for k in names}
        (hidden,) = sessions[0].run(None, feed)
        intermediate[i] = hidden[0]
        feed[names[0]] = hidden
        (output_rows,) = sessions[1].run(None, feed)
        truth = data["reference"][i:i + 1]
        if output_rows.shape != truth.shape or not np.isfinite(hidden).all():
            raise ValueError(f"invalid intermediate or final states in frame {i}")
        ratios = np.linalg.norm(output_rows - truth, axis=-1) / np.maximum(1e-9, np.linalg.norm(truth, axis=-1))
        if not np.isfinite(ratios).all() or ratios.max() >= 1e-4:
            raise ValueError(f"split encoder does not reproduce reference rows in frame {i}")
        maximum = max(maximum, float(ratios.max()))
    np.savez(output / "prefix/frames.npz", **(data | {"reference": intermediate}))
    np.savez(output / "suffix/frames.npz", **(data | {names[0]: intermediate}))
    record_split(export, output)
    (output / "reconstruction.json").write_text(json.dumps({
        "frames": count, "max_relative_row_error": maximum, "blocks_per_segment": [6, 6],
    }) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("model", "frames", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    split(args.model, args.frames, args.output)
