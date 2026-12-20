"""Export and check a static DeBERTa-v2 encoder in the offline reference image.

Run from the repository root as python -m bundle.reference.deberta_ir BUNDLE OUT --seq 256.
The receipt covers OpenVINO CPU only. The Windows NPU must compile the saved IR separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import openvino as ov
from safetensors.numpy import load_file
import torch
from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position

from bundle.hailo.export_deberta import load_encoder, verified
from . import onnx_to_openvino_ir as ir


class StaticEncoder(torch.nn.Module):
    def __init__(self, model, seq):
        super().__init__()
        self.model = model
        shape = torch.empty(1, seq, 1)
        buckets = build_relative_position(shape, shape, bucket_size=model.config.position_buckets,
                                          max_position=model.encoder.max_relative_positions)
        self.register_buffer("buckets", buckets)

    def forward(self, input_ids, attention_mask):
        hidden = self.model.embeddings(input_ids, mask=attention_mask)
        return self.model.encoder(hidden, attention_mask, relative_pos=self.buckets,
                                  output_hidden_states=False).last_hidden_state


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_graph(graph, cfg, seq):
    if graph.is_dynamic() or len(graph.inputs) != 2 or len(graph.outputs) != 1:
        raise ValueError("expected two fixed inputs and one fixed output")
    if {port.any_name for port in graph.inputs} != {"input_ids", "attention_mask"}:
        raise ValueError("expected token ids and attention mask")
    for port in graph.inputs:
        if list(port.shape) != [1, seq] or port.element_type != ov.Type.i32:
            raise ValueError("expected fixed I32 [1, seq] inputs")
    port = graph.output()
    if list(port.shape) != [1, seq, cfg.hidden_size] or port.element_type != ov.Type.f16:
        raise ValueError("expected fixed F16 [1, seq, hidden] output")
    gathers = [node for node in graph.get_ordered_ops() if node.get_type_name() == "GatherElements"]
    if len(gathers) != 2 * cfg.num_hidden_layers or any(
        node.input_value(1).get_node().get_type_name() != "Constant" for node in gathers
    ):
        raise ValueError("expected constant c2p and p2c gather indices in every layer")


def metrics(expected, actual):
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("hidden states differ in shape or contain nonfinite values")
    a, b = expected.astype(np.float64), actual.astype(np.float64)
    norms = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(norms == 0):
        raise ValueError("zero hidden state on a live row")
    worst = float(np.abs(a - b).max())
    lowest = float(((a * b).sum(axis=-1) / norms).min())
    # Existing real-device GLiNER row gates (analysis/gliner/tests/real_device.rs).
    if worst >= 0.025 or lowest < 0.99999:
        raise ValueError(f"hidden states differ: max abs {worst}, min cosine {lowest}")
    return {"max_abs": worst, "min_cosine": lowest}


def check_rows(model, compiled, reference, seq):
    # Replay the bundle's packed IDs. Longer cases exercise a full frame.
    checks = []
    for ids, length in zip(reference["ids"], reference["lengths"], strict=True):
        if not 1 <= length <= len(ids):
            raise ValueError("invalid reference length")
        n = min(int(length), seq)
        tokens = np.array(ids[:n], dtype=np.int32)[None, :]
        expected = model(input_ids=torch.from_numpy(tokens),
                         attention_mask=torch.ones(1, n, dtype=torch.int32)).last_hidden_state.numpy()
        inputs = {"input_ids": np.pad(tokens, ((0, 0), (0, seq - n))),
                  "attention_mask": (np.arange(seq)[None, :] < n).astype(np.int32)}
        actual = compiled(inputs)[0]
        checks.append({"length": n, **metrics(expected, actual[:, :n])})
    lengths = {row["length"] for row in checks}
    if seq not in lengths or len(lengths) < 2:
        raise ValueError("need both padded and full reference cases")
    return checks


@torch.no_grad()
def export(bundle, out, seq):
    if out.exists():
        raise FileExistsError(out)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if not 2 <= seq <= min(manifest["embed"]["max_seq"], manifest["architecture"]["max_positions"]):
        raise ValueError("fixed sequence outside bundle limits")
    reference = load_file(verified(bundle, manifest, manifest["reference"]["file"]))
    model = load_encoder(bundle, manifest)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        root = Path(work)
        onnx = root / "encoder.onnx"
        example = torch.ones(1, seq, dtype=torch.int32)
        torch.onnx.export(StaticEncoder(model, seq).eval(), (example, example.clone()), str(onnx),
                          input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
                          opset_version=17, dynamo=False)
        graph = ov.convert_model(str(onnx))
        ir.lower_above_max_opset(graph, ir.DEFAULT_MAX_OPSET)
        saved = root / "ir"
        saved.mkdir()
        xml = saved / "model.xml"
        # Preserve checkpoint weights, rounding only at the Result on the CPU preflight.
        ov.save_model(ir.f16_outputs(graph), str(xml), compress_to_fp16=False)
        highest = ir.refuse_above(xml, ir.DEFAULT_MAX_OPSET)
        ir.refuse_output_precision(xml, ir.OUTPUT_PRECISION)
        loaded = ov.Core().read_model(str(xml))
        validate_graph(loaded, model.config, seq)
        cpu = ov.compile_model(loaded, "CPU", ir.CHECK_COMPILE)
        checks = check_rows(model, cpu, reference, seq)
        receipt = {
            "device": "CPU", "openvino": ov.get_version(), "model": manifest["model"]["id"],
            "manifest_sha256": digest(manifest_path), "fixed_batch": 1, "fixed_seq": seq,
            "highest_opset": highest, "xml_sha256": digest(xml), "bin_sha256": digest(xml.with_suffix(".bin")),
            "cases": checks,
        }
        (saved / "cpu.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        saved.rename(out)
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seq", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.bundle, args.out, args.seq)))
