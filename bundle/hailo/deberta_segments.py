"""Bind each compiled Hailo-8 stage to one split of the multilingual export."""
import json
from uuid import uuid4

from gliner_calibration_binding import digest


BLOCKS = {"prefix": [1, 6], "suffix": [7, 12]}


def checkpoint(manifest):
    source = manifest["model"]["source"]
    if (source["repository"].removeprefix("https://huggingface.co/") != "urchade/gliner_multi-v2.1" or
            source["commit"] != "443d26d654e0324125a96bebd8e796c14ff2efe6"):
        raise ValueError("expected the tested multilingual v2.1 checkpoint")
    (weights,) = [a for a in manifest["artifacts"] if a["format"] == "FORMAT_SAFETENSORS"]
    (name,) = weights["files"]
    (sha,) = [f["sha256"] for f in manifest["files"] if f["path"] == name]
    return {"checkpoint": source["commit"], "weights_sha256": sha}


def inputs(model, frames):
    return {"model_sha256": digest(model), "frames_sha256": digest(frames)}


def record_export(bundle, directory):
    source = checkpoint(json.loads((bundle / "manifest.json").read_text()))
    data = source | inputs(directory / "encoder.onnx", directory / "precise.npz")
    (directory / "encoder.onnx.json").write_text(json.dumps(data) + "\n")


def read_inputs(model, frames):
    path = model.with_suffix(model.suffix + ".json")
    if not path.exists():
        # Other diagnostic exports have no checkpoint binding. They can
        # still run on a device, but cannot be packaged as a pair.
        return None
    data = json.loads(path.read_text())
    if any(data.get(k) != v for k, v in inputs(model, frames).items()):
        raise ValueError("model or frames differ from the recorded DeBERTa export")
    return data


def record_split(export, directory):
    if export is None:
        return
    split = uuid4().hex
    for stage, blocks in BLOCKS.items():
        root = directory / stage
        data = inputs(root / "encoder.onnx", root / "frames.npz")
        data.update(export=export, split=split, blocks=blocks)
        (root / "encoder.onnx.json").write_text(json.dumps(data) + "\n")


def record_compilation(stage, target, data, hef):
    if data.get("blocks") != BLOCKS[stage] or target != "hailo8":
        raise ValueError("wrong DeBERTa stage or target for this split")
    receipt = data | {"target": target, "hef_sha256": digest(hef)}
    hef.with_suffix(".hef.json").write_text(json.dumps(receipt) + "\n")


def verify_segment(hef, checksum, stage, source):
    path = hef.with_suffix(".hef.json")
    if not path.is_file():
        raise ValueError(f"missing compiler record for {stage}")
    record = json.loads(path.read_text())
    export = record.get("export", {})
    split = record.get("split")
    if (record.get("blocks") != BLOCKS[stage] or record.get("target") != "hailo8"
            or record.get("hef_sha256") != checksum or not isinstance(split, str) or not split
            or any(export.get(k) != v for k, v in source.items())):
        raise ValueError(f"invalid compiler record for {stage}")
    return split, export
