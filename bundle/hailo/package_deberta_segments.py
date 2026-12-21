"""Add two ordered, experimental Hailo-8 HEFs to a copy of the multilingual GLiNER package."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from deberta_segments import checkpoint, verify_segment
from gliner_calibration_binding import digest, ordered_digest


def package(source, prefix, suffix, destination, verifier):
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("choose a new destination outside the source package")
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        out = Path(stage) / "package"
        shutil.copytree(source, out)
        subprocess.run([verifier, "gliner-verify", out], check=True)
        core = out / "encoder-bundle"
        manifest = core / "manifest.json"
        data = json.loads(manifest.read_text())
        weights = [a["name"] for a in data["artifacts"] if a["format"] == "FORMAT_SAFETENSORS"]
        if len(weights) != 1 or any(a["format"] == "FORMAT_HEF_PAIR" for a in data["artifacts"]):
            raise ValueError("expected a source package with one set of host weights and no HEF pair")
        identity = checkpoint(data)
        names, parts, records = [], [], []
        for stage, path in [("prefix", prefix), ("suffix", suffix)]:
            name = f"hailo/{stage}.hef"
            target = core / name
            if target.exists() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"invalid or existing HEF file for {name}")
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, target)
            checksum = digest(target)
            records.append(verify_segment(path, checksum, stage, identity))
            data["files"].append({"path": name, "size": target.stat().st_size, "sha256": checksum})
            names.append(name)
            parts.append(checksum)
        if records[0] != records[1]:
            raise ValueError("expected both compiled stages from the same split")
        a = {"name": "hef-hailo8-s32-pair", "format": "FORMAT_HEF_PAIR", "files": names,
             "backends": ["hailo"], "target": "hailo8", "fixed_seq": 32, "fixed_batch": 1,
             "compute_dtype": "DTYPE_I8", "graph_input": "INPUT_EMBEDDINGS",
             "graph_output": "OUTPUT_HIDDEN_STATES", "host_weights": weights[0]}
        data["artifacts"].append(a)
        manifest.write_text(json.dumps(data, indent=2) + "\n")
        seal = out / "encoder-seal.json"
        info = json.loads(seal.read_text())
        info["bundle_manifest_sha256"] = digest(manifest)
        fields = ("name", "format", "backends", "target", "fixed_seq", "fixed_batch")
        info["artifacts"].append({key: a[key] for key in fields} | {"sha256": ordered_digest(parts)})
        seal.write_text(json.dumps(info, indent=2) + "\n")
        subprocess.run([verifier, "gliner-verify", out], check=True)
        os.rename(out, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "prefix", "suffix", "destination"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--verifier", default="turbo-bundle")
    args = parser.parse_args()
    package(args.source, args.prefix, args.suffix, args.destination, args.verifier)
