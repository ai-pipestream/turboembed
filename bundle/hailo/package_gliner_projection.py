"""Package a calibrated projection for one sealed GLiNER Hailo encoder.

The new package preserves the source heads and includes the two calibrated
tensors in the core bundle. CPU and other device variants keep the original
projection. Run with turbo-bundle on PATH and safetensors/numpy installed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import load_file, save_file


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def projection(source, calibrated):
    original = load_file(source)
    fitted = load_file(calibrated)
    if original.keys() != fitted.keys():
        raise ValueError("calibrated and source heads must contain the same tensors")
    tensors = {}
    for name, base in original.items():
        value = fitted[name]
        if name in ("token_rep_layer.projection.weight", "token_rep_layer.projection.bias"):
            if value.dtype != np.float32 or value.shape != base.shape or not np.isfinite(value).all():
                raise ValueError(f"invalid calibrated tensor {name}")
            tensors[name.rsplit(".", 1)[1]] = value
        elif value.dtype != base.dtype or not np.array_equal(value, base):
            raise ValueError(f"calibration changed another tensor: {name}")
    if set(tensors) != {"weight", "bias"}:
        raise ValueError("expected both GLiNER projection tensors")
    return tensors


def package(source, artifact, calibrated, destination, verify):
    if destination.exists() or destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("choose a new destination outside the source package")
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        out = Path(staging) / "package"
        shutil.copytree(source, out)
        subprocess.run([verify, "gliner-verify", out], check=True)
        tensors = projection(out / "heads.safetensors", calibrated)
        core = out / "encoder-bundle"
        manifest = core / "manifest.json"
        m = json.loads(manifest.read_text())
        matches = [a for a in m["artifacts"] if a["name"] == artifact and a["format"] == "FORMAT_HEF"]
        if len(matches) != 1 or len(matches[0]["files"]) != 1:
            raise ValueError(f"expected one sealed HEF for artifact {artifact}")
        hef_hash = digest(core / matches[0]["files"][0])
        path = f"hailo/gliner-projections/{hef_hash}/{digest(out / 'heads.safetensors')}.safetensors"
        sidecar = core / path
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, sidecar)
        m["files"] = [f for f in m["files"] if f["path"] != path]
        m["files"].append({"path": path, "size": sidecar.stat().st_size, "sha256": digest(sidecar)})
        manifest.write_text(json.dumps(m, indent=2))
        seal = out / "encoder-seal.json"
        info = json.loads(seal.read_text())
        info["bundle_manifest_sha256"] = digest(manifest)
        seal.write_text(json.dumps(info, indent=2))
        subprocess.run([verify, "gliner-verify", out], check=True)
        os.rename(out, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("artifact", help="HEF artifact name from the source core manifest")
    parser.add_argument("calibrated_heads", type=Path)
    parser.add_argument("new_directory", type=Path)
    parser.add_argument("--verifier", default="turbo-bundle")
    args = parser.parse_args()
    package(args.source, args.artifact, args.calibrated_heads, args.new_directory, args.verifier)
