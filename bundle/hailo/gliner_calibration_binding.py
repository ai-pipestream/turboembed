"""Digests that link a capture and fitted projection to their inputs."""
import hashlib
import json


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def ordered_digest(parts):
    if len(parts) != 2 or len(set(parts)) != 2:
        raise ValueError("expected two distinct HEF digests")
    return hashlib.sha256("".join(parts).encode("ascii")).hexdigest()


def capture_receipt(path):
    return path.with_suffix(path.suffix + ".json")


def captured_hef(path):
    receipt = capture_receipt(path)
    if not receipt.is_file():
        raise ValueError("missing Hailo capture receipt")
    info = json.loads(receipt.read_text())
    hef = info.get("hef_sha256", "")
    if (not isinstance(hef, str) or len(hef) != 64 or any(c not in "0123456789abcdef" for c in hef)
            or info.get("states_sha256") != digest(path)):
        raise ValueError("invalid Hailo capture receipt or states digest")
    return hef


def check_fit(metadata, hef, heads):
    if metadata.get("hef_sha256") != hef:
        raise ValueError("calibrated projection HEF digest does not match")
    if metadata.get("source_heads_sha256") != heads:
        raise ValueError("calibrated projection source heads digest does not match")
