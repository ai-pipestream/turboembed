"""A projection can only be published for its calibration inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load_file, save_file

from package_gliner_projection import package


class ProjectionPackageTest(unittest.TestCase):
    def test_rejects_mismatched_hef_and_source_heads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            core = source / "encoder-bundle"
            core.mkdir(parents=True)
            heads = source / "heads.safetensors"
            tensors = {
                "token_rep_layer.projection.weight": np.ones((1, 1), np.float32),
                "token_rep_layer.projection.bias": np.ones((1,), np.float32),
            }
            save_file(tensors, heads)
            (source / "encoder-seal.json").write_text("{}")
            (core / "a.hef").write_bytes(b"encoder A")
            (core / "b.hef").write_bytes(b"encoder B")
            artifacts = [{"name": name, "format": "FORMAT_HEF", "files": [f"{name}.hef"], "fixed_seq": 32} for name in ("a", "b")]
            (core / "manifest.json").write_text(json.dumps({"artifacts": artifacts, "files": []}))
            source_digest = hashlib.sha256(heads.read_bytes()).hexdigest()
            hef_digest = hashlib.sha256((core / "a.hef").read_bytes()).hexdigest()
            fitted = root / "fitted.safetensors"
            changed = {key: value * np.float32(2) for key, value in tensors.items()}
            save_file(changed, fitted, metadata={"hef_sha256": hef_digest, "source_heads_sha256": source_digest})
            wrong_board = root / "wrong-hef"
            with self.assertRaisesRegex(ValueError, "HEF digest"):
                package(source, "b", fitted, wrong_board, "true")
            self.assertFalse(wrong_board.exists())

            dest = root / "matched"
            package(source, "a", fitted, dest, "true")
            path = dest / "encoder-bundle" / "hailo" / "gliner-projections" / hef_digest / f"{source_digest}.safetensors"
            projection = load_file(path)
            self.assertEqual(set(projection), {"weight", "bias"})
            np.testing.assert_array_equal(projection["weight"], [[2.]])
            np.testing.assert_array_equal(projection["bias"], [2.])

            opt = root / "centered"
            package(source, "a", fitted, opt, "true", centered_rescore=True)
            selected = [f["path"] for f in json.loads((opt / "encoder-bundle/manifest.json").read_text())["files"]]
            self.assertEqual(selected, [f"hailo/gliner-projections/{hef_digest}/{source_digest}.centered-v1.safetensors"])
            with self.assertRaisesRegex(ValueError, "competing projection policy"):
                package(opt, "a", fitted, root / "ambiguous", "true")
            artifacts[0]["fixed_seq"] = 64
            (core / "manifest.json").write_text(json.dumps({"artifacts": artifacts, "files": []}))
            with self.assertRaisesRegex(ValueError, "S32"):
                package(source, "a", fitted, root / "wrong-shape", "true", centered_rescore=True)

            wrong_heads = root / "wrong-heads"
            save_file(tensors, heads, metadata={"different": "bytes"})
            with self.assertRaisesRegex(ValueError, "source heads digest"):
                package(source, "a", fitted, wrong_heads, "true")
            self.assertFalse(wrong_heads.exists())
