"""The compiler determines Hailo-8 stage order before a package is sealed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deberta_segments import read_inputs, record_compilation, record_export, record_split
from gliner_calibration_binding import digest, ordered_digest
from package_deberta_segments import package


class SegmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source"
        self.out = self.root / "out"
        core = self.source / "encoder-bundle"
        core.mkdir(parents=True)
        manifest = {
            "model": {"source": {"repository": "urchade/gliner_multi-v2.1",
                                 "commit": "443d26d654e0324125a96bebd8e796c14ff2efe6"}},
            "files": [{"path": "weights", "sha256": "a"*64}],
            "artifacts": [{"format": "FORMAT_SAFETENSORS", "name": "cpu", "files": ["weights"]}],
        }
        (core / "manifest.json").write_text(json.dumps(manifest))
        (self.source / "encoder-seal.json").write_text('{"artifacts":[]}')
        (self.root / "encoder.onnx").write_bytes(b"encoder")
        (self.root / "precise.npz").write_bytes(b"calibration")
        export = self.root / "export"
        export.mkdir()
        manifest["model"]["source"]["repository"] = "https://huggingface.co/urchade/gliner_multi-v2.1"
        (export / "manifest.json").write_text(json.dumps(manifest))
        record_export(export, self.root)
        self.export = read_inputs(self.root / "encoder.onnx", self.root / "precise.npz")
        self.prefix, self.suffix = self.build(self.root / "split")

    def build(self, root):
        parts = []
        for stage in ("prefix", "suffix"):
            path = root / stage
            path.mkdir(parents=True)
            (path / "encoder.onnx").write_text(stage)
            (path / "frames.npz").write_text(stage + " reference")
        record_split(self.export, root)
        for stage in ("prefix", "suffix"):
            path = root / stage
            info = read_inputs(path / "encoder.onnx", path / "frames.npz")
            hef = path / "model.hef"
            hef.write_text(stage + " compiled")
            record_compilation(stage, "hailo8", info, hef)
            parts.append(hef)
        return parts

    def publish(self, first, second):
        with patch("package_deberta_segments.subprocess.run") as verify:
            package(self.source, first, second, self.out, "turbo-bundle")
            self.assertEqual(verify.call_count, 2)

    def test_pair_order(self):
        self.publish(self.prefix, self.suffix)
        seal = json.loads((self.out / "encoder-seal.json").read_text())
        self.assertEqual(seal["artifacts"][-1]["sha256"], ordered_digest([digest(self.prefix), digest(self.suffix)]))

    def test_swapped(self):
        with self.assertRaisesRegex(ValueError, "compiler record for prefix"):
            self.publish(self.suffix, self.prefix)
        self.assertFalse(self.out.exists())

    def test_mixed(self):
        _, other = self.build(self.root / "other")
        with self.assertRaisesRegex(ValueError, "same split"):
            self.publish(self.prefix, other)
        self.assertFalse(self.out.exists())

    def test_unbound_or_changed_hef(self):
        self.suffix.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "invalid compiler record"):
            self.publish(self.prefix, self.suffix)
        self.suffix.with_suffix(".hef.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing compiler record"):
            self.publish(self.prefix, self.suffix)

    def test_changed_inputs(self):
        for file in ("encoder.onnx", "frames.npz"):
            path = self.prefix.parent / file
            original = path.read_bytes()
            path.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "model or frames"):
                read_inputs(path.parent / "encoder.onnx", path.parent / "frames.npz")
            path.write_bytes(original)

    def test_mismatched_target_or_checkpoint(self):
        path = self.suffix.with_suffix(".hef.json")
        original = path.read_text()
        for field in ("target", "checkpoint", "weights_sha256"):
            data = json.loads(original)
            (data if field == "target" else data["export"])[field] = "wrong"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid compiler record"):
                self.publish(self.prefix, self.suffix)
