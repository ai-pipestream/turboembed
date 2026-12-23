"""A bundle `turbo-bundle import` writes from a tied checkpoint, made again
the way its derived recipe says: bin_to_safetensors.py run on the
checkpoint the recipe names, with the arguments its weights artifact's
`produced_by` gives (`float32` for `dtype` DTYPE_F32, then one
`tied_left_out=<key>` per alias, as `convert::weights_conversion` passes
them; `bundle/tests/import/tied.rs` holds the Rust side to the same
arguments). The two files hold the same tensors under the same names; their
bytes differ only in layout, since Python's safetensors orders the header
and the data its own way.

Needs the turbo-bundle binary, named by TURBO_BUNDLE, and the reference
image's torch, safetensors and numpy, from the repository root:

    TURBO_BUNDLE=target/debug/turbo-bundle python -m unittest discover -s bundle/reference -p test_import_round_trip.py
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from bin_to_safetensors import main

ROOT = Path(__file__).resolve().parents[2]
EMBED = "embeddings.word_embeddings.weight"
# Sorts before the key it is tied to, as RoBERTa's lm_head.decoder.weight
# sorts before roberta.embeddings: the key kept is the one read.
DECODER = "cls.predictions.decoder.weight"
# An unread head tied to another unread head: both kept.
HEAD = ("head.decoder.weight", "head.dense.weight")
# The word embeddings' bytes flat: another tensor, written with its own.
FLAT = "cls.predictions.flat.weight"


def read(path):
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


class ImportRoundTrip(unittest.TestCase):
    def setUp(self):
        self.bundle_tool = os.environ.get("TURBO_BUNDLE")
        if not self.bundle_tool:
            self.fail("TURBO_BUNDLE names no turbo-bundle binary")
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def checkpoint(self, name, dtype):
        """The small BERT's checkpoint directory with its weights in
        `dtype` and no weights file yet, and those weights with the decoder
        tied to the word embeddings, a flat key over the same bytes, and two
        unread head keys tied."""
        ckpt = self.dir / name
        shutil.copytree(ROOT / "bundle/tests/data/import/tiny-bert", ckpt)
        shutil.copy(ROOT / "testdata/tiny-bert-bundle/tokenizer.json", ckpt / "tokenizer.json")
        weights = load_file(ROOT / "testdata/tiny-bert-bundle/weights/model.safetensors")
        state = {k: t.to(dtype) for k, t in weights.items()}
        state[DECODER] = state[EMBED]
        state[FLAT] = state[EMBED].view(-1)
        state[HEAD[1]] = torch.tensor([[0.25, -0.5], [1.0, 2.0]], dtype=dtype)
        state[HEAD[0]] = state[HEAD[1]]
        return ckpt, state

    def made_again(self, ckpt):
        """The import of `ckpt`: the bundle's weights and the produced_by
        args its manifest records, and what bin_to_safetensors.py writes
        and reports from the derived recipe's weights artifact."""
        out = self.dir / f"{ckpt.name}-bundle"
        subprocess.run([self.bundle_tool, "import", str(ckpt), str(out)], check=True, capture_output=True)
        weights = next(a for a in json.loads((out / "manifest.json").read_text())["artifacts"]
                       if a["files"] == ["weights/model.safetensors"])
        recipe = json.loads(out.with_name(f"{out.name}.recipe.json").read_text(encoding="utf-8"))
        pb = next(a for a in recipe["manifest"]["artifacts"] if a["name"] == weights["name"])["produced_by"]
        args = (["float32"] if pb.get("dtype") == "DTYPE_F32" else []) + [
            f"tied_left_out={k}" for k in pb.get("tied_left_out", [])]
        made, report = self.dir / f"{ckpt.name}.safetensors", self.dir / f"{ckpt.name}.json"
        main(str(ckpt / pb["upstream"]), str(made), str(report), *args)
        return (read(out / "weights/model.safetensors"), weights["produced_by"]["args"],
                read(made), json.loads(report.read_text(encoding="utf-8"))["settings"], pb)

    def assert_same(self, imported, made):
        self.assertEqual(sorted(made), sorted(imported))
        for name, t in imported.items():
            self.assertEqual(made[name].dtype, t.dtype, name)
            self.assertTrue(torch.equal(made[name], t), name)

    def test_a_tied_checkpoint_made_again_gives_the_imported_weights(self):
        tie = f"tied: {DECODER} left out, {EMBED} kept"
        for dtype in (torch.float32, torch.float16):
            ckpt, state = self.checkpoint(f"single-{str(dtype)[6:]}", dtype)
            torch.save(state, ckpt / "pytorch_model.bin")
            imported, args, made, settings, pb = self.made_again(ckpt)
            self.assertEqual(pb.get("tied_left_out"), [DECODER], dtype)
            self.assertEqual(pb.get("dtype"), "DTYPE_F32" if dtype == torch.float16 else None)
            self.assert_same(imported, made)
            self.assertNotIn(DECODER, made)
            self.assertTrue(set(HEAD) <= set(made), "a tie no key of which is read keeps both")
            self.assertTrue(torch.equal(made[FLAT], made[EMBED].flatten()), "a reshaped key is no tie")
            self.assertIn(tie, args)
            self.assertIn(tie, settings)

    def test_a_tie_inside_a_shard_made_again_gives_the_imported_weights(self):
        ckpt, state = self.checkpoint("sharded", torch.float32)
        first = {k: t for k, t in state.items() if k.startswith(("embeddings.", "cls."))}
        second = {k: t for k, t in state.items() if k not in first}
        shards = {"pytorch_model-00001-of-00002.bin": first, "pytorch_model-00002-of-00002.bin": second}
        for file, part in shards.items():
            torch.save(part, ckpt / file)
        # Each storage once, as huggingface_hub counts it.
        total = sum(t.numel() * 4 for k, t in state.items() if k not in (DECODER, FLAT, HEAD[0]))
        index = {"metadata": {"total_size": total},
                 "weight_map": {k: file for file, part in shards.items() for k in part}}
        (ckpt / "pytorch_model.bin.index.json").write_text(json.dumps(index), encoding="utf-8")
        imported, args, made, settings, pb = self.made_again(ckpt)
        self.assertEqual(pb, {"upstream": "pytorch_model.bin.index.json", "tied_left_out": [DECODER]})
        self.assert_same(imported, made)
        self.assertIn(f"tied: {DECODER} left out, {EMBED} kept", settings)


if __name__ == "__main__":
    unittest.main()
