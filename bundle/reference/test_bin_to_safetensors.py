"""bin_to_safetensors.py on small checkpoints torch.save writes, tied
weights among them (#4167). Needs torch and safetensors: run it in the
reference image (Dockerfile) from the repository root, mounted:

    python -m unittest discover -s bundle/reference -p test_bin_to_safetensors.py
"""

import json
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open

from bin_to_safetensors import main

EMBED = "embeddings.word_embeddings.weight"
# Sorts before the key it is tied to, as RoBERTa's lm_head.decoder.weight
# sorts before roberta.embeddings.
DECODER = "cls.predictions.decoder.weight"


def checkpoint(dtype=torch.float32, tied=True):
    """A masked-LM's decoder over the word embeddings' storage (or over a
    copy, untied), a bias, and two keys over parts of one storage."""
    g = torch.Generator().manual_seed(11)
    embed = torch.randn(6, 4, generator=g).to(dtype)
    whole = torch.randn(10, generator=g)
    return OrderedDict([
        (EMBED, embed),
        (DECODER, embed if tied else embed.clone()),
        ("cls.predictions.bias", torch.randn(6, generator=g)),
        ("shared.whole", whole),
        ("shared.tail", whole[4:] if tied else whole[4:].clone()),
    ])


class BinToSafetensors(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, state, *args, name="out"):
        """The file and the settings the script writes for `state`."""
        src, out, pb = (self.dir / f"{name}{ext}" for ext in (".bin", ".safetensors", ".json"))
        torch.save(state, src)
        main(str(src), str(out), str(pb), *args)
        return out.read_bytes(), json.loads(pb.read_text(encoding="utf-8"))["settings"]

    def refused(self, state, *args):
        with self.assertRaises(SystemExit) as e:
            self.run_script(state, *args, name="refused")
        self.assertFalse((self.dir / "refused.safetensors").exists())
        return str(e.exception.code)

    def tensors(self, path_bytes):
        path = self.dir / "read.safetensors"
        path.write_bytes(path_bytes)
        with safe_open(path, framework="pt") as f:
            return {k: f.get_tensor(k) for k in f.keys()}

    def test_a_tied_checkpoint_is_written_as_its_untied_twin(self):
        state = checkpoint()
        self.assertEqual(state[EMBED].data_ptr(), state[DECODER].data_ptr())
        tied, settings = self.run_script(state, name="tied")
        untied, untied_settings = self.run_script(checkpoint(tied=False), name="untied")
        # Every key keeps its own bytes: the file is byte for byte the one
        # a checkpoint without the tie gives, and says nothing else.
        self.assertEqual(tied, untied)
        self.assertEqual(settings, ["tensors=as stored, contiguous", "weights_only=True"])
        self.assertEqual(settings, untied_settings)
        back = self.tensors(tied)
        self.assertEqual(sorted(back), sorted(state))
        for name, t in state.items():
            self.assertTrue(torch.equal(back[name], t), name)
        self.assertEqual(tied, self.run_script(state, name="again")[0], "two runs give the same bytes")

    def test_a_tie_is_cast_once_per_key(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            state = checkpoint(dtype)
            out, settings = self.run_script(state, "float32", name=f"cast-{dtype}")
            self.assertEqual(settings[0], "tensors=as stored, contiguous, cast to float32")
            self.assertEqual(out, self.run_script(checkpoint(dtype, tied=False), "float32", name=f"twin-{dtype}")[0])
            back = self.tensors(out)
            for name in (EMBED, DECODER):
                self.assertEqual(back[name].dtype, torch.float32)
                self.assertTrue(torch.equal(back[name], state[EMBED].float()), f"{dtype} {name}")

    def test_a_tied_alias_left_out_is_named_with_the_key_kept(self):
        state = checkpoint()
        out, settings = self.run_script(state, f"tied_left_out={DECODER}", name="left-out")
        without = checkpoint(tied=False)
        del without[DECODER]
        self.assertEqual(out, self.run_script(without, name="without")[0])
        self.assertEqual(settings[2:], [f"tied: {DECODER} left out, {EMBED} kept"])

        # Of three keys over one storage, the key named kept is the first
        # written, by name.
        state["a.decoder.weight"] = state[EMBED]
        out, settings = self.run_script(state, "float32", "tied_left_out=a.decoder.weight", name="three")
        self.assertNotIn("a.decoder.weight", self.tensors(out))
        self.assertEqual(settings[2:], [f"tied: a.decoder.weight left out, {DECODER} kept"])

    def test_only_a_tied_alias_of_a_key_written_is_left_out(self):
        state = checkpoint()
        self.assertIn("is tied to no tensor written", self.refused(state, "tied_left_out=cls.predictions.bias"))
        # A view over part of a storage another key reads is no tie.
        self.assertIn("is tied to no tensor written", self.refused(state, "tied_left_out=shared.tail"))
        # Both keys of a tie left out leaves neither to read the bytes.
        both = self.refused(state, f"tied_left_out={DECODER}", f"tied_left_out={EMBED}")
        self.assertIn("is tied to no tensor written", both)
        self.assertIn("has no tensor missing.weight", self.refused(state, "tied_left_out=missing.weight"))
        for args in (
            ("float16",),
            ("tied_left_out=",),
            (f"tied_left_out={DECODER}", f"tied_left_out={DECODER}"),
            (f"tied_left_out={DECODER}", "float32"),
            (DECODER,),
        ):
            self.assertIn("unknown arguments", self.refused(state, *args), args)


if __name__ == "__main__":
    unittest.main()
