"""bin_to_safetensors.py on small checkpoints torch.save writes, tied
weights (#4167) and sharded checkpoints (#4723) among them. Needs torch
and safetensors: run it in the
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
from safetensors.torch import save_file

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

    def sharded(self, shards, weight_map=None, total_size=None, index="pytorch_model.bin.index.json"):
        """The index of `shards` (each file name's state dict) written next
        to them: a weight map giving each key its shard unless one is
        given, and a total size when one is."""
        for file, state in shards.items():
            if file.endswith(".safetensors"):
                save_file(state, self.dir / file)
            else:
                torch.save(state, self.dir / file)
        if weight_map is None:
            weight_map = {key: file for file, state in shards.items() for key in state}
        body = {"weight_map": weight_map}
        if total_size is not None:
            body["metadata"] = {"total_size": total_size}
        path = self.dir / index
        path.write_text(json.dumps(body), encoding="utf-8")
        return path

    def run_index(self, index, *args):
        """The file and the settings the script writes for the checkpoint
        `index` names."""
        out, pb = self.dir / "index-out.safetensors", self.dir / "index-out.json"
        main(str(index), str(out), str(pb), *args)
        return out.read_bytes(), json.loads(pb.read_text(encoding="utf-8"))["settings"]

    def index_refused(self, index, *args):
        (self.dir / "index-out.safetensors").unlink(missing_ok=True)
        with self.assertRaises(SystemExit) as e:
            self.run_index(index, *args)
        self.assertFalse((self.dir / "index-out.safetensors").exists())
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

    def test_a_dimension_of_one_ties_whatever_its_stride(self):
        # Two [1, 6] keys over one row, strides (6, 1) and (1, 1): the same
        # elements in the same order, a tie as torch::ties finds it.
        row = torch.randn(6, generator=torch.Generator().manual_seed(5))
        state = OrderedDict([("row.weight", row.view(1, 6)), ("turned.weight", row.reshape(6, 1).t())])
        self.assertNotEqual(state["row.weight"].stride(), state["turned.weight"].stride())
        out, settings = self.run_script(state, "tied_left_out=turned.weight", name="one-row")
        self.assertEqual(settings[2:], ["tied: turned.weight left out, row.weight kept"])
        self.assertEqual(out, self.run_script(OrderedDict([("row.weight", row.view(1, 6))]), name="row")[0])

    def test_only_a_tied_alias_of_a_key_written_is_left_out(self):
        state = checkpoint()
        self.assertIn("is tied to no tensor written", self.refused(state, "tied_left_out=cls.predictions.bias"))
        # A view over part of a storage another key reads is no tie, nor are
        # the same bytes in another shape (torch::ties agrees). torch.save
        # refuses one storage viewed as two dtypes.
        self.assertIn("is tied to no tensor written", self.refused(state, "tied_left_out=shared.tail"))
        state["grid.weight"] = state[EMBED].view(4, 6)
        self.assertEqual(state["grid.weight"].data_ptr(), state[EMBED].data_ptr())
        self.assertIn("is tied to no tensor written", self.refused(state, "tied_left_out=grid.weight"))
        back = self.tensors(self.run_script(state, name="reshaped")[0])
        self.assertTrue(torch.equal(back["grid.weight"], state[EMBED].view(4, 6)))
        del state["grid.weight"]
        # The same shape strided another way reads the elements in another
        # order: no tie (torch::read refuses such a tensor outright).
        state["turned.weight"] = state[EMBED].as_strided((6, 4), (1, 6))
        self.assertIn("is tied to no tensor written", self.refused(state, "tied_left_out=turned.weight"))
        del state["turned.weight"]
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

    def two_shards(self, **index):
        """checkpoint() in two shards, the tie and the views inside one."""
        state = checkpoint()
        first = OrderedDict((k, state[k]) for k in (EMBED, DECODER, "cls.predictions.bias"))
        second = OrderedDict((k, state[k]) for k in ("shared.whole", "shared.tail"))
        return self.sharded({"shard-1.bin": first, "shard-2.bin": second}, **index)

    def test_a_sharded_checkpoint_is_written_as_the_whole_one(self):
        whole, whole_settings = self.run_script(checkpoint(), name="whole")
        # huggingface_hub counts each storage once, at its full size, older
        # writers every tensor's own bytes: the tie and the tail view twice.
        once, twice = (6 * 4 + 6 + 10) * 4, (6 * 4 * 2 + 6 + 10 + 6) * 4
        for total in (None, once, twice):
            out, settings = self.run_index(self.two_shards(total_size=total))
            self.assertEqual(out, whole, total)
            self.assertEqual(settings, whole_settings + ["shards=2, merged as the index maps them"])
        self.assertEqual(out, self.run_index(self.two_shards())[0], "two runs give the same bytes")

        # A tie inside a shard may be left out as in a single file.
        out, settings = self.run_index(self.two_shards(), "float32", f"tied_left_out={DECODER}")
        self.assertEqual(out, self.run_script(checkpoint(), "float32", f"tied_left_out={DECODER}", name="one")[0])
        self.assertEqual(settings[3:], [f"tied: {DECODER} left out, {EMBED} kept"])

        # Safetensors shards, which hold no tie, read the same way.
        untied = checkpoint(tied=False)
        (self.dir / "sub").mkdir()
        index = self.sharded(
            {"a.safetensors": {EMBED: untied[EMBED], DECODER: untied[DECODER]},
             "sub/b.safetensors": {k: untied[k] for k in ("cls.predictions.bias", "shared.whole", "shared.tail")}},
            index="model.safetensors.index.json",
        )
        self.assertEqual(self.run_index(index)[0], self.run_script(untied, name="untied")[0])

    def test_a_tie_split_across_shards_is_two_keys(self):
        # Each shard saves its own copy of a storage two shards read.
        state = checkpoint()
        index = self.sharded({
            "shard-1.bin": OrderedDict((k, state[k]) for k in (EMBED, "shared.whole", "shared.tail")),
            "shard-2.bin": OrderedDict((k, state[k]) for k in (DECODER, "cls.predictions.bias")),
        })
        self.assertEqual(self.run_index(index)[0], self.run_script(checkpoint(), name="whole")[0])
        self.assertIn("is tied to no tensor written", self.index_refused(index, f"tied_left_out={DECODER}"))

    def test_an_index_that_does_not_map_its_shards_is_refused(self):
        index = self.two_shards()
        shard = {EMBED: "shard-1.bin", DECODER: "shard-1.bin", "cls.predictions.bias": "shard-1.bin",
                 "shared.whole": "shard-2.bin", "shared.tail": "shard-2.bin"}
        for path in ("../shard-2.bin", "/shard-2.bin", "C:/shard-2.bin", "sub/D:x.bin", "sub\\x.bin",
                     "./shard-2.bin", "sub//x.bin", ""):
            self.sharded({}, weight_map={**shard, "shared.tail": path})
            self.assertIn("is not a relative path inside the directory", self.index_refused(index), path)
        self.sharded({}, weight_map={**shard, "shared.tail": "shard-3.bin"})
        self.assertIn("shard shard-3.bin is not a file next to the index", self.index_refused(index))
        self.sharded({}, weight_map={k: v for k, v in shard.items() if k != "shared.tail"})
        self.assertIn("tensors not in the sharded index: ['shared.tail']", self.index_refused(index))
        self.sharded({}, weight_map={**shard, "extra.weight": "shard-2.bin"})
        self.assertIn("names are missing: ['extra.weight']", self.index_refused(index))
        self.sharded({}, weight_map={})
        self.assertIn("weight_map is not a map", self.index_refused(index))
        index.write_text('{"weight_map": {"a": "shard-1.bin", "a": "shard-2.bin"}}', encoding="utf-8")
        self.assertIn("the index names 'a' twice", self.index_refused(index))
        once, twice = (6 * 4 + 6 + 10) * 4, (6 * 4 * 2 + 6 + 10 + 6) * 4
        self.sharded({}, weight_map=shard, total_size=once + 4)
        refused = self.index_refused(index)
        self.assertIn(f"total_size {once + 4} does not match merged tensor bytes {once} ({twice} counting", refused)
        for total in (float(once), str(once), True, -1):
            self.sharded({}, weight_map=shard, total_size=total)
            self.assertIn("is not a byte count", self.index_refused(index), total)


if __name__ == "__main__":
    unittest.main()
