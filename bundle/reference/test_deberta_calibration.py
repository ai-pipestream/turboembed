"""Regressions for the calibration frames cut from text."""
from pathlib import Path
import tempfile
import unittest

from tokenizers import Tokenizer, models, pre_tokenizers, processors

from .deberta_calibrate import read_frames
from .deberta_calibration import SHORT, build, frames, whole
from .deberta_rows import digest

SEQ = 16
FIRST, LAST, ENTITY, SEPARATOR = PIECES = (1, 2, 4, 5)
WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]


def text(count, start=0):
    return " ".join(WORDS[(start + index) % len(WORDS)] for index in range(count)) + " ."


def encode(string):
    """One id for each word: 10 and up by its place in WORDS, 9 for anything else."""
    return [10 + WORDS.index(word) if word in WORDS else 9 for word in string.split()]


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_each_text_gives_a_full_a_short_and_a_prompted_frame(self):
        seq, label_sets = 32, [["alpha"], ["delta", "beta gamma"]]
        texts = [text(80, start) for start in range(4)]
        found = frames(encode, PIECES, texts, label_sets, seq)
        self.assertEqual(len(found), 12)
        self.assertEqual(found, frames(encode, PIECES, texts, label_sets, seq))
        for turn in range(4):
            full, short, prompted = found[3 * turn:3 * turn + 3]
            ids = encode(texts[turn])
            # The middle of the text, between the two ends a frame always has.
            self.assertEqual(full, [FIRST, *ids[25:55], LAST])
            self.assertEqual(short, [FIRST, *ids[:SHORT[turn]], LAST])
            labels = [[ENTITY, 10, SEPARATOR], [ENTITY, 13, ENTITY, 11, 12, SEPARATOR]][turn % 2]
            self.assertEqual(prompted[:1 + len(labels)], [FIRST, *labels])
            # The whole, a half and a quarter of the frame by turns, filled with words from a quarter in.
            self.assertEqual(len(prompted), (32, 16, 8, 32)[turn])
            self.assertEqual(prompted[1 + len(labels):], [*ids[20:20 + len(prompted) - len(labels) - 2], LAST])

    def test_a_text_or_a_label_set_that_does_not_fit_is_refused(self):
        with self.assertRaisesRegex(ValueError, "fill a frame"):
            frames(encode, PIECES, [text(12)], [["alpha"]], SEQ)
        with self.assertRaisesRegex(ValueError, "no room"):
            frames(encode, PIECES, [text(40)], [["alpha beta gamma delta epsilon zeta eta theta alpha beta gamma delta"]],
                   SEQ)

    def tokenizer(self, vocabulary, ends=False):
        loaded = Tokenizer(models.WordLevel({piece: index for index, piece in enumerate(vocabulary)}, unk_token="[UNK]"))
        loaded.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        if ends:
            loaded.post_processor = processors.TemplateProcessing(
                single="[CLS] $A [SEP]", special_tokens=[("[CLS]", FIRST), ("[SEP]", LAST)])
        path = self.root / f"tokenizer-{len(vocabulary)}-{ends}.json"
        loaded.save(str(path))
        return path

    def test_build_writes_frames_the_calibration_reads(self):
        tokenizer = self.tokenizer(["[PAD]", "[CLS]", "[SEP]", "[UNK]", "<<ENT>>", "<<SEP>>", ".", *WORDS])
        texts = []
        for index in range(2):
            texts.append(self.root / f"text-{index}.md")
            texts[-1].write_text(text(40, index).replace(" ", "\n", 3), encoding="utf-8")
        out = self.root / "frames"
        self.assertEqual(build(tokenizer, out, texts, [["alpha", "beta"]], SEQ), 6)
        lines = out.read_bytes().decode("ascii").split("\n")
        self.assertEqual(lines[-1], "")
        header = [line[2:] for line in lines if line.startswith("# ")]
        self.assertEqual(header[1:], ["seq 16, 6 frames, 69 tokens", f"tokenizer sha256 {digest(tokenizer)}",
                                      "labels alpha,beta",
                                      *(f"text {path.as_posix()} sha256 {digest(path)}" for path in texts)])
        found = read_frames(out, SEQ)
        self.assertEqual([len(ids) for ids in found], [16, 5, 16, 16, 8, 8])
        # Line breaks in a text count as spaces, and the pieces are the tokenizer's own.
        self.assertEqual(found[1].tolist(), [1, 7, 8, 9, 2])
        self.assertEqual(found[2].tolist()[:6], [1, 4, 7, 4, 8, 5])
        with self.assertRaises(ValueError):
            read_frames(out, SEQ - 1)
        with self.assertRaises(FileExistsError):
            build(tokenizer, out, texts, [["alpha"]], SEQ)
        for texts_given, labels in (([], [["alpha"]]), (texts, []), (texts, [[]])):
            with self.assertRaisesRegex(ValueError, "texts and label sets"):
                build(tokenizer, self.root / "none", texts_given, labels, SEQ)
        with self.assertRaisesRegex(ValueError, "GLiNER tokenizer"):
            build(self.tokenizer(["[PAD]", "[CLS]", "[SEP]", "[UNK]", ".", *WORDS]), self.root / "none", texts,
                  [["alpha"]], SEQ)
        self.assertFalse((self.root / "none").exists())

    def test_build_writes_one_frame_for_each_whole_text(self):
        tokenizer = self.tokenizer(["[PAD]", "[CLS]", "[SEP]", "[UNK]", "<<ENT>>", "<<SEP>>", ".", *WORDS], ends=True)
        texts = []
        for index, content in enumerate(("alpha beta", text(40), "gamma\n    delta  epsilon\nunknown")):
            texts.append(self.root / f"whole-{index}.txt")
            texts[-1].write_bytes(content.encode("utf-8"))
        out = self.root / "whole"
        self.assertEqual(build(tokenizer, out, texts, [], SEQ, True), 3)
        header = [line[2:] for line in out.read_text(encoding="ascii").split("\n") if line.startswith("# ")]
        self.assertIn("Whole-text frames", header[0])
        self.assertEqual(header[1:], ["seq 16, 3 frames, 26 tokens", f"tokenizer sha256 {digest(tokenizer)}",
                                      *(f"text {path.as_posix()} sha256 {digest(path)}" for path in texts)])
        found = [ids.tolist() for ids in read_frames(out, SEQ)]
        # The tokenizer's own ends, and a long text cut at the frame, which costs it its [SEP].
        self.assertEqual(found[0], [FIRST, 7, 8, LAST])
        self.assertEqual(found[1], [FIRST, *(7 + index % len(WORDS) for index in range(SEQ - 1))])
        self.assertEqual(found[2], [FIRST, 9, 10, 11, 3, LAST])
        for labels, whole_texts in (([["alpha"]], True), ([], False)):
            with self.assertRaisesRegex(ValueError, "texts and label sets"):
                build(tokenizer, self.root / "none", texts, labels, SEQ, whole_texts)
        self.assertFalse((self.root / "none").exists())
        with self.assertRaisesRegex(ValueError, "two ids or more"):
            whole(lambda string: [FIRST] if not string else [FIRST, 9, LAST], ["alpha", ""], SEQ)


if __name__ == "__main__":
    unittest.main()
