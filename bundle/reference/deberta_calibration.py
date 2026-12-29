"""Cut the token frames a DeBERTa export is calibrated on from text files.

python -m bundle.reference.deberta_calibration TOKENIZER OUT TEXT... --labels LABELS [--labels LABELS ...]
python -m bundle.reference.deberta_calibration TOKENIZER OUT TEXT... --whole

TOKENIZER is a GLiNER bundle's tokenizer.json, each TEXT is a UTF-8 file,
each LABELS is a comma-separated label set, and OUT is the file
`deberta_calibrate` reads: comment lines that say what it was cut from,
then one frame of token ids on each line. The encoder's constants are
fitted to these frames, so the texts should read like what it will serve,
and none of them may be a text the result is judged on.

Each text gives three frames, the same ones on every run:

* a full frame: the `seq - 2` pieces in the middle of the text, between
  [CLS] and [SEP];
* a short frame: the first pieces of the text, 3 to 96 of them by turns;
* a prompted frame, laid out as GLiNER packs a request: [CLS], <<ENT>> and
  a label for each label of a set, <<SEP>>, then words from a quarter of
  the way into the text, each encoded on its own, and [SEP]. The label
  sets are taken by turns, and so are frames of the whole, a half and a
  quarter of `seq`.

With --whole and no label set, each text gives one frame instead: the first
`seq` ids of the text as the tokenizer encodes it, [CLS] and [SEP] included,
its line breaks and spacing kept. That is the file `deberta_device` holds an
export to the row limits on, for texts no step of the export was built on.
"""
import argparse
from pathlib import Path
import re

from tokenizers import Tokenizer

from .deberta_rows import digest

SHORT = (3, 6, 12, 24, 48, 96)
# GLiNER's word splitter.
WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")
PIECES = ("[CLS]", "[SEP]", "<<ENT>>", "<<SEP>>")


def frames(encode, pieces, texts, label_sets, seq):
    """Three frames for each text. `encode` gives a string's ids, and `pieces` the ids of PIECES."""
    first, last, entity, separator = pieces
    found = []
    for turn, text in enumerate(texts):
        ids = encode(" ".join(text.split()))
        if len(ids) < seq - 2:
            raise ValueError("expected each text to fill a frame")
        start = (len(ids) - (seq - 2)) // 2
        found.append([first, *ids[start:start + seq - 2], last])
        found.append([first, *ids[:SHORT[turn % len(SHORT)]], last])
        prompted = [first]
        for label in label_sets[turn % len(label_sets)]:
            prompted += [entity, *encode(label)]
        prompted.append(separator)
        room = (seq >> (turn % 3)) - 1
        words = WORD.findall(text)
        for word in words[len(words) // 4:]:
            word = encode(word)
            if len(prompted) + len(word) > room:
                break
            prompted += word
        if prompted[-1] == separator:
            raise ValueError("a label set leaves no room for text")
        found.append([*prompted, last])
    return found


def whole(encode, texts, seq):
    """One frame for each text: its first `seq` ids. `encode` gives a string's ids with [CLS] and [SEP]."""
    found = [encode(text)[:seq] for text in texts]
    if any(len(ids) < 2 for ids in found):
        raise ValueError("expected each text to give a frame of two ids or more")
    return found


def build(tokenizer, out, texts, label_sets, seq, whole_texts=False):
    if out.exists():
        raise FileExistsError(out)
    if not texts or whole_texts == bool(label_sets) or not all(label_sets):
        raise ValueError("expected texts and label sets, or whole texts and no label set")
    loaded = Tokenizer.from_file(str(tokenizer))
    pieces = [loaded.token_to_id(piece) for piece in PIECES]
    if None in pieces:
        raise ValueError("expected a GLiNER tokenizer: [CLS], [SEP], <<ENT>> and <<SEP>>")
    read = [path.read_text(encoding="utf-8") for path in texts]
    if whole_texts:
        found = whole(lambda text: loaded.encode(text).ids, read, seq)
        title = "Whole-text frames for bundle.reference.deberta_device, from bundle.reference.deberta_calibration."
    else:
        found = frames(lambda text: loaded.encode(text, add_special_tokens=False).ids, pieces, read, label_sets, seq)
        title = "Calibration frames for bundle.reference.deberta_calibrate, from bundle.reference.deberta_calibration."
    header = [title,
              f"seq {seq}, {len(found)} frames, {sum(len(ids) for ids in found)} tokens",
              f"tokenizer sha256 {digest(tokenizer)}",
              *("labels " + ",".join(labels) for labels in label_sets),
              *(f"text {path.as_posix()} sha256 {digest(path)}" for path in texts)]
    lines = ["# " + line for line in header] + [" ".join(str(piece) for piece in ids) for ids in found]
    out.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return len(found)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("texts", type=Path, nargs="+")
    parser.add_argument("--labels", action="append", default=[], type=lambda value: value.split(","))
    parser.add_argument("--whole", action="store_true", help="one frame for each text, as the tokenizer encodes it")
    parser.add_argument("--seq", type=int, default=256)
    args = parser.parse_args()
    print(build(args.tokenizer, args.out, args.texts, args.labels, args.seq, args.whole))
