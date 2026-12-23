"""Cut the token frames a DeBERTa export is calibrated on from text files.

python -m bundle.reference.deberta_calibration TOKENIZER OUT TEXT... --labels LABELS [--labels LABELS ...]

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
        room = (seq >> turn % 3) - 1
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


def build(tokenizer, out, texts, label_sets, seq):
    if out.exists():
        raise FileExistsError(out)
    if not texts or not label_sets or not all(label_sets):
        raise ValueError("expected texts and label sets")
    loaded = Tokenizer.from_file(str(tokenizer))
    pieces = [loaded.token_to_id(piece) for piece in PIECES]
    if None in pieces:
        raise ValueError("expected a GLiNER tokenizer: [CLS], [SEP], <<ENT>> and <<SEP>>")
    found = frames(lambda text: loaded.encode(text, add_special_tokens=False).ids, pieces,
                   [path.read_text(encoding="utf-8") for path in texts], label_sets, seq)
    header = ["Calibration frames for bundle.reference.deberta_calibrate, from bundle.reference.deberta_calibration.",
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
    parser.add_argument("--labels", action="append", required=True, type=lambda value: value.split(","))
    parser.add_argument("--seq", type=int, default=256)
    args = parser.parse_args()
    print(build(args.tokenizer, args.out, args.texts, args.labels, args.seq))
