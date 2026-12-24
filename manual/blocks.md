# Live blocks

A lesson places a Run button or an interactive figure with a fenced
block whose first line is `turbo run NAME` or `turbo figure NAME`. The
lines inside the block are `key: value` settings.

This table is the list of every block and the settings each one reads.
A lesson that names a block or a setting that is not here fails
`turbo-manual check`. A setting followed by `+` may be given more than
once.

| Block | Settings | What the reader gets |
|---|---|---|
| `run embed` | `model`, `text+` | Sends each `text` to `ModelInfer` on the served embedding model named by `model` (the first one served when it is left out) and shows the cosine between every pair of vectors. |
| `run views` | `text+`, `step+`, `fold` | Sends the `text` lines, joined by line breaks, to `AnalyzeDocumentProgressive` with the normalization steps named by `step` (`turbo:normalize` when none is given, and case folding last when `fold` is `yes`) and then the step that finds the words, and asks for the answer on the last view. It shows the text as it was sent above the view the server read, with every place the two differ marked, and plays the changes one kind at a time. Each word is joined to its place in the text as sent, and a card shows one word byte by byte in both. In a `text` line `\u{AD}` stands for the character U+00AD. The changes and the words are tables under it. It needs no model. |
| `run offsets` | `text+`, `offsets` | Sends the `text` lines to `AnalyzeDocumentProgressive` with the step that finds the words and asks for their places in the unit named by `offsets`: `utf16` (when it is left out), `utf8` or `code-point`. It draws the text one character to a cell, with a row of UTF-8 bytes, a row of UTF-16 units, a row of code points and the words under it, and a cursor whose three counters run apart where a character takes more than one unit. Every word's place in all three units is a table under it. It needs no model. |
| `run normalize` | `text+`, `query+`, `step+`, `normalize-query` | Sends the `text` lines, joined by line breaks, to `AnalyzeDocumentProgressive` with the normalization steps named by `step`, in their order, and each `query` in a call of its own with the same steps (or not at all when `normalize-query` is `no`, and then it is looked for as typed). Only steps that start with `turbo:normalize` are taken. In a `text` or `query` line `\u{AD}` stands for the character U+00AD. It shows the text one character to a cell and plays it from view to view: each edit where it was made, and each query that the view has. A last frame maps the queries that were found back to the text as sent. Where each view has each query, and every edit, are tables under it. The picture draws at most 2,000 characters and 20 queries, and a call takes at most 8 steps. It needs no model. |
| `run pairs` | `pair+`, `step+` | A `pair` is two words with a vertical bar between them. Sends all the words in one call to `AnalyzeDocumentProgressive`, a vertical bar between them, with the normalization steps named by `step`, and shows after which step the two are the same bytes. A word with a bar of its own is refused, and so is one with U+FF5C, which NFKC turns into a bar. It takes at most 20 pairs of words with at most 40 characters each, and a call takes at most 8 steps. The length of every word in every view is a table under it. It needs no model. |
| `run tokens` | `model`, `text+` | Sends the `text` lines, joined by line breaks, to `AnalyzeDocumentProgressive` with three steps: the one that finds the sentences, the one that finds the words and the one that splits the text into the subwords of the model named by `model` (the first embedding model served when it is left out). It draws the text one character to a cell with three rows under it, the sentences, the words and the subwords, and plays them in one after the other. A word no subword covers is marked. The picture draws at most the first 1,200 characters of a text. Each sentence with its words and subwords, and each word with its subwords and their ids, are tables under it. |
| `run models` | `text`, `question`, `model+` | Reads the server's model catalog (`ListModelCatalog`), what this user has agreed to (`ListLicenceAcceptances`) and what the server serves now (`Capabilities`), and sends `text`, its lines joined by a space, to `AnalyzeDocumentProgressive` with the steps that need no model. It shows the text with its sentences numbered and its places, dates and amounts of money marked, a first card with what those steps found, and one card for each `model`. A `model` is `ID[=NAME] KIND SENTENCE`: its id in the catalog, the name to serve it under (the id when it is left out), one of `embeddings`, `pos`, `dependencies` and `lemmas`, and what the card says the model does. A line of another shape is refused before anything is sent. Run changes nothing. The buttons on a card do, each by a click of its own: they record the reader's agreement to the terms, install the model and load it. The page then tries the model on the text and the card shows what it finds: for `embeddings` the cosine of the `question` to each sentence, for the other three kinds the tags, the tree or the lemmas. A table lists every call the block has made. |

Every `run` block is also a Rust program, `examples/NAME.rs` beside
this file: `run embed` is `examples/embed.rs`. A lesson page shows the
program under the block, with the command that runs it.

Every block also takes two settings that are not listed per block:

- `caption`: one sentence that says what the block shows. It is the
  text under the block and what a screen reader reads.
- `image`: a picture under `manual/figures/` that stands in for the
  block wherever it cannot run, such as on GitHub. A block with an
  `image` needs a `caption`.

The format is described in [docs/manual.md](../docs/manual.md).
