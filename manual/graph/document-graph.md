---
title: The document graph
summary: Get everything the server found in a document as one object, see its layers stacked over the text, save it to a file, load it again and export it to the formats other tools read.
time: 20 min
needs: task embed, profile default-v1
---

# The document graph

You analyzed a document yesterday. Today somebody asks which cities are
in it. Do you have to run everything again?

You need a workbench with an embedding model loaded.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. If a **Model** menu
appears, choose `potion-base-8M` to follow the numbers in this lesson.
Click **Run**.

```turbo run graph
max-tokens: 48
save: journey.graph
text: # Round the world in eighty days
text: Mr. Phileas Fogg left London on 2 October 1872 with one servant and one bag.
text: ## East to India
text: He went by rail to Brindisi and by steamer to Suez. The Mongolia took him down the Red Sea to Bombay.
text: ## Across the Pacific
text: From Calcutta he sailed to Hong Kong and Yokohama. He crossed the Pacific to San Francisco and took the train to New York.
caption: A text of six paragraphs and the nine layers of annotations the server made of it, one row each under a ruler of bytes, so that annotations one above the other are at the same place in the text.
image: figures/graph-score.webp
```

The earlier lessons asked the server about one thing at a time: the
words of a text, its sentences, its chunks. In a real pipeline you want
all of it together. You analyze a document once, store the result, and
come back later for the parts you need. TurboEmbed has one object for
that, the **document graph**. It holds the text and everything the
server found in it, and you can save it to a file and load it again.

The box above retells the journey in Jules Verne's
*Around the World in Eighty Days*. Each line of the box is one paragraph,
and a line that starts with `#` is a heading.

## Nine layers over one text

The call ran `default-v1`, a ready-made pipeline of nine steps.
TurboEmbed calls a ready-made pipeline a profile. Each step looked for
one kind of thing, such as sentences or place names, and wrote what it
found as a **layer** of annotations. An annotation is a note about a
range of the text: bytes 283 to 292, for example, are the name of a
place.

The text is 378 bytes long, and the picture draws those bytes from left
to right, with one row for each layer. Annotations that stand one above
the other are at the same place in the text.

| Layer | Written by the step | Annotations | Each one is |
|---|---|---|---|
| `turbo:structure` | `turbo-structure:blocks` | 9 | a section, a heading or a paragraph |
| `turbo:sentences` | `turbo-sentdetect:rules` | 8 | a sentence |
| `turbo:tokens` | `turbo-tokenize:uax29-untyped` | 71 | a word |
| `turbo:boundaries` | `turbo:structure-boundaries` | 8 | the cost of a cut after a sentence |
| `turbo:entities` | `turbo-geo:names` | 9 | the name of a place |
| `turbo:subwords` | `turbo:subwords` | 87 | a word, part of a word or punctuation, as the model reads it |
| `turbo:chunks` | `turbo:chunker` | 4 | a passage that gets a vector |
| `turbo:levels` | `turbo:level-builder` | 7 | a level of the document's outline |
| `turbo:embeddings<turbo:chunks>` | `turbo:chunk-vectors` | 4 | a vector of 256 numbers |

That is 207 annotations in nine layers. You have seen most of them
before: [Tokens, sentences and subwords](../text/tokens-sentences-subwords.md)
has the words and the subwords, and
[Chunking as an exact optimization](../chunking/exact-cuts.md) has the
costs and the chunks. What is new is that they all share one text, so
you can go from one layer to another.

Take the chunks. The block asked for chunks of at most 48 of the
model's tokens, and the whole text has 87. So it was cut into three,
with 27, 30 and 30 tokens, one for each heading with its paragraph.
Those are chunks 1, 2 and 3. Chunk 0 is the whole text, kept as the
parent of the three, and it has a vector too. To see these numbers,
click the name `turbo:chunks` at the left of its row. The table at the
bottom of the block then lists the four chunks, and its column
**details** has the tokens of each.

## Why it is called a graph

An annotation points at the text, and it also points at annotations in
other layers, by number. Numbers start at 0, as in most programming
languages, so the first sentence is sentence 0.

Point at `Hong Kong` in the row `turbo:entities`. That row comes from a
list of cities built into the server, which is why `India` and
`the Red Sea` are not in it. The line under the picture follows the
links of that one annotation:

- It is entity 5, at bytes 283 to 292.
- It is made of tokens 53 and 54, the words `Hong` and `Kong`.
- Those tokens are in sentence 6.
- Sentence 6 is in chunk 3, the passage under the heading `Across the
  Pacific`.
- Chunk 3 has vector 3.

Every one of these links is a number stored in the graph. The entity
has a `token_start` of 53 and a `token_end` of 55. The end is not part
of the range, so that is tokens 53 and 54. Each token has a
`sentence_index`. Each chunk has the range of its sentences: chunk 3
has a `sentence_start` of 5 and a `sentence_end` of 8, which is
sentences 5, 6 and 7. A vector has the number of its chunk as its
`target_index`. Follow the links and you get from a place name to the
vector a search would compare. In graph terms, the annotations are the
nodes and these links are the edges.

Two annotations can cover the very same words. Try this in the first
box and click **Run** again:

> Kevin Windsor of the University of Leeds left Windsor for Leeds.

Click `turbo:entities` to see the seven annotations. The second
*Windsor* has two marks, one above the other. Point at each, or walk
the rows of the table with the arrow keys. One reading is a place
and the other a person. Both have low scores. Keep both readings if
you want to see what the program considered. Click **The lesson's own**
and run it again to go back to the journey.

Each layer also records where it came from, which is called its
**provenance**: the step that wrote it, the model that step used and
the layers it read. The chunks were made from the sentences, the
subwords, the boundaries and the structure. The vectors were made from
the chunks and the subwords. As each layer comes in, the picture lights
up the layers it was made from. The table under the picture lists them
in the column **made from**, beside the step and the model.

## The graph as bytes

The answer of the first block carried the graph twice: once as protobuf
messages, which is what the picture drew, and once as one run of bytes
in the graph's own format. The bytes are the form to store. Keep them
beside the document, and send them back when you want to ask something
new about it.

The line over the first picture says how many bytes your graph has.
On the machine this lesson was written on it is 11,617. Yours may be a
few bytes longer or shorter, for a reason that comes up below. Every
other number on this page is the same on every machine.

The browser keeps the graph in memory on this page. **Save journey.graph**
downloads a copy. The next block uses the copy in memory, so there is
no file to pick.

The next block sends those bytes to `RoundTripDocumentGraph`. The
server reads them, builds the document again, serializes it a second
time and sends the result back. If anything were lost on the way, the
two would differ. It needs the graph of the first block, so run that
one first. Then click **Run** here.

```turbo run roundtrip
graph: journey.graph
caption: The graph's bytes as one strip cut into its parts, and under it the bytes that came back from the server, with every byte the same.
image: figures/graph-tape.webp
```

The strip is the graph, drawn to scale. This is what is in it:

```rust source=analysis/core/src/export/records.rs item=DocumentGraph
/// A whole document at the export boundary, views and layers each in
/// the order they were added to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentGraph {
    pub version: u16,
    pub source: SourceRecord,
    pub views: Vec<ViewRecord>,
    pub layers: Vec<LayerRecord>,
}
```

- The first four bytes are the letters `TGRF`. This is the file's magic
  number, which tells a program that it is a document graph and no
  other kind of file.
- The next two bytes are the `version` of the format, 3.
- The **source** is the text as it was sent, 378 bytes. A graph always
  carries its text, so every offset in it can be looked up without
  another file.
- The **views** are the text itself and every normalized copy of it.
  This document has one view, the text as sent.
  [Views and offsets](../start/views-and-offsets.md) makes more.
- The **layers** are all the other bytes, nine tenths of the file.

Each layer is one record:

```rust source=analysis/core/src/export/records.rs item=LayerRecord
/// One layer instance: its name, schema, item count, status and
/// provenance, and for a complete layer the bytes its codec wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRecord {
    pub layer: String,
    pub instance: String,
    pub schema: u16,
    pub len: u32,
    pub status: StatusRecord,
    pub provenance: ProvenanceRecord,
    pub body: Option<Vec<u8>>,
}
```

The `body` holds the annotations, and everything before it is the
layer's header. The `provenance` in the header says which step wrote
the layer, in which version, with which model and from which layers.
For the vectors it also names the processor that computed them.
Open **Every field of the graph** under the strip and find `device` in
the last layer. That name is why a graph's size differs from one
machine to the next. It was 37 bytes long on the machine this lesson
was written on, so if yours is 30 bytes long, your graph is 7 bytes
shorter.

In a short document the header can be larger than the annotations. The
eight boundaries take 44 bytes, and their whole record is 245. The
largest record is the last one: four vectors of 256 numbers, at four
bytes per number, are 4,096 bytes by themselves.

Now the lower strip. The server sent back as many bytes as it was
sent, and the block compared the two, one byte at a time. Every byte
is the same. The format guarantees this. The server always writes the
same document as the same bytes. That is useful in two ways.

- You can tell whether two graphs are the same document by comparing
  one short hash. The answer of the first block has it already, though
  the picture does not show it. Its receipt has a `result_id`, and that
  is the SHA-256 of the graph's bytes written in hexadecimal.
- Run the first block again and you get the same bytes again. So when
  the hash of a document does change, something behind it changed: the
  text, a setting, a step, a model or the machine.

If you keep only the bytes, you can still get the messages from them
later. `InspectDocumentGraph` takes the bytes and answers with the same
nine layers that the first block got, in the view and the offset unit
you ask for.

## What the server does with a damaged file

A saved file can be cut short or damaged. This block can do that damage
for you, so you can see what the server does with it. Put a number in
the box **Change byte**, and the block flips one bit of that byte before
it sends the graph.

Put `0` in the box and click **Run**. Byte 0 is the `T` of `TGRF`, and
it becomes a `U`. The server answers `INVALID_ARGUMENT` and says why:
`not a document graph (bad magic)`.

Try `4`. That byte holds the version, and the 3 becomes a 2. The
server says `document graph format 2, this build reads 3`. It does not
try to read a format it does not know.

Try `100`. That byte is a letter of the text: the `s` of `servant`
becomes an `r`. The server says that `the source bytes are not the
source text's UTF-8`. The text is in the graph more than once, as the
bytes that were sent and as the text that the offsets point into, and
the copies must agree.

In all three cases the server gives back only the error. It never
returns half a document.

Now try `9000`. That byte is in the body of the last layer, among the
numbers of the vectors. This time the server accepts the graph, and the
bytes that come back are the bytes you sent, with your change in
them. One number of one vector is a little different now, and the
server cannot know that. It checks the structure: that the file is
complete, that every annotation lies inside the text, that every link
leads to something that exists. The file has no checksum of its own, so
to catch a change like this one, store the `result_id` beside the
graph, and compare the hash when you load it.

Clear the box before you go on.

## The graph in other formats

The graph's own format is for TurboEmbed. Other tools read other files:
taggers and parsers are trained on CoNLL-U, a table with one word on
each line. The annotation tool brat keeps its marks in a separate file,
and a spreadsheet reads CSV. The last block sends the graph to
`FormatDocument` and gets it back as one of those files. It needs the
graph of the first block too. Click **Run**.

```turbo run export
graph: journey.graph
format: tsv
caption: The graph of the first block written out as a table of its 71 words, one line per word, with the place names tagged in the column entity.
image: figures/graph-export.webp
```

The choices under **Format** come from one more call,
`ListOutputFormats`. It lists the formats that the server can write and
the layers that each of them needs. This graph has the layers for these
seven:

| Format | File | What it is |
|---|---|---|
| `brat` | `.ann` | brat standoff annotations: the entities and the relations between them |
| `conllu` | `.conllu` | CoNLL-U, the ten columns of Universal Dependencies |
| `csv` | `.csv` | one line per word, separated by commas |
| `jsonld` | `.jsonld` | the sentences, tokens, entities and chunks as JSON-LD, with the provenance of every layer |
| `markdown` | `.md` | a report to read |
| `tsv` | `.tsv` | one line per word, separated by tabs |
| `warc` | `.warc` | a WARC/1.1 web archive |

For `brat`, save both `journey.ann` and `journey.txt` in the same
folder. The annotations count Unicode code points from the start of
that exact text. The blank line between paragraphs counts too. The
[brat format](https://brat.nlplab.org/standoff.html) keeps the text
separate so you can read it without the marks.

The `tsv` file has a line of column names and then 71 lines, one for
each word:

```text
sentence	token	start	end	text	pos	lemma	stem	entity	stopword
0	0	2	7	Round				O	false
```

Scroll to token 10. It is `London`, and its column `entity` reads
`B-location`. This is BIO tagging, the usual way to write names one
word per line. `B` is the first word of a name, `I` is a later word of
the same name, and `O` is a word outside any name. `Hong Kong`, tokens
53 and 54, reads `B-location` and then `I-location`. So each line joins
three layers: the sentences, the tokens and the entities.

Three columns are empty: `pos`, `lemma` and `stem`. No step of this
profile wrote those layers, and an export has only what the graph
holds. It goes the other way too. The chunks and the vectors are in
the graph, and this table has no column for them. Every format here
leaves something out, because each was made for one use. Only the graph
holds everything, so the graph is the file to keep.

Run the first block with the sentence about Kevin Windsor, then run this
one. The graph and the brat
file keep both readings of the second *Windsor*. In the TSV file,
that word has `O` because both scores fall below the cutoff of 0.80
for this step. Even if both scored higher, the table has room for
only one tag per word.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The first command replaces `journey.graph` if you
already have a file of that name. Use a fresh name in all three
commands if you want to keep it.

```sh
cargo run -p turbo-manual-examples --example graph -- \
    --max-tokens 48 \
    --save journey.graph \
    --text '# Round the world in eighty days' \
    --text 'Mr. Phileas Fogg left London on 2 October 1872 with one servant and one bag.' \
    --text '## East to India' \
    --text 'He went by rail to Brindisi and by steamer to Suez. The Mongolia took him down the Red Sea to Bombay.' \
    --text '## Across the Pacific' \
    --text 'From Calcutta he sailed to Hong Kong and Yokohama. He crossed the Pacific to San Francisco and took the train to New York.'
```

The [graph program](../examples/graph.rs) makes the first block's
call, prints the layers and saves the graph in the file named by
`--save`:

```text
9 layers over 378 bytes of text: 207 annotations. The graph is 11617 bytes.

layer                           written by                    annotations  made from
turbo:structure                 turbo-structure:blocks                  9  turbo:view
turbo:sentences                 turbo-sentdetect:rules                  8  turbo:view
turbo:tokens                    turbo-tokenize:uax29-untyped           71  turbo:view, turbo:sentences
turbo:boundaries                turbo:structure-boundaries              8  turbo:sentences, turbo:structure
turbo:entities                  turbo-geo:names                         9  turbo:view, turbo:tokens
turbo:subwords                  turbo:subwords                         87  turbo:view, turbo:tokens
turbo:chunks                    turbo:chunker                           4  turbo:sentences, turbo:subwords, turbo:boundaries, turbo:structure
turbo:levels                    turbo:level-builder                     7  turbo:view, turbo:sentences, turbo:chunks, turbo:structure
turbo:embeddings<turbo:chunks>  turbo:chunk-vectors                     4  turbo:subwords, turbo:chunks

Saved 11617 bytes as journey.graph.
```

`turbo:view` in the last column is the text itself. The count of the
graph's bytes, here and in the next output, is the one from the
machine this lesson was written on, as
[The graph as bytes](#the-graph-as-bytes) explains. The
[roundtrip program](../examples/roundtrip.rs) reads that file and
sends it:

```sh
cargo run -p turbo-manual-examples --example roundtrip -- \
    --graph journey.graph
```

```text
Sent 11617 bytes. The server read 9 layers and 1 view and sent back 11617 bytes: every byte is the same.
```

The [export program](../examples/export.rs) reads the same file and
prints the file the server made of it:

```sh
cargo run -p turbo-manual-examples --example export -- \
    --graph journey.graph \
    --format tsv
```

These are its first lines:

```text
tsv, text/tab-separated-values; charset=utf-8, 2183 bytes, 72 lines.

sentence	token	start	end	text	pos	lemma	stem	entity	stopword
0	0	2	7	Round				O	false
0	1	8	11	the				O	false
```

The first command left `journey.graph` in the folder you ran it in.
Delete the file when you are done.

## Where to go next

Three things to try:

- In the first block, delete the two lines that start with `##` and
  click **Run**. The structure layer goes from nine annotations to
  five, since the two inner sections and their headings are gone, and
  the text has six sentences where it had eight. The three chunks are
  still cut where the paragraphs end. Then run the second block again:
  the graph has another size, and it still comes back byte for byte.
- In the second block, try other numbers in **Change byte**. Point at
  a part of the strip to see where its bytes start. Some changes the
  server refuses, each with its own reason, and some it accepts.
- In the third block, choose `markdown` and click **Run**, then
  `brat`. The report is made for a person and the standoff file for a
  tool, and neither has the vectors.

The reference pages have the rest:
[Document inspection, projection and export](../../docs/grpc-inspect.md)
for these calls and the other ways to look into a graph,
[the analysis service](../../docs/grpc-analysis.md) for the profiles
and their steps, and [Document analysis](../../docs/analysis.md) for
how layers, views and provenance are built.
