# The manual's run blocks as Rust programs

Every Run button in the [manual](../../manual/SUMMARY.md) makes one
gRPC call. Each of those calls is also a small Rust program here, so
what a lesson shows in the browser can be run from a terminal and
copied into a service of your own.

| Piece | Where | What it is |
|---|---|---|
| The programs | [`manual/examples/`](../../manual/examples) | One file per run block, named as the block is. They sit with the lessons, which show them |
| This crate | `examples/manual/` | Builds each program as an example, reads its settings from the command line, and tests it |

## Running one

Start a server as the lesson does, then run the block's program with
the block's settings. A lesson page prints this line under each block,
with the texts and the model you have set there:

```sh
cargo run -p turbo-manual-examples --example embed -- --text 'The cat sat on the mat.' --text 'A kitten rested on the rug.'
```

```text
potion-base-8M: 2 vectors of 256 numbers
1.000  0.400
0.400  1.000
```

Each setting of the block is one `--key value`, and a setting that may
repeat is given once per value. The quotes are for a POSIX shell (sh,
bash, zsh): another shell needs its own. The programs call
`http://127.0.0.1:8081`, where the lessons start their server. Name
another with `--server URL`.

A program that fails prints why, with every cause, and exits with
status 1. A setting its block does not have is such a failure, named
before any call is made: `--modle is not a setting of this block: it
takes --model, --text, --server`. A line it cannot read as settings
exits with status 2.

## What a program looks like

[`manual/examples/embed.rs`](../../manual/examples/embed.rs) is the
whole of `run embed`: it builds a `ModelInferRequest` with the generated
stubs from `turbo-client`, sends it, and prints the cosine between every
pair of vectors. Nothing is wrapped: the request you read is the
request that is sent. It reads the vectors as four-byte floats (`FP32`)
and refuses an answer in another datatype. A text with nothing in it to
embed may come back as zeros, and its cosine with any vector prints as
0.000, as the lesson's page draws it.

[`manual/examples/nearest.rs`](../../manual/examples/nearest.rs) is
`run nearest`: one `--query` and every `--text` go in one request,
every vector is scaled to length 1, and the texts are printed nearest
first with their cosine to the query and its angle in degrees. Of two
texts with the same cosine the earlier comes first. No query, a second
query or no text is refused before any call is made.

[`manual/examples/cosine.rs`](../../manual/examples/cosine.rs) is
`run cosine`: exactly two `--text` go in one request, both vectors are
scaled to length 1, and their cosine is added up dimension by
dimension in f64. It prints what each of eight groups of dimensions
adds and the total so far, how many products are positive and negative and what each kind
adds, how many of the largest products reach half the cosine, and the
cosine with its angle. Any other number of texts is refused, naming how
many were given.

[`manual/examples/centroids.rs`](../../manual/examples/centroids.rs)
is `run centroids`: every `--example 'label: sentence'` and every
`--text` go in one request, each label's example vectors are averaged
and normalized to length 1, and each text is given the label of the
nearest centroid. The mean, the dot product and the softmax are written
out in the program, in f64 as the library computes them. It prints each
label's example count and the length of its plain average, then each
text's cosine with every centroid, the winner and its probability at
temperature 0.1. A label whose examples average to zeros is refused by
name rather than printed as NaN.

[`manual/examples/kmeans.rs`](../../manual/examples/kmeans.rs) is
`run kmeans`: every `--text` goes in one request, and the vectors that
come back are divided into `--k` clusters (3 when left out) by the
library's own spherical k-means trainer, `train_voronoi_centroids` from
`turbo-analysis-embed`, from `--seed` (1 when left out). It does no
sums of its own: it prints each text under its cluster with its cosine
to that cluster's centroid, then the trainer's count of texts in each
cluster and mean cosine. With `--restarts N` (50 when left out, 0 for none) it
trains once for each seed from 1 to N and names the best mean cosine,
the first seed that reaches it and how many do. Fewer texts than
clusters is refused before any call is made.

[`manual/examples/cuts.rs`](../../manual/examples/cuts.rs) is
`run cuts`: the `--text` paragraphs, joined by blank lines, go to
`AnalyzeDocumentProgressive` with the profile `default-v1` and a budget
of `--max-tokens` tokens a chunk (64 when left out). The answer's graph
then goes to `ProjectChunks`, which also gives the chunks that greedy
chunking makes at the same budget. It prints both, chunk by chunk: the
sentences, the tokens, the cost of the boundary the chunk ends at, its
size penalty and the two together, and the total of each. A chunk over
the budget is marked `over`. For a text with several top-level sections
it prints only the server's chunks.

[`manual/examples/solve.rs`](../../manual/examples/solve.rs) is
`run solve`: the same call, then the table the optimizer fills, one
entry for each sentence, from the last one back. Each entry is the
lowest cost of splitting the text from that sentence on, worked out by
the library's own optimizer, `segment` from `turbo-chunker`, with the
boundary costs and token counts of the answer. It prints how many
candidate chunks start at the sentence, where the best of them ends,
and what that chunk and the rest cost. Then it prints where the text is
split, which must be the server's chunks, and how many candidate chunks
the table needed against how many ways there are to split the text. A
text with several top-level sections has no single table, and the
program says so instead.

[`manual/examples/views.rs`](../../manual/examples/views.rs) is
`run views`: the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with the normalization steps named by
`--step` (`turbo:normalize` when none is given, and
`turbo:normalize:case-fold` last with `--fold yes`) and then `turbo-tokenize:uax29-untyped`, with
the answer asked for on the last view. In a `--text` line `\u{AD}`
stands for the character U+00AD. Each word's place in the text as sent
is its place in the view walked up through every view's edits with the
library's own `Alignment` from `turbo-analysis`. It prints every place
the text as sent and the view differ, each character as its code point,
and every word whose bytes as sent are not what the view reads, with
its place in both. It needs no model.

[`manual/examples/normalize.rs`](../../manual/examples/normalize.rs) is
`run normalize`: the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with the normalization steps named by
`--step`, in their order, and each `--query` goes in a call of its own
with the same steps, or is looked for as typed with
`--normalize-query no`. It prints how many queries each view has, and
each place of each query in the last view and in the text as sent,
mapped back one view at a time with the library's own `Alignment`. It
needs no model.

[`manual/examples/pairs.rs`](../../manual/examples/pairs.rs) is
`run pairs`: the words of every `--pair 'word | word'` go in one call,
a vertical bar between them, to `AnalyzeDocumentProgressive` with the
normalization steps named by `--step`. It prints each pair's lengths in
bytes and the first view in which the two words are the same bytes. It
needs no model.

[`manual/examples/offsets.rs`](../../manual/examples/offsets.rs) is
`run offsets`: the same method with `turbo-tokenize:uax29-untyped`
alone, called three times, the words' places asked for in UTF-8 bytes,
UTF-16 units and code points. It prints the text's length in all three
and every word's place in all three, the unit named by `--offsets`
(`utf16` when it is left out, `utf8` or `code-point`) marked with `*`.
It fails if the three answers do not hold the same words. It needs no
model.

[`manual/examples/tokens.rs`](../../manual/examples/tokens.rs) is
`run tokens`: the `--text` lines, joined by line breaks, go to the same
method with `turbo-sentdetect:rules`, `turbo-tokenize:uax29-untyped`
and `turbo:subwords`, for `--model` (the server's default embedding
model when it is left out), with every place in UTF-8 bytes. It prints how
many sentences, words and subwords the text has and its length in
bytes, then a table of the sentences with the words and subwords whose
bytes overlap each, then a table of the words with each one's
sentence, its text and the subwords the server gives to it, each with
its id. Subwords the server gives to no word are listed last. Its tests hold the
three layers to the library's own sentence detector, word tokenizer
and the test model's tokenizer, run in the test.

[`manual/examples/stems.rs`](../../manual/examples/stems.rs) is
`run stems`: the `--text` lines, joined by line breaks, and the
`--query` go to `AnalyzeQuery`, each in a call of its own, in the
language `--language` names (`en` when it is left out). It prints how
many words, stopwords and stems the text has, what the query finds in it
as it is written and by its stem, and one row for each stem with the
words that have it. The ten languages it takes are the ones the server
has both a stemmer and a list of stopwords for; any other is refused
before a call is made. It needs no model.

[`manual/examples/lemmas.rs`](../../manual/examples/lemmas.rs) is
`run lemmas`: the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with six steps, which find the words, mark
the stopwords, cut each word to its stem and have `--model` say its part
of speech and its lemma (when it is left out, the first model served
that does both). It prints one row for each word that is not a stopword,
then the stems that have several lemmas and the lemmas that have several
stems. The lesson's own model has a licence to agree to, so its printout
is tested only when `TURBO_MANUAL_MODELS_SERVER` names a server that has
the model loaded.

[`manual/examples/parse.rs`](../../manual/examples/parse.rs) is
`run parse`: the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with three steps, which find the sentences
and the words and have `--model` say each word's head and relation (when
it is left out, the first model served that parses). For each sentence it
prints one row for each word, indented by as many steps as the word is
from the root, with its head and its relation, and under them the
subject and the object of the root where it has them, or its passive
subject and its agent. The lesson's own model has a licence to agree to,
so its printout is tested only when `TURBO_MANUAL_MODELS_SERVER` names a
server that has the model loaded.

[`manual/examples/triples.rs`](../../manual/examples/triples.rs) is
`run triples`: the same call, and from its answer one row for each verb
with a subject and an object, with the pattern that found it. The
program gives three patterns in spaCy's format to the library's
`DependencyMatcher`, which runs in the program itself: one for a verb
with a subject and an object of its own, one for a passive verb, and one
for a verb that shares the subject of the verb it is joined to. For a
text with no such verb it says so.

[`manual/examples/checks.rs`](../../manual/examples/checks.rs) is
`run checks`: the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with the step that finds PII. For each
number of the text that looks like a card number, an IBAN or a Spanish
DNI it prints what the server reports it as, what the server reports
for a part of it, or that it was not found, and the sum behind its check
digit. The program does the sums itself, and its tests hold them to the
library's.

[`manual/examples/pii.rs`](../../manual/examples/pii.rs) is `run pii`:
the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with the steps that find PII and score it.
It prints one row for each kind, with what was found, how the server
knows it and the points it adds, and then the score. With `--mask`
(`stars`, `last-four` or `placeholders`) the request also carries a
`RedactionPolicy`, and the program prints the rewritten text, the score
of the text it sent and, from a second call, the score of the new one.
An answer about PII does not repeat the values, so the program takes
them from the text it sent.

[`manual/examples/money.rs`](../../manual/examples/money.rs) is
`run money`: the sample text named by `--sample`, or the `--text`
lines, joined by line breaks, goes to `AnalyzeDocumentProgressive` with
the one step `--step` names. `turbo-numeric:money` reads the currency of
each amount by its sign, `turbo-numeric:document-money` goes by the rest
of the text or by `--home-country`, and `turbo-numeric:converted-money`
also converts the amounts into `--target-currency`, at the rate of
`--publication-date` or of the first full date in the text. The program
prints one row for each amount, with its currency, what decided it and
what it comes to, and below them how often the text names each country,
the date, the rate and how many amounts were converted. An amount whose
currency the text does not say is `undecided`, and a line below has the
reason. The third step needs a server started with `--exchange-rates`.
[`ecb-rates.csv`](ecb-rates.csv) is a small file of rates for the
lesson, six days and nine currencies of the European Central Bank's
reference rates; its record is in
[docs/licences.md](../../docs/licences.md#ecb-euro-foreign-exchange-reference-rates).

[`manual/examples/tiers.rs`](../../manual/examples/tiers.rs) is
`run tiers`: the sentences `--text` and `--other` go to `ModelInfer` in
one call for each served name in `--models` (two to four, separated by
commas), one call after another. It prints what each name runs on and
the type it computes in, then how far its vector for the first sentence
is from the first name's, as a cosine and as an angle, and then the same
for the two sentences in each name's own vectors. With `--device gpu` it
stops with a reason when the server has no GPU.

[`manual/examples/trips.rs`](../../manual/examples/trips.rs) is
`run trips`: the sentence `--text` goes to `ModelInfer` for each served
name in `--models`, `--rounds` times (20 when it is left out, at most
40), and each round starts with another name. It prints the median, the
shortest and the longest round trip of each name, in how many rounds a
name was back before the first one, and whether a tossed coin could do
that too. These are round trips from the program to the server and back;
`turbo-bench` measures the speed of a model. What the two programs share
is in `src/copies.rs`.

[`manual/examples/stream.rs`](../../manual/examples/stream.rs) is
`run stream`: the whole sample text named by `--sample`, one of the
files under `demo/static/samples/texts/`, goes to
`AnalyzeDocumentProgressive` with the profile `default-v1` and
`--model` (the server's default embedding model when it is left out). It
prints a line the moment each event arrives: the milliseconds since it
sent the call, the event's number, the event, and for each finished
step its stage, how long it ran on the server and each layer it wrote
with its number of annotations. It ends with how many events arrived and
when. With `--stop-after N` it cancels the call once N events have
arrived. With
`--deadline-ms N` the request carries a deadline of N milliseconds as
`grpc-timeout`, and the program prints the status the call ended with:
the server's `DEADLINE_EXCEEDED`, after a `CANCELLED` receipt that
lists the steps that ran, or tonic's own `CANCELLED: Timeout expired`
when the time is up before the server has answered at all. A sample
name with a folder in it, or one that is not there, is refused before
any call is made, naming the samples there are.

[`manual/examples/recall.rs`](../../manual/examples/recall.rs) is
`run recall`: the sample text named by `--sample` is split into
sentences by `AnalyzeDocumentProgressive`, and the vectors of
`--calibrate` of them (100 when it is left out), evenly spaced through
the text, give every dimension its range for int8. Then every sentence
and every `--query` go to `ModelInfer` with those ranges, and one run of
`--model` (the server's default embedding model when it is left out) answers
with the vectors as float32, int8 and binary. It prints what each form
takes in bytes, and for each query how many of the ten sentences that
float32 finds are also found by int8, by binary, and by binary with the
first `--candidates` (40 when it is left out) compared again by float32.
A call has as many texts as the model's metadata says it takes, and
1,000 at most.

[`manual/examples/quantize.rs`](../../manual/examples/quantize.rs) is
`run quantize`: the same calibration, and then one `--text` with the same
three outputs. It prints the first eight dimensions, each with its
value, its range, its int8 code, what the code reads back as and its
bit, then the dimensions whose value is outside its range, and the
cosine between the vector and its codes read back. Its tests hold the
server's codes and bits to the rules the lesson states.

[`manual/examples/values.rs`](../../manual/examples/values.rs) is
`run values`: the `--text` lines, joined by line breaks, go to
`AnalyzeDocumentProgressive` with the six steps that find numbers,
amounts of money, quantities, dates, the document date and times.
None of them needs a model. It prints how many mentions the text has,
how many annotations of each kind and the document date, and then one
row for each mention: the bytes it covers, its words, and what each
step found there, one column for each kind of value. Annotations that
overlap make one mention.

[`manual/examples/filters.rs`](../../manual/examples/filters.rs) is
`run filters`: the `--query` goes to `AnalyzeQuery`, with `--today`
(a day written as `YYYY-MM-DD`) as the day that words such as "in 80
days" are counted from. It prints the free text, which is what is left
for a search engine to match as words, and one row for each filter the
server made from a value in the query: its kind, the words it came
from, and the comparison with its value. A `--today` that is not written as a day is refused before
any call is made.

[`manual/examples/graph.rs`](../../manual/examples/graph.rs) is
`run graph`: the `--text` lines, joined by blank lines, go to
`AnalyzeDocumentProgressive` with nine steps, from the blocks of the
text to a vector for each chunk, a budget of `--max-tokens` tokens a
chunk and `--model` (the server's default embedding model when it is left
out). It prints one row for each layer of the document graph in the
answer: the step that wrote it, how many annotations it has and the
layers it was made from. With `--save FILE` it writes the graph's bytes to that
file, for the next two programs.

[`manual/examples/roundtrip.rs`](../../manual/examples/roundtrip.rs) is
`run roundtrip`: the file `--graph` names goes to
`RoundTripDocumentGraph`, which reads the graph, builds the document
again and writes it out a second time. It prints what was sent, how
many layers and views the server read, and whether every byte that
came back is the byte that was sent. With `--change N` it flips the
lowest bit of byte N first; a graph the server then refuses is an
answer, printed in the server's words. A file that is not there is one
sentence that names the program that writes it.

[`manual/examples/export.rs`](../../manual/examples/export.rs) is
`run export`: the file `--graph` names goes to `FormatDocument` with
`--format` (`tsv` when it is left out). It prints the format, the
file's media type, its size in bytes and in lines, and then the file
the server wrote.

[`manual/examples/blocks.rs`](../../manual/examples/blocks.rs) is
`run blocks`: a page of Markdown, the sample text named by `--sample`
or the `--text` lines, goes to `AnalyzeDocumentProgressive` with the
one step `turbo-structure:blocks`. It prints the size of the page, how
many blocks it has and how deep they are nested, and the size of the
graph. Then it prints the outline: every block under the block it is in,
with its number, its bytes in the page and its kind, and the first line
of its text when no other block is inside it. With `--save FILE` it
writes the graph's bytes to that file, for the next program. It needs no
model.

[`manual/examples/context.rs`](../../manual/examples/context.rs) is
`run context`: the file `--graph` names goes to
`InspectDocumentWindow`, which gives back the page's text and its blocks
with no new analysis. The program puts together each passage (a
paragraph, a row of a table below its header, or a piece of code) and
its context: the headings of the sections it is in, the first paragraph
of every list item or quote it is in, and the column names of its table.
`--query` and every passage, first by itself and then with its context
in front, go to `ModelInfer` with `--model` (the server's default
embedding model when it is left out). It prints every passage's place and cosine
both ways, in the order they come in with their context, and the first
three texts as they were sent.

[`manual/examples/models.rs`](../../manual/examples/models.rs) is
`run models`. It only reads: it sends `ListModelCatalog`,
`Capabilities`, one `AnalyzeDocumentProgressive` for the steps that need
no model, and one call to try each named model that the server serves
(`ModelInfer` for embeddings, `AnalyzeDocumentProgressive` with the
model and the one step of its kind for the others). It records no
agreement, installs nothing and loads nothing. `--text` is the sample,
`--question` the question for the embeddings model, and each `--model`
is `ID[=NAME] KIND` (`embeddings`, `pos`, `dependencies` or `lemmas`),
with the card's sentence after it if you like. It prints the catalog's
size and one row for each named model, what the server finds in the
sample with no model, and each loaded model's result. With `--user NAME`
the licences in the table are the ones that user has still to agree to.
A setting it cannot read is refused before any call is made, and a
server started without `--catalog-dir` is one sentence that says so.
The test of the lesson's command against the four real models runs only
when `TURBO_MANUAL_MODELS_SERVER` names a server that has them loaded,
for example `http://127.0.0.1:8081`; it only reads and runs them.

## Tests

```sh
cargo test -p turbo-manual-examples
```

starts a `turbo-kserve` in the process with the repository's small test
model, runs each program's call against it, and holds what the program
prints against the same vectors fetched through the client library. It
also holds the programs to `manual/blocks.md`: every run block has a
program and a build target, every program is some run block's, and a
program takes its block's settings and refuses any other. On
Unix it hands a block's command to a real shell and checks that the
program receives the block's settings unchanged.

How to add a program with a new run block is in
[docs/manual.md](../../docs/manual.md), Adding a run block or a figure.
