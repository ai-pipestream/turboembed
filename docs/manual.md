# The manual

The manual is a set of lessons. Each lesson is one Markdown file under
[`manual/`](../manual/SUMMARY.md) that teaches one idea in ten to twenty
minutes, with a call the reader can make and the real code behind it.
The reference pages in `docs/` say what every option does. A lesson
takes one path through them and explains why.

This page is for people who write lessons. It describes the format, what
the renderer accepts, and the checks a lesson has to pass.

## The pieces

| Piece | Where | What it does |
|---|---|---|
| Lessons | `manual/<part>/<lesson>.md` | The text. Plain Markdown that reads correctly on GitHub |
| Index | `manual/SUMMARY.md` | The parts and their lessons, in reading order |
| Block registry | `manual/blocks.md` | Every live block a lesson may use, and its settings |
| Images | `manual/figures/` | What a figure shows where it cannot run |
| Recorded answers | `manual/recorded/` | Saved server answers for pages with no server behind them |
| `turbo-manual` | `turbo-manual/` | The crate that renders the lessons to HTML and checks them |

The lessons are compiled into `turbo-manual`, so a binary that links it
carries the lessons it was built and tested with.

## A lesson at a glance

````text
---
title: Your first call
summary: Compare two sentences in the workbench, then change one and see what happens to the score.
time: 10 min
needs: task embed
---

# Your first call

Would a search for a cat on a mat also find a kitten on a rug?
Compare these sentences in the workbench.

```turbo run embed
text: The cat sat on the mat.
text: A kitten rested on the rug.
caption: Compare the cat sentence with the kitten sentence in the first row, second column.
```

Change the second sentence to something about interest rates.
What happens to the score?

To try the same comparison from your own program, call `ModelInfer`.

```proto source=server/proto/open_inference_grpc.proto item=GRPCInferenceService.ModelInfer
rpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}
```
````

Three things in it are more than Markdown: the header at the top, the
live block (`turbo run`), and the code excerpt (`source=` and `item=`).
The sections below take them in turn.

## The header

A lesson opens with a block of `key: value` lines between two lines of
`---`. GitHub shows it as a small table above the lesson.

| Key | Required | What it holds |
|---|---|---|
| `title` | yes | The lesson's name. The `# Heading` that follows and the lesson's line in `SUMMARY.md` must say the same |
| `summary` | no | One or two sentences for the index |
| `time` | no | How long the lesson takes, such as `15 min` |
| `needs` | no | What the server must serve for the lesson's buttons to work |

`needs` is a list of `kind name` pairs separated by commas:

| Kind | Names | Example |
|---|---|---|
| `profile` | An analysis profile | `profile default-v1` |
| `task` | A task some served bundle answers | `task embed` |
| `step` | An analysis step, by the name a profile or a bundle's head steps list it under | `step turbo:chunker` |
| `write` | A method that changes the server | `write IndexDocuments` |

A lesson with unmet needs stays readable. Its page lists each need with
its kind and name, so the page's script can compare them with what the
server reports and switch off the buttons that cannot work.

GitHub reads the header as YAML. A value that YAML would read as
structure is refused, so the table GitHub shows is always the header the
renderer read: an empty value, one that holds `: ` or ` #` or ends with
`:`, and one that starts with a quote, a bracket, a brace, a backtick
or one of `> | * & ! % @ # - ? ,`. Reword the value instead of quoting
it.

## The index

`manual/SUMMARY.md` lists the lessons in reading order. A `# Heading`
starts a part, and each list item under it is one lesson:

```text
# Summary

# Getting started

- [Your first call](start/first-call.md)
- [Views and offsets]()
```

An item with an empty link is a lesson that is planned and not written
yet. The index shows it without a link. An index that lists nothing is
refused, and so is an entry that names `SUMMARY.md` or `blocks.md`.

The file follows mdBook's convention, so `mdbook build` can turn the
folder into a plain book in which live blocks appear as code. That
output is a courtesy and is not tested.

## What Markdown a lesson may use

The renderer accepts a fixed subset and refuses everything else with
the file and the line. A lesson therefore never renders one way in the
manual and another way on GitHub.

Accepted:

- headings written with `#`
- paragraphs, with `*emphasis*`, `**strong**`, `` `code` ``, links and
  images
- bullet and numbered lists, nested
- block quotes
- GitHub alerts: a quote whose first line is `[!NOTE]`, `[!TIP]`,
  `[!IMPORTANT]`, `[!WARNING]` or `[!CAUTION]`
- fenced code, with a language
- pipe tables, with column alignment

Refused, with what to write instead:

| Refused | Why | Write |
|---|---|---|
| Raw HTML, in a block or in a line | A lesson must not be able to put markup or script on the page | Markdown, or `\<` for a literal angle bracket |
| Entity references such as `&amp;` | Renderers disagree on which names they know | The character itself |
| Headings underlined with `=` or `-` | A paragraph followed by `---` becomes one by accident | `## Heading` |
| `---` rules | Not needed between sections that have headings | A heading |
| Code indented by four spaces | It cannot name its language | A fenced block |
| Reference links, `[text][ref]` | The destination is far from the text | `[text](destination)` |
| Task lists, `- [ ]` | Lessons have no checkboxes | A plain list |
| Emphasis that is never closed, or whose markers overlap | CommonMark resolves these with rules few readers know | Close each run with the markers it opened with, and nest with the other marker: `**bold and _both_**`. `\*` is a literal star |
| A code span that is never closed | It would swallow the rest of the paragraph or print stray backticks | Close it, or `` \` `` for a literal backtick |
| `\|` missing inside code in a table cell | GitHub splits the cell at the pipe | `\|` |
| Links with a scheme other than `http`, `https` or `mailto` | `javascript:` and its relatives | A relative path or an `https` address |
| A bare address, `https://example.com` or `www.example.com` | GitHub makes it a link and plain Markdown does not | `<https://example.com>`, a link with text, or the address in backticks |
| A bare e-mail address, `user@example.com`, also with its `@` or a dot escaped | GitHub makes it a `mailto:` link, and looks for it after the escapes are gone | `<user@example.com>`, a link with text, or the address in backticks |
| `~~struck~~` and `~struck~` | Strikethrough is GitHub's own | Take the text out, or `\~` for a literal tilde |
| `:name:` with a lower-case name, such as `:smile:` | GitHub draws an emoji when it knows the name | Code in backticks (`std::fmt::Debug` is code), or `\:` for a literal colon |
| `$x$` and `$$x$$` | GitHub typesets the text between as math | `\$` for a literal dollar sign, or code in backticks |
| Footnotes, `[^1]` with its `[^1]: note` | They move the note away from the sentence it explains | The note in the text, or in a `> [!NOTE]` quote |

Everything a lesson writes as text is escaped on the way out. A lesson
checked out with Windows line endings renders the same page: when the
file is read, `\r\n` becomes a line feed, and so does a lone `\r`.
A `<` that no `>` follows is text, as on GitHub.

Every heading gets an id made from its text, the way GitHub makes it:
lower case, spaces as hyphens, punctuation and tabs dropped. `## The
pieces` is `#the-pieces`, and a heading with no letter or digit left,
such as `## ???`, is `#section`. The id stays the same while the heading's text does, so
links to a section keep working.

## Live blocks

A live block is a fenced block whose first line is `turbo`, a kind and a
name. Its body is `key: value` settings.

| Kind | What the reader gets |
|---|---|
| `turbo run NAME` | A Run button that makes one gRPC call and draws the answer |
| `turbo figure NAME` | An interactive figure with its own controls |

````text
```turbo figure chunk-cuts
text: samples/texts/constitution.txt
max-tokens: 128
caption: The cuts the chunker picks for a budget of 128 tokens.
image: figures/chunk-cuts-128.svg
```
````

The settings configure the figure. They are not a protobuf message in
another spelling: the page's module for the block builds the typed
request from the generated code.

[`manual/blocks.md`](../manual/blocks.md) is the registry. It is a table
with one row per block, giving the block's settings and what the reader
gets. A block or a setting that is not in the table is refused with its
file and line, so a typo fails the build and not the reader. Adding a
block means adding its row there in the same change that adds its code.
A manual with no live blocks may leave the file out. Every setting is
optional: the block's code supplies what a lesson leaves unset.

Two settings belong to every block and are not listed per block:

- `caption` is one sentence that says what the block shows. It appears
  under the block, and it is the text a screen reader gets.
- `image` is a picture under `manual/figures/` that stands in for the
  block where it cannot run. A block with an `image` needs a `caption`.

The renderer turns a block into a placeholder element that carries the
kind, the name and the settings as attributes, with a fallback inside
it: the image when there is one, and the block as code. A page with no
script shows the fallback. A page with the manual's script replaces it
with the working figure. On GitHub the block is a short code block.

```html
<figure class="turbo-block" data-turbo-kind="run" data-turbo-name="embed"
        data-set-text="The cat sat on the mat.
A kitten rested on the rug.">
```

A setting that repeats, such as `text` above, has its values joined with
line breaks in one attribute.

## Code excerpts

A lesson that discusses real code quotes it in a fenced block and names
where the quote comes from:

````text
```rust source=analysis/chunker/src/optimizer.rs item=segment_with_trace
pub fn segment_with_trace(
```
````

The quote sits in the lesson, so GitHub shows it. The check finds the
item in the file and requires the quote to be the item's text, or its
first whole lines, so a lesson may quote only a signature. The quote may
start at the item's doc comment or at its declaration. When the code
moves on, the check fails and prints the item as it reads now, ready to
paste.

`source` is the file's path from the root of the repository. `item`
names what is quoted:

| File | `item` names | Examples |
|---|---|---|
| `.rs` | a `fn`, `struct`, `enum`, `union`, `trait`, `const`, `static` or `type` | `segment_with_trace`, `Chunker` |
| `.rs` | the same inside an `impl` or a `trait`, with its owner. A method of `impl Default for Costs` is owned by `Costs` | `Chunker::new`, `Costs::default` |
| `.rs` | an `impl` block or a module, by kind | `impl:Chunker`, `mod:optimizer` |
| `.proto` | a `message`, `enum`, `service` or `rpc` | `CapabilitiesResponse` |
| `.proto` | the same inside a message or a service, with its owner | `AnalysisService.Capabilities` |

A kind before the name picks among items that share it: `struct:Chunker`
is the struct and `impl:Chunker` its `impl` block. Attributes on the
declaration's line, as in `#[repr(C)] pub struct Wire`, are part of it.

The quote must equal the item's first lines, ignoring white space at
the end of each line. When it does not, the check prints the item as it
reads now, ready to paste; an item longer than sixty lines is printed
cut, and the message says where. `source` is a plain path: no `.` or
`..` parts, no empty part.

On the page an excerpt links to its file.

## Links and images

A lesson links the way any Markdown file in the repository does, with a
path relative to its own file. That keeps every link working on GitHub.

| The link leads to | On the page it becomes |
|---|---|
| Another lesson, `../chunking/exact-cuts.md#the-cuts` | That lesson's address, such as `/learn/chunking/exact-cuts#the-cuts` |
| A heading of the same lesson, `#the-pieces` | The same |
| Any other file of the repository, `../../docs/grpc.md` | A link to the file in the repository |
| Another site, `https://...` | The same |

Each one is checked: the lesson and its heading must exist, and so must
the file in the repository. Schemes are read in any case. `#` alone
leads to the top of the page. A link to a file of the repository may
carry a query such as `?plain=1`; a link to a lesson or an image may
not. Every file in the manual folder has a plain path, so an export
writes only inside its folder. Choose a lesson name that still works as
a folder name after you remove `.md`. For example, `start/first-call.md`
becomes `start/first-call`. The name `manual.css` at the top level is
reserved for the stylesheet, and each folder uses `index.html` for its page.

Images come from `manual/figures/` only, as `.svg`, `.png`, `.jpg`,
`.jpeg` or `.webp`. A lesson loads nothing from another host, so it reads
the same with no network. Every image says in its brackets what it shows.

## Checking a lesson

```sh
cargo run -p turbo-manual -- check
```

prints each problem as `file:line: what is wrong`, and exits with a
failure when there is one. Run it from the root of the repository.

| Check | Fails when |
|---|---|
| Index | A lesson file is not in `SUMMARY.md`, or an entry has no file, or their titles differ |
| Header | A key is unknown or repeated, `title` is missing, `needs` is malformed |
| Markdown | Anything outside the subset above |
| Live blocks | A block or a setting is not in `manual/blocks.md` |
| Links | A lesson, a heading, an image or a file of the repository does not exist |
| Excerpts | A quote is no longer the text of its item |

The same checks run in CI as `bench/tests/tree/manual.rs`, with the
repository's other tree checks. That test also plants faults in a copy
of the manual (an unlisted lesson, a missing file, broken links, a
drifted excerpt, an unknown block) and requires the check to name each.
The header and Markdown checks are held by the crate's own tests.

## Reading the lessons

The lessons read on GitHub as they are, starting from
[`manual/SUMMARY.md`](../manual/SUMMARY.md).

The workbench serves them as pages under `/learn/`
([demo.md](demo.md), The Learn area). While you write, name the folder
and every reload shows the file as you saved it, or the problems that
keep it from rendering:

```sh
turbo-kserve ... --workbench-listen 127.0.0.1:8080 --workbench-manual-dir manual
```

Then open `http://127.0.0.1:8080/learn/`. `turbo-kserve-demo
--manual-dir manual` does the same in front of a server that is
already running.

The folder holds its own files. A symbolic link anywhere under it is a
problem, like a lesson that does not render, so the pages never show a
file from outside the folder; so is a pipe or a device, which would
never finish reading, and a file name that is not UTF-8.

To write them out as files:

```sh
cargo run -p turbo-manual -- export out --base /
```

writes one HTML page per lesson, the index, the stylesheet and the
images into `out`, for any server of static files. `--base` is the
address the pages will be served under, such as `/turboembed/manual/`.
`--manual DIR` reads the lessons from a folder while you edit them;
without it the lessons built into the binary are written.

The pages are plain HTML with one stylesheet. They follow the reader's
light or dark setting, fit a phone's width, and need no script: a live
block shows its fallback.

## Writing rules

- One idea per lesson, ten to twenty minutes.
- Open with what the reader will have done by the end, and put the
  first call on the first screen.
- Explain a concept where the reader first needs it, with the call that
  shows it. A lesson is a path through the product, and the reference
  pages are where the complete lists live.
- Every figure has a `caption`: one sentence that says what it shows.
- Quote real code as an excerpt, never as a paraphrase.
- Run every call on a real model with its real weights, the kind a
  reader would serve. The small bundles under `testdata/` exist for the
  test suite: their numbers mean nothing, so no lesson uses them.
- Let the result do the persuading. Show the answer and say what it
  means, and leave out words that tell the reader how to feel about it,
  such as "powerful" or "blazing fast". A number with its setup beside
  it is worth more than an adjective.
- Teach, and leave the reader wanting to use it: each lesson ends with
  something the reader can now do with their own text.
- End with two or three things to try, and links to the reference pages
  under `docs/`.
- Sample texts are in the public domain or ours. A lesson that needs a
  model with licence terms to accept says so before the step that
  fetches it.

## Where the code is

| What | Where |
|---|---|
| Header | `turbo-manual/src/header.rs` |
| Blocks: headings, lists, quotes, alerts, tables | `turbo-manual/src/block.rs` |
| Fenced code, and what the fence line means | `turbo-manual/src/code.rs` |
| Inline text, links and emphasis | `turbo-manual/src/inline.rs`, `turbo-manual/src/emphasis.rs` |
| Live blocks and the registry | `turbo-manual/src/live.rs` |
| Excerpts | `turbo-manual/src/excerpt.rs`, `turbo-manual/src/scan.rs` |
| Links | `turbo-manual/src/links.rs` |
| The page around a lesson | `turbo-manual/src/page.rs`, `turbo-manual/assets/manual.css` |
| The pages under `/learn/` | `turbo-web/src/learn.rs` |
| The tree test | `bench/tests/tree/manual.rs` |

The block tree itself comes from `analysis/markdown-parser`, the parser
that reads users' documents.
