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
| Examples | `manual/examples/` | Each run block as a Rust program, shown under the block with the command that runs it |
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

The server lists every profile it knows, whatever is loaded, so the
page holds a need against the models that are loaded:

| Need | Met when |
|---|---|
| `task NAME` | A loaded model answers the task |
| `profile NAME` | The server lists the profile and a loaded model provides each of the profile's required bundles: a task (`TASK_EMBED`, `TASK_RERANK`, `TASK_EXTRACTIVE_QA`), `embed.sparse` (a model that gives learned sparse terms), `head.any` (a model with some task head), or one `head.*` |
| `step NAME`, a model's head step | A loaded model lists the step in its head steps. `turbo-tagger:heads` is met by any model with a head |
| `step NAME`, listed by a profile | One profile that lists it has its required bundles loaded |
| `step NAME`, any other | Not held back. The server runs some steps with no model, such as `turbo-keywords:yake`, and does not list them, so the page cannot tell one from a step that does not exist. The call answers |
| `write NAME` | The server answers the method and the workbench forwards it |

Name the need that a loaded model decides. For a parsing lesson that is
`step turbo-tagger:dependencies`, not a step of the default pipeline.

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
script shows the fallback. In the workbench the page's script puts the
working block in its place. On GitHub the block is a short code block.

```html
<figure class="turbo-block" data-turbo-kind="run" data-turbo-name="embed"
        data-set-text="The cat sat on the mat.
A kitten rested on the rug.">
```

A setting that repeats, such as `text` above, has its values joined with
line breaks in one attribute.

A run block's placeholder also holds the block as a Rust program, in a
closed section titled "The same call in Rust": the text of
`manual/examples/NAME.rs`, and under it the command that runs the
program with the block's own settings.

```sh
cargo run -p turbo-manual-examples --example embed -- --text 'The cat sat on the mat.' --text 'A kitten rested on the rug.'
```

Each `key: value` line of the block is one `--key 'value'`, in the
block's order, quoted so that a POSIX shell (sh, bash, zsh) passes
the value on unchanged whatever it holds, and the page says which
shells the line is for. Another shell needs its own quoting.
`caption` and `image` describe the block and are not passed.

## What a live block does in the workbench

A lesson page served by the workbench ends with the workbench's own
script. The page reads without it. With it, the script asks the server
three things before it touches a block: what it serves (`Capabilities`),
which writes the workbench forwards (`Describe`) and whether its models
are loaded (`ServerReady`). From the answers it does three things.

1. **It says what hardware the server found.** Under the lesson's
   needs, one line lists every device (`CPU`, `CUDA`, `Intel Level Zero`,
   `Apple Metal`, `Hailo`, `Intel NPU`), and opens to say which backends
   found no device, failed their probe, or are not in this build. A run
   block's answer names the device that answered.
2. **It holds the lesson's `needs` against the server.** A need that is
   not met gets its reason and what provides it, next to the need. The
   lesson stays readable. Its Run buttons are off, each with the first
   reason. A server that is up and still loading its models is not read
   as one that lacks them: the page says it is loading, asks again
   every two seconds, and turns the buttons on when the server is
   ready. After 150 tries it gives up and says to load the page again
   when the server is ready.
3. **It brings each block to life.** A `turbo run` block gets its
   settings in boxes the reader may change, a Run button, a Stop button
   while the call is open, the time the round trip took as the browser
   measured it, the answer as the block's recipe draws it, and "Show the
   call". A call that fails shows its gRPC status and the server's
   message.

A block whose recipe names a tab ends with a link, such as "Open in the
Embed tab". Following it opens that tab with the block's texts as the
reader has them, in place of what the tab held. A page with no
workbench beside it has no such link.

"Show the call" lists the method by its full name and every field of
the request message with its type and the value this block sends. The
list is read from the generated descriptors, so it cannot drift from
the proto.

Under the fields, "The same call in Rust" is the block's program from
`manual/examples/` and the command that runs it. The command follows
the reader: it names the texts now in the box and the model now picked,
so pasting it into a terminal makes the call the Run button makes.

Every call is binary protobuf through the generated Connect clients,
the same path the workbench's tabs use.

## Adding a run block or a figure

A block is three things in one change: its row in `manual/blocks.md`,
its code under `demo/web/src/learn/`, and its name in the registry. A
run block is a fourth: its Rust program under `manual/examples/`. Three
tests hold them together. `turbo-manual check` refuses a lesson that
names a block or a setting the table does not have, and a run block
that has no program. The page's unit test `learn-registry` fails when
the table and the registry differ in either direction. The examples'
own test (`examples/manual/tests/blocks.rs`) fails when the table, the
programs and their build targets differ.

| Piece | File | What it is |
|---|---|---|
| The table | `manual/blocks.md` | One row per block: its settings and what the reader gets |
| The contract | `demo/web/src/learn/contract.ts` | `Recipe`, `Figure`, `Settings`, `Context` |
| A run recipe | `demo/web/src/learn/runs/NAME.ts` | One gRPC call and how its answer is drawn |
| A figure | `demo/web/src/learn/figures/NAME.ts` | One function that draws into its element |
| The registry | `demo/web/src/learn/registry.ts` | Block names to code |
| A run block's program | `manual/examples/NAME.rs` | The same call as a Rust program a reader can run |
| The examples' crate | `examples/manual/` | Builds the programs, reads their settings, and runs each against a server in its tests |

### A run recipe

A recipe has six members, and may have a seventh:

| Member | What it answers |
|---|---|
| `method` | Which method the block calls, from the generated service |
| `off` | Why the block cannot run against this server, or nothing |
| `picks` | What the reader may change: a choice among what the server offers, or the lesson's lines of text |
| `request` | The typed request the settings make. It is what is sent and what "Show the call" lists |
| `call` | The one call, through `ctx.clients`, with `ctx.signal` so Stop ends it |
| `draw` | How the answer is drawn into the block |
| `tab` (optional) | Which tab of the workbench takes the block further, and that tab's fields with what the block holds |

`demo/web/src/learn/runs/embed.ts` is the whole of `run embed` in one
short file, and the place to start from. A `draw` that throws is
reported as an answer the block could not draw, never as a call that
failed: check the answer's shape there (`run embed` requires one vector
per text) rather than draw a table that misleads.

### A run block's program

The program is what a reader copies into a service of their own, so it
is the call and nothing around it: the generated stubs from
`turbo-client`, the request built field by field, the answer printed as
text. `manual/examples/embed.rs` is the one to start from.

| Part | What it is |
|---|---|
| `pub async fn run(settings: &Settings) -> Answer` | The call. It returns the text the program prints, so a test can read it |
| `main` | `finish(run(&Settings::from_args()).await)`: prints the text, or every cause of a failure with exit status 1 |
| `Settings` | The block's settings from the command line: `--key value` for each, and `--server URL` for a server that is not at `http://127.0.0.1:8081` |
| `pub const SETTINGS` and `settings.only(&SETTINGS)?` | The block's settings as `manual/blocks.md` lists them, `text+` for one that may repeat. The program refuses any other by name before it calls, so a mistyped `--modle` is not a run on the first model served, and refuses a setting given twice that may not repeat, as a lesson does |
| `[[example]]` in `examples/manual/Cargo.toml` | The target `cargo run --example NAME` finds, with its `path` to the program |

A program reads an answer the way its page does. Where the page
draws 0 for a vector of zeros, the program prints 0 and not `NaN`, and
it refuses a datatype it does not read where the bytes would otherwise
be misread. The two differ on one point: the page also draws `FP16` and
`BF16` answers, while `embed.rs` reads `FP32` only, to stay short, and
names the datatype it was given. A program also refuses a setting with
no value, as a lesson does.

A new program also gets its name in `RUN` in
`examples/manual/tests/blocks.rs`, its `SETTINGS` in the test there
that holds them to `manual/blocks.md`, and a test that starts a server
in the process, calls `run`, and holds what it prints against the same
answer fetched another way.

### A figure

A figure is one function. It gets its element, the block's settings and
the context, and draws.

```ts
export type Figure = (box: HTMLElement, settings: Settings, ctx: Context) => void | Promise<void>;
```

A figure that a recipe also draws, such as the similarity matrix, is a
plain function both call (`figures/similarity.ts`).

### The drawings there are

The panels of the workbench's Analyze tab are drawings in the same
folder, and the tab calls them from there. Each takes data the caller already holds and
returns what to show, so a lesson's recipe or figure can draw with one
after its own call. None of them makes a call.

| Drawing | Module | It draws from | Where it is shown today |
|---|---|---|---|
| Cosines of a few texts, as a table | `figures/similarity.ts` | Vectors and their texts | A lesson's `run embed` |
| Similarity matrix of a document's chunks | `figures/matrix.ts` | The upper triangle of cosines, the chunks, the units that group them | Analyze, the document views |
| Meaning map | `figures/meaningmap.ts` | Each chunk's place in two dimensions, its terms and its cosine to the next | Analyze, the document views |
| Topic seismograph | `figures/seismograph.ts` | The gaps between sentences with their depth and cost, the cuts, the strategies compared | Analyze, the document views |
| Term river | `figures/river.ts` | Terms and their weight in each chunk | Analyze, the document views |
| Annotated text | `figures/annotated.ts` | The text in segments, each with its annotations | Analyze |
| Normalization X-Ray | `figures/xray.ts` | The `NormalizationXrayProto` of two views | Analyze, Normalization X-Ray |
| Entity constellation and mention strips | `figures/constellation.ts` | Entities, their mentions, relations and sentences | Analyze, the entity views |
| Graph wire inspector | `figures/wire.ts` | A document graph's bytes | Analyze, the wire inspector |

The four document views (matrix, map, seismograph, river) share a
`Link` (`viz/link.ts`): pointing at a chunk in one lights it in the
others. The arithmetic they draw from is in `demo/web/src/viz/`, apart
from the drawing and tested under Node.

A block that shows one of these in a lesson is a new row of
`manual/blocks.md` with its recipe or figure, added with the first
lesson that needs it.

### The context

A recipe and a figure read the server through the context and nothing
else:

| Member | What it holds |
|---|---|
| `clients` | The typed Connect clients |
| `served` | The server's `Capabilities` answer, or nothing when it did not answer |
| `forwarded` | The writes the workbench forwards, from `Describe` |
| `signal` | Aborted when the reader presses Stop or leaves the page |
| `source` | Where answers come from: the live server, or the saved bytes of one answer, decoded by the same generated code |

Code that keeps to the context runs unchanged from a recorded answer,
which is how a page with no server behind it will show the same block.

### The rules every block keeps

- The numbers are on the page as text. A figure that is a picture has
  the same numbers as a table.
- Every mark a reader can point at has a text reading. A matrix cell
  reads "Text 1 and text 2: cosine 0.712". In a drawing, each mark is
  reached with Tab. A table is one stop, its scroll box, and a screen
  reader walks its cells with its own table keys.
- A block that throws while it is set up says so in its own place, and
  the blocks after it still come up. A recipe that throws while it
  builds its request fails that run, with no gRPC status because nothing
  was sent, and the Run button works again.
- A figure that moves is played by the reader, with the shared clock
  (`demo/web/src/learn/clock.ts`): Play, Pause, Back, Step and a
  scrubber over its frames. It opens stopped on its first frame. With
  `prefers-reduced-motion` it opens on its last frame, the finished
  picture, and has no Play. The first figure that moves brings the
  clock's browser check with it; until then its state is tested under
  Node.
- Nothing scrolls the page sideways at a phone's width. A wide figure
  scrolls inside its own box (`turbo-scroll`).
- A time on the page says who measured it. The run block's time is the
  browser's round trip, and says so.
- The arithmetic is apart from the drawing, so `scripts/build-web.sh`
  tests it under Node with no browser. The browser run
  (`demo/web/e2e/learn.test.ts`) presses the buttons against a real
  server.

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
| Live blocks | A block or a setting is not in `manual/blocks.md`, a run block has no program in `manual/examples/`, or a program there belongs to no run block |
| Links | A lesson, a heading, an image or a file of the repository does not exist |
| Excerpts | A quote is no longer the text of its item |

The same checks run in CI as `bench/tests/tree/manual.rs`, with the
repository's other tree checks. That test also plants faults in a copy
of the manual (an unlisted lesson, a missing file, broken links, a
drifted excerpt, an unknown block, a missing example) and requires the
check to name each. The header and Markdown checks are held by the
crate's own tests.

## Keeping the lessons working

It's a rule that if your change breaks a lesson's example, you update
the lesson in the same pull request. The code, the example and the
words around it change together: the numbers a lesson shows, what it
says they mean, and the program in `manual/examples/`.

Two tests run the examples. `examples/manual/tests/blocks.rs` runs each
run block's program against a server in the test, and
`demo/web/e2e/learn.test.ts` opens the lessons in a browser and checks
the numbers they show on the models they name. When one of them fails,
read the lesson before you change the test: the test holds what the
lesson tells its reader.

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

A lesson is public teaching material. Write it for someone who has
never used TurboEmbed and may not know what an embedding is.

- One idea per lesson, ten to twenty minutes.
- Open with the question the lesson answers or what the reader will be
  able to do, and put the first Run button on the first screen.
- Start in the browser. The first thing the reader does is press Run
  in the workbench; setting up a server, the terminal call and the Rust
  program come after it, for readers who need or want them.
- Explain a term before you use it, in plain words. Say what an
  embedding is before the lesson shows a vector, a tensor or `FP32`.
- Give instructions, not descriptions. Write "To generate embeddings,
  call `ModelInfer`." rather than "The server answers one method for
  embeddings.", and "Click **Run**." rather than "The same call, written
  as a live block, is two lines."
- Say what the reader needs before the step that needs it: tools to
  install (Rust, `grpcurl`), downloads, and any licence to accept.
- Give every command in full, with every flag the step needs. A lesson
  that runs in the workbench starts the server with
  `--workbench-listen` and says which address to open.
- After each step, say what the reader will see: the output, the table
  or the message, as it really appears.
- Explain every number the lesson shows: what it measures, its range,
  why it came out as it did, and a second result to compare it with.
  "The first score is 1 because you're comparing the cat sentence with
  itself" and "the score drops to about -0.03" teach; a bare 0.40 does
  not.
- Say plainly what is missing and what fixes it, in the lesson and in
  the messages the page shows. Lead with the plain sentence and put an
  internal id after it, for the developer who needs it: "None of the
  loaded models supports this operation. It needs the step NAME.", and
  "This server cannot run IndexDocuments. The running build does not
  include that call."
- Explain a concept where the reader first needs it, with the call that
  shows it. A lesson is a path through the product, and the reference
  pages are where the complete lists live.
- Every figure has a `caption`: one sentence that says what it shows.
  A block with an `image` must have one; other blocks should.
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
- Sample texts are in the public domain or ours, and come from the list
  under [Sample texts](#sample-texts) where one fits. A lesson that
  needs a model with licence terms to accept says so before the step
  that fetches it.

## Sample texts

Readers come from everywhere, so the samples do too. *Around the World
in Eighty Days* is the story that runs through the lessons: it has
dates, times, money, places, a cast of characters and an itinerary. Use
the others where a lesson needs what they have.

| Text | Good for | Languages cleared for use |
|---|---|---|
| *Around the World in Eighty Days*, Jules Verne (1872) | The running story: tokens, dates and amounts, names, tables, search | [French](https://www.gutenberg.org/ebooks/800), the original; [English](https://www.gutenberg.org/ebooks/103), George M. Towle; [Dutch](https://www.gutenberg.org/ebooks/11318), Gerard Keller; [Finnish](https://www.gutenberg.org/ebooks/46393), Samuli Suomalainen |
| *Universal Declaration of Human Rights*, United Nations (1948) | The same sentence in six languages: embeddings, similarity, centroids | [English](https://www.un.org/en/about-us/universal-declaration-of-human-rights), [French](https://www.un.org/fr/about-us/universal-declaration-of-human-rights), [Spanish](https://www.un.org/es/about-us/universal-declaration-of-human-rights), [Russian](https://www.un.org/ru/about-us/universal-declaration-of-human-rights), [Chinese](https://www.un.org/zh/about-us/universal-declaration-of-human-rights) and [Arabic](https://www.un.org/ar/about-us/universal-declaration-of-human-rights), the UN's official texts |
| *Don Quixote*, Miguel de Cervantes (1605) | Two readings of one scene: similarity, dialogue, chunking | [Spanish](https://www.gutenberg.org/ebooks/2000), the original; [English](https://www.gutenberg.org/ebooks/996), John Ormsby; [French](https://www.gutenberg.org/ebooks/16066), Louis Viardot |
| *The Bremen Town Musicians*, Jacob and Wilhelm Grimm | A short whole story: chunking, centroids, normalization | [German](https://www.gutenberg.org/ebooks/77905), the original; [English](https://www.gutenberg.org/ebooks/5314), Margaret Hunt |
| *Journey to the West*, Wu Cheng'en (16th century) | Text with no spaces: tokens, subwords, offsets | [Chinese](https://www.gutenberg.org/ebooks/23962), the original. Write the English yourself: the well-known translations are in copyright |

Choosing a passage:

- Pick one to three sentences with something happening in them: a bet,
  a joke, a mistake. The reader should want to know what comes next.
- Quote it exactly, and name the author, the translator and the source
  under it. When a lesson needs a change, or a sentence of its own, say
  that the wording is ours.
- Choose one without an em dash, since the repository's files hold none.
  Printed dialogue in Spanish and French is full of them, so take the
  sentence before the dialogue starts.
- Read the page around it. These books are of their time, and some
  chapters describe peoples and religions in ways no lesson should
  repeat.

Checking the rights:

- Check each translation by itself. A translation has its own
  copyright, however old the book is.
- A translation is cleared when it was published more than 95 years ago
  and its translator, named in the source, died more than 70 years ago.
  Leave out one whose translator is not named.
- "Public domain in the USA" on a Project Gutenberg page is about the
  United States only, so it does not settle the second half of that
  rule.
- Take the words and leave the illustrations, introductions and notes,
  which can have rights of their own.
- For the Declaration, use only the six official texts, and link the UN
  page the words came from. Other translations have terms of their own.

Checking the language:

- A text in another language needs a model and steps that know it. Most
  of the steps the server runs on text are for English: sentences,
  stems, stop words, keywords, dates, times and amounts
  ([grpc-analysis.md](grpc-analysis.md)). So are the
  published models for parts of speech, dependencies, coreference,
  personal data and answers. Give those lessons English text.
- Embeddings, tokens, subwords, offsets and chunks are where other
  languages belong. `potion-base-8M` is an English model, so a lesson
  that compares languages needs a multilingual one, such as the recipe
  `bundle/recipes/potion/potion-multilingual-128M.json`. It needs its
  row in [licences.md](licences.md) before a lesson uses it.
- Run the passage before you write about it. The amounts are read from
  digits: "twenty thousand pounds" is not found as money, and "£20,000"
  is.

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
| What a lesson page's script does | `demo/web/src/learn/boot.ts` |
| Run blocks, "Show the call" | `demo/web/src/learn/run.ts`, `demo/web/src/learn/call.ts` |
| The clock of a figure that moves | `demo/web/src/learn/clock.ts` |
| Needs and detected hardware | `demo/web/src/learn/needs.ts`, `demo/web/src/learn/devices.ts` |
| Recipes, figures and the registry | `demo/web/src/learn/runs/`, `demo/web/src/learn/figures/`, `demo/web/src/learn/registry.ts` |
| The arithmetic under the drawings | `demo/web/src/viz/` |
| The run blocks as Rust programs | `manual/examples/`, `examples/manual/` |
| The tree test | `bench/tests/tree/manual.rs` |

The block tree itself comes from `analysis/markdown-parser`, the parser
that reads users' documents.
