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
   measured it (or, for a block that makes many calls, how many there
   were and how long they took together), the answer as the block's
   recipe draws it, and "Show the call". A call that fails shows its
   gRPC status and the server's message. Run goes above the boxes when the
   lesson starts with more than six rows of text. The page counts each
   single-line input as one row and estimates one row per 90 characters
   of each line in a text area, rounding up. A recipe can set `lead: true`
   to put Run first on every screen, as the widths lesson does because
   its passages wrap sooner on a phone. A box is as tall as the text it holds, up to twelve
   rows, also on a narrow page that wraps the text sooner. When an answer
   is drawn partly below the screen, the page scrolls just far enough to
   show it, and never past the answer's first line.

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

A recipe has six members, and may have five more:

| Member | What it answers |
|---|---|
| `method` | Which method the block calls, from the generated service |
| `off` | Why the block cannot run against this server, or nothing |
| `picks` | What the reader may change: a choice among what the server offers, of which the first is chosen or the one `now` names, the lesson's lines of text, or one line such as a query or a date, which may be marked `optional` when a run may leave it empty |
| `request` | The typed request the settings make. It is what is sent and what "Show the call" lists |
| `call` | The one call, through `ctx.clients`, with `ctx.signal` so Stop ends it |
| `draw` | How the answer is drawn into the block |
| `calls` (optional) | How many calls a run makes, so a block that makes several calls does not give their time as one round trip |
| `tab` (optional) | Which tab of the workbench takes the block further, and that tab's fields with what the block holds |
| `ready` (optional) | Loads what the block's choices and its request are made of when that is not in its settings, such as a sample text the block names |
| `watch` (optional) | For a block whose lesson is the call as it runs: makes the live call, draws while its messages arrive, and gives the line for the block's status when the call is over |
| `lead` (optional) | Set to `true` to put Run above the boxes at every screen width, even for a short example |

A box with a line for each value trims the lines and leaves blank ones
out, as a lesson's settings do. A box that is one text is different:
the spaces at the ends of its lines and its blank lines can be what the
reader pasted it for. A recipe that reads the escapes in its text
(`unescaped` in `demo/web/src/learn/viewdoc.ts`) marks the pick
`whole`, and the text is then sent just as it stands in the box. In the
command under "Show the call" a blank line is `\u{A}` at the end of the
line before it, because a program takes no blank setting.

A block may call a method that streams its answer, as
`AnalyzeDocumentProgressive` does. Its `call` reads the stream to its
end and returns the final message, which is the one message the block
draws and a recorded answer holds: `analyzed` in
`demo/web/src/learn/analysis.ts` does that for an analysis, and gives
the layers of its typed answer by their ids. A `draw` may make a
further call only from a control of its own that says so, such as the
**Ask the server** button of `run cuts`.

A request is built at once, so a recipe whose request needs something
the block's settings do not hold, as `run stream` needs the text of a
sample it only names, loads it in `ready`. The page awaits `ready`
once before it brings the block up, and again before each run and
each look at the call, with the settings as they are then. A recipe
whose `ready` failed says why in `off`.

A block that shows a stream as it arrives has `watch` in place of
`call` and `draw` for a live server: `run stream` draws each event of
`AnalyzeDocumentProgressive` on a time axis the moment it is read.
`watch` gets the block's settings as well as the request, because a
deadline or a cancel is no field of the request. It draws the
figure's frame before its first `await`, so that the page can scroll
to it. While the call runs the page scrolls only as far as keeps the
block's buttons on the screen, because the reader may want to press
Stop, and it brings the whole figure into view when the call is over.
`watch` ends its call when `ctx.signal` is aborted, keeps nothing of a
message beyond the numbers it draws, and resolves with one line for
the block's status however the call ended: by itself, by the reader's
Stop, or by an end the block asked for. It rejects only for a failure
the block does not show, and the page then reports the call as failed.
`call` and `draw` stay: a recorded answer is one final message, and
they draw it.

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

### A block that saves for a later block

Some lessons are two calls, where the second takes what the first
returned: a document graph, or the ranges of a set of vectors. On the
page the first block keeps the bytes and the later block sends them
(`demo/web/src/learn/desk.ts`).

- The first block has the setting `save: NAME`. After each run that
  completed, its recipe calls `keep(NAME, bytes)` and shows a button
  **Save NAME**, which downloads the same bytes as a file of that
  name.
- The later block has a setting that names its input, such as
  `graph: NAME` or `ranges: NAME`. Its request takes `kept(NAME)`.
  When nothing is kept under the name, the run fails before anything
  is sent, with the sentence that `missing(NAME)` gives, and "Show the
  call" shows the same sentence in place of a request.
- A later block that has drawn an answer watches the name (`watch`).
  When the first block runs again, the answer gets one line that says
  so, and the line goes with the block's next run.
- The bytes live as long as the page. Nothing is stored in the
  browser, and a page loaded again starts with nothing kept.

The two programs do the same with a file. The first writes the file
that its `--save` names. The second reads the file named by its own
flag, and when the file is not there it says to run the first program.
A recorded answer needs nothing kept: `call` and `draw` serve it as
they serve any other.

### A block that changes the server

Every run block but one only reads. `run models`, in the lesson
"Loading models", records an agreement to licence terms, installs
files and loads models. A block that changes the server keeps these
rules on top of the others:

- **Run** itself changes nothing. It reads, and draws what there is.
  Each change is a button of its own with a label that says what the
  click does, such as **Install** or **I agree: install**. No change
  is made by a timer, by a default or by opening the page.
- A click that records an agreement comes after the terms, never
  before them. A card that needs one has the button **Read the
  terms**, which sends nothing. It opens the agreement: what to know
  in a few plain lines, the licence's text in a box that scrolls where
  the repository has that text (`demo/web/src/learn/licencetexts.ts`),
  a link to the text at its publisher's address, and the sentence that
  says what the click records and for whom. Under them are **I agree:
  install** and **Not now**, which closes the agreement with nothing
  recorded. The plain lines are the project's reading and say so; the
  lesson says that the licence's text is what counts.
- One card works at a time. A click on a second card puts it in line,
  and the card says that it waits. Run and the boxes are off until
  every card is done, because a run draws all the cards anew, and the
  line under the cards says so.
- The change ends in something to look at. When a model is loaded, the
  page tries it on the block's sample and the card shows the answer.
- The page sends only calls the server was told to forward
  (`--workbench-allow METHOD`, one for each), and the bridge writes
  the user itself (`--workbench-user`). A button whose call is not
  forwarded is drawn and switched off, and one sentence above the
  cards names the calls that are off. A server that knows no user, or
  that does not install, gets such a sentence too. The block is never
  hidden: the reader sees what the page would do.
- A failure is one plain sentence on its card: what went wrong and how
  it leaves the model, such as "The model is not installed."
  (`demo/web/src/viz/modelfaults.ts`). The server's own words are
  under it, behind "What the server said".
- Every call the page makes is a row in a table on the block, so that
  the reader can see that the page did what the lesson says and
  nothing more. The row is there from the moment the call goes out,
  and gets its answer when the call is over: an install can take
  minutes. The table is closed at first, and its line counts the
  calls.
- The lesson gives the whole command that starts a server on which
  the buttons work, with each flag explained, and keeps both
  addresses on `127.0.0.1`.
- The block's tests never fetch from the network and never record an
  agreement to real terms: the browser tests run against a catalog of
  the repository's small test bundles in a `file://` store
  (`scripts/e2e-web.sh`), and the program's tests only read.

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

### A figure that moves

The centroids lesson (`manual/vectors/centroids.md`) is the first with
figures that move, and later lessons build theirs the same way. A
figure that moves is a short list of **frames**. Each frame is a whole
picture with one sentence that says what just happened, numbers
included. The reader can stop on any frame and have everything needed
to understand it.

A frame is data, never drawing code. A **story** is a function from the
answer to its frames, with no DOM, tested under Node. The page tweens
from one frame to the next, so no frame says how to get to it.

| Piece | Module | What it is |
|---|---|---|
| The frames' words | `viz/scene.ts` | `Scene`: dots, pins, links between them, rings (each the circle of points at one cosine to a point), a wash of colour on the ground and where the camera looks. `mix(from, to, t)` is every picture in between: a mark that is in both frames travels, one that is new arrives, one that is gone leaves, and a mark with a `when` window does so in its own part of the move |
| Points on a ball | `viz/sphere.ts` | Vectors of length 1 are points on a sphere. `frame` picks the three directions a globe keeps, `place` puts a vector on it and says how much of it was kept, and the quaternions turn the camera |
| A story | `viz/centroidstory.ts`, `viz/kmeansstory.ts`, `viz/neareststory.ts`, `viz/sumstory.ts`, `viz/cutstory.ts`, `viz/solvestory.ts`, `viz/viewstory.ts`, `viz/offsetstory.ts`, `viz/tokenstory.ts`, `viz/streamstory.ts`, `viz/valuestory.ts`, `viz/calendarstory.ts`, `viz/scorestory.ts`, `viz/tapestory.ts`, `viz/normstory.ts`, `viz/pairstory.ts`, `viz/recallstory.ts`, `viz/quantstory.ts`, `viz/blockstory.ts`, `viz/contextstory.ts`, `viz/stemstory.ts`, `viz/lemmastory.ts`, `viz/depstory.ts`, `viz/triplestory.ts`, `viz/checkstory.ts`, `viz/piistory.ts`, `viz/tierstory.ts`, `viz/tripstory.ts`, `viz/moneystory.ts`, `viz/widthstory.ts`, `viz/searchstory.ts`, `viz/answerstory.ts`, `viz/pooledstory.ts`, `viz/saliencestory.ts`, `viz/driftstory.ts`, `viz/distillstory.ts`, `viz/threeways.ts`, `viz/relationstory.ts`, `viz/atlasstory.ts`, `viz/catalogstory.ts`, `viz/bytestory.ts` | The frames of `run centroids`, `run kmeans`, `run nearest`, `run cosine`, `run cuts`, `run solve`, `run views`, `run offsets`, `run tokens`, `run stream`, `run values`, `run filters`, `run graph`, `run roundtrip`, `run normalize`, `run pairs`, `run recall`, `run quantize`, `run blocks`, `run context`, `run stems`, `run lemmas`, `run parse`, `run triples`, `run checks`, `run pii`, `run tiers`, `run trips` and `run money`. `viz/valuestory.ts` also joins overlapping annotations into mentions and makes both tables of `run values`. `viz/calendarstory.ts` also makes the chips and the table of `run filters`, and holds the calendar's day arithmetic: whole days from 1970-01-01, with no `Date` and no time zone |
| The sums | `viz/centroids.ts`, `viz/kmeans.ts`, `viz/circle.ts`, `viz/nearest.ts`, `viz/sum.ts`, `viz/cuts.ts`, `viz/codes.ts`, `viz/checkdigits.ts`, `viz/watch.ts` | Averages, softmax probabilities, k-means, a ranking, one cosine as its products, the cost of splitting a text into chunks, the ranges, the values and the bits of small vectors, the check digits of card numbers and IBANs, the check letter of the Spanish DNI, and the angle between two vectors, apart from any picture. `viz/kmeans.ts` gives the clusters the server's trainer gives for the same seed (`analysis/embed/tests/voronoi_golden.rs`), and `viz/cuts.ts` gives the chunks the server's optimizer gives for the same boundary costs and token counts (`analysis/chunker/tests/cuts_golden.rs`) |
| The globe | `learn/globe.ts` | Draws a scene: the ball on a canvas, the marks in SVG over it. The reader turns it by dragging or with the arrow keys, and a mark on the far side comes round when it takes focus |
| Where a tag goes | `viz/tags.ts` | Gives each dot's tag a place beside it where it covers no other tag and no other dot, and stands nearer its own dot than any other. A tag that had to stand further out gets a hairline to its dot |
| A strip of bars | `learn/sumstrip.ts` | Draws the frames of `run cosine`: two vectors as rows of bars, their products, and the total as a line that grows across them |
| A strip of sentences | `learn/cutstrip.ts`, `viz/cutlane.ts` | Draws the frames of `run cuts`: each sentence as a block as wide as its tokens, the cost of each boundary as a post between two blocks, and the chunks of greedy and of optimal chunking as two rows of bars. `viz/cutlane.ts` is where each block stands at a width, and `run solve` draws on the same lane |
| A table being filled | `learn/solvetable.ts` | Draws the frames of `run solve`: the candidate chunks from one sentence as bars with their sums, the best of them, and the table's entries with the arcs that read the chunks from it. A press anywhere in it puts the focus on its one Tab stop |
| Two texts, one above the other | `learn/viewtext.ts`, `viz/views.ts`, `viz/changes.ts`, `viz/charnames.ts` | Draws the frames of `run views`: the text as sent above the view the server read, every place they differ marked by its kind, and a word joined to its place in both. `viz/views.ts` lines the two texts up and walks a span from the view back to the text as sent, `viz/changes.ts` names the kind of each change, and `viz/charnames.ts` names the characters nobody sees |
| One word, byte by byte | `learn/wordcard.ts`, `viz/cardlayout.ts` | The card of `run views`: one word as its characters, code points and bytes in the text as sent and in the view, with a wedge where the two differ |
| A text on a ladder | `learn/ladder.ts`, `viz/ladder.ts`, `viz/units.ts` | Draws the frames of `run offsets`: the text one character to a cell, wrapped into lines, with a row of marks under it for each unit and a cursor with a counter for each. `viz/ladder.ts` is the arithmetic of cells, lines and rows, which `run tokens` draws on too, and `viz/units.ts` counts a text in UTF-8 bytes, UTF-16 units and code points |
| A text split three ways | `learn/tokenrows.ts` | Draws the frames of `run tokens`: the text one character to a cell with the sentences, the words and a model's subwords as three rows of bars under it, each drawn in from left to right, and one word's subwords close up |
| Events on a time axis | `learn/timeline.ts` | Draws `run stream` while its call runs and again as its frames: a row for every event the plan promises, empty until the event arrives, with a mark at the time it arrived, the deadline and the moment the call ended |
| A notice and its ledger | `learn/ledger.ts` | Draws the frames of `run values`: the text with every mention underlined in its kind's hue and pattern, drawn from left to right in an SVG over the text, a column of rows that each travel from their mention to their place, and the document date as a stamp |
| A query on a calendar | `learn/calendar.ts` | Draws the frames of `run filters`: the query with each filter underlined in its kind's mark and a chip hanging under it, and a calendar on which the days from today to the filter's first day fill in, month by month, with a running total. Each month's name and year stand over its days and its total at the right of them; from 560 px of stage a month is one row of its days, under that two (1 to 16, then 17 to the end), so a day's cell keeps 17 px and its number 9 px. A chip wider than the query box wraps inside it. The query and the calendar are one Tab stop and one slider each: the arrow keys (Up and Down as Left and Right) walk the filters, and a cursor over the days that starts on the filter's first day |
| The layers of a document graph | `learn/score.ts`, `viz/scorestory.ts` | Draws the frames of `run graph`: the text, a ruler of its bytes and one lane per layer, each annotation at its share of the text's length so the lanes shrink with the page and stay lined up. From 700 px of page the lanes' labels stand in a column at the left, with a bent line from the layers a new lane was made from; under that each label stands above its lane. `viz/scorestory.ts` gives the lanes and their sub-rows, the links from an annotation to what it refers to, the reading lines, both tables and the frames. The lanes are one Tab stop: Left and Right walk a lane, Up and Down go to the lane above or below at the cursor's byte, Home and End to a lane's ends, Escape lets go |
| The bytes of a document graph | `learn/tape.ts`, `viz/tapestory.ts` | Draws the frames of `run roundtrip`: the bytes sent as one strip cut into its parts, to scale, each layer as its header and its hatched body, a lens of sixteen bytes in hexadecimal joined to its place by a wedge, and the strip that came back with a cursor that compares the two. `viz/tapestory.ts` reads the parts with `walkGraph` (`graphwire.ts`), names every byte the lens shows (a length, a count, a tag, the text), flips the bit a change names and compares the bytes. The strip is one Tab stop whose arrow keys (Up and Down as Left and Right) walk its parts, named through `aria-activedescendant` |
| A file the server wrote | `learn/filecard.ts`, `learn/runs/export.ts` | Draws the answer of `run export`: the file under its name with a button that saves it, a `tsv` or `csv` file as a table one row a line (`csv` read by RFC 4180) and any other as its text with the lines numbered, and the formats that the graph can be written to. `runs/export.ts` holds the file's name, its note, the two readers, and which formats fit the graph's layers |
| A text passing through its steps | `learn/steptext.ts`, `viz/normtext.ts`, `viz/normplaces.ts` | Draws the frames of `run normalize`: one text, a character to a cell, that passes through a chain of normalization steps. `viz/normtext.ts` follows every character from view to view by the answer's edits, so a step moves the cells it keeps, turns over the ones it changes and lets go of the ones it deletes, and it lays the cells out in lines. A long text scrolls in its own sheet, which goes to the place the keys or a row of a table reach. `viz/normplaces.ts` gives the places the picture marks: the edits of a step, and the queries found, each carried to any other view |
| A rail of views | `learn/steprail.ts`, `learn/tabkeys.ts` | The line over `run normalize` and `run pairs` with a stop for each view, and the way back to the text as sent. A stop is a tab that shows its view, and the arrow keys go along the rail. `learn/tabkeys.ts` is what the arrow keys do in any row of tabs |
| Pairs of words | `learn/pairrows.ts` | Draws the frames of `run pairs`: the two words of a pair in boxes that stand apart, and slide together at the step that makes them the same bytes |
| An index as a cat | `learn/catview.ts`, `viz/cat.ts` | Draws the size of an index in `run recall` as a cat made of squares, each a number of bytes. The squares the index has lost stay as a pale shape. `viz/cat.ts` makes a cat of any number of squares, in the order in which they are kept when the index shrinks: the grin, the eyes, the face, the head, the body, the tail |
| The answers of a search | `learn/hitlist.ts`, `learn/placegrid.ts`, `learn/searchtabs.ts` | The rest of `run recall`: a tab for each search with its bytes and what it finds, its ten results as a list whose rows move from one order to the next, and its first hundred places as a grid with a mark where each wanted sentence stands |
| A vector and one of its dimensions | `learn/quantview.ts`, `viz/rulermap.ts` | Draws the frames of `run quantize`: a vector as three strips, its float32 values, its int8 codes read back and its bits, and one dimension as a ruler with its calibration values, its range and a close-up of the steps around the value. The strips are one Tab stop and one slider: Left and Right, or Down and Up, go one dimension, Page Up and Page Down sixteen, Home and End to an end, and Escape goes back to the frame's own |
| A page in layers | `learn/pageview.ts`, `viz/pagelayers.ts`, `viz/blocktree.ts` | Draws the frames of `run blocks`: a page of Markdown, a character to a cell, and a card around every block of it. The cards come off the page one level of the tree after another while the page rotates to the side, and each character goes with the innermost block it is in, so the marks of a list or a table stay on the card they belong to. The reader rotates the page with a slider or by dragging it. The cards are one Tab stop: Left and Right go through the blocks in the order of the text, Up goes to the block around one and Down into it, Home and End to the first and the last, and Escape lets go. The picture has at most 40 lines, so a longer page is drawn from its start. `viz/blocktree.ts` is the tree itself: the path to a block, the block that names it (a section's heading, an item's first paragraph) and the words for a kind and for a count of them |
| Two rankings of the same passages | `learn/contextlist.ts`, `viz/context.ts` | Draws the frames of `run context`: the passages of a page as a list in the order of a ranking, each with its place, its cosine and, once the story has it, its context. `viz/context.ts` puts the page and its blocks together from the segments of `InspectDocumentWindow`, takes the passages out of it and writes the text that is sent for one in its context |
| A text and the cards of its index | `learn/stemcards.ts`, `viz/stemstory.ts` | Draws the frames of `run stems`: a text whose stopwords go pale, its other words in a row where their endings fall off, a card for each stem with the words that have it, and a search that finds its card the same way. `viz/stemstory.ts` also says which words a search finds with stems and without, and which letters stay, go and come in on the way from a word to its stem (`partsOf`). The picture is one Tab stop: Left and Right walk the words of the text |
| Words between their stems and their lemmas | `learn/lemmalanes.ts`, `viz/lemmastory.ts` | Draws the frames of `run lemmas`: the words of a text one on a row, their stems at the left, their lemmas at the right, and a line from each word to both. A stem or a lemma stands at the middle of its words, a row or more from the next one (`settle`). The picture is one Tab stop: Up and Down walk the words, Left goes to a word's stem and Right to its lemma |
| A sentence and its tree | `learn/treepicture.ts`, `viz/deptree.ts`, `viz/deplayout.ts` | Draws the frames of `run parse`: the words of a sentence in a line with an arc from each head to its dependent and the relation on it, and then the same words hanging from the root. `viz/deptree.ts` is what a tree says of its sentence: the words under a word, how deep it hangs, how high its arc goes. `viz/deplayout.ts` says where the words, the labels and the arcs are in both pictures, from the widths the words have on the page: from left to right where the sentence fits in a row, and otherwise one word to a line. The picture is one Tab stop: two arrow keys walk the words, and the other two go to a word's head and to the first word under it |
| Rows filled from a text | `learn/triplerows.ts`, `viz/triplestory.ts` | Draws the frames of `run triples`: a text, and under it a table with the columns who, did and what, whose phrases come out of the text. `viz/triplestory.ts` finds the rows in the trees. The picture is one Tab stop: Up and Down walk the rows |
| Numbers on a dial | `learn/checkdial.ts`, `learn/dial.ts`, `viz/checkstory.ts` | Draws the frames of `run checks`: the digits of each number, what each counts as, and a dial whose hand they move one after another. A right number stops the hand at the place that has a badge. The picture is one Tab stop: Left and Right walk the digits in the order they are counted, Up and Down go from number to number |
| A text and its PII | `learn/piitext.ts`, `viz/piistory.ts`, `viz/piinames.ts` | Draws the frames of `run pii`: a text in which each piece of PII lights up as it is read, a row for each kind with a bar as long as its points, and a scale for their sum. With a mask, each character turns into its star, or the words close up around the placeholders; the old and the new text lie on each other, so nothing below them moves. `viz/piinames.ts` has the kinds in words. The picture is one Tab stop: Left and Right walk the pieces, Up and Down the rows and the score |
| Whose dollars a text means | `learn/moneypicture.ts`, `viz/moneystory.ts`, `viz/moneywhy.ts`, `viz/dollars.ts`, `viz/clipping.ts` | Draws the frames of `run money`: a text with its amounts of money marked, a coin for each country with a dollar, and a board with a row for each amount. The names in the text go to the coin of their country, which counts them, and the letter of the currency that is decided goes from its coin to the amounts. An amount that stays undecided has question marks, and what keeps it open is marked where the picture has it: the coin of another country, or the name of a news agency. `viz/moneywhy.ts` has a sentence for each reason that the answer gives, `viz/dollars.ts` has the names of the currencies and the countries that write `$` for their own money, and `viz/clipping.ts` cuts a long text down to a few words around each mark. The picture is one Tab stop: Left and Right walk the marks of the text, Up and Down the coins, the rates and the rows of the board |
| A board of split flaps | `learn/flaps.ts`, `viz/drum.ts` | A row of cells whose letters fall over one after another until the new one is up, as on the board of a railway station. `viz/drum.ts` gives the letters that a cell passes on the way. The row has its new letters from the start, and the flaps that turn are copies |
| Copies of one model | `learn/copies.ts` | What `run tiers` and `run trips` start from: the served names in `models`, why a block cannot run without them or without a GPU, the other models that the server has under more than one name, and the sentence that says what each copy runs on |
| Vectors on pocket watches | `learn/watchrow.ts`, `learn/watch.ts`, `viz/tierstory.ts` | Draws the frames of `run tiers`: a watch for each copy and one for the second sentence. The minute hand goes to the angle of the vector, and the small hand turns 60 times as far, for an angle that is hard to see on the large dial. The picture is one Tab stop: Left and Right walk the watches |
| Round trips as trains | `learn/trainlanes.ts`, `learn/train.ts`, `viz/tripstory.ts` | Draws the frames of `run trips`: a train for each copy that goes from the browser to the server and back in the time of its call, drawn slower than it was, then every round trip as a dot on one scale with the medians, and a row of squares for each other copy, filled for the rounds in which it was back before the first one. `viz/tripstory.ts` also has the median and the sign test, which says whether a tossed coin could win as often. The picture is one Tab stop: Left and Right walk the rounds, Up and Down the copies |
| Words that move | `learn/wordmoves.ts` | What `run stems`, `run lemmas`, `run parse` and `run triples` move their words with: a word that goes from one place to another, and the letters it loses, which fall. Each word has its last place in the layout from the start, so a move that is stopped leaves the figure as it should be |
| A ranking that changes | `learn/ranklist.ts`, `viz/rankrow.ts` | `rankFigure` draws the frames of `run widths`, `run search`, `run answers`, `run salience`, `run drift`, `run distill` and `run pooled` with a question: a list whose rows have a place, a text with marks in it, a note, a bar of one or more hues and a score, and go to their new places when a frame changes the order. A table under it has every number. `viz/rankrow.ts` is a row as data, with the places (equal scores share one), the lead of the first and the length of a bar. The list is one Tab stop: Up and Down walk the rows |
| Over a ranking | `learn/widthstrip.ts`, `learn/shelfview.ts`, `learn/bagview.ts` | What stands above the list and changes with its frames: the question as the model reads it with the tokens and the numbers that are kept (`run widths`), the words on the list and the pile outside it (`run drift`), and each line as its pieces, in order for the teacher and in a bag for the table (`run distill`) |
| A window and its cuts | `learn/windowview.ts` | Draws the frames of `run pooled` without a question: the chunks as their pieces, each by itself, then all in one window, the cuts between them and the average under each. The chunks are one Tab stop: Left and Right walk them |
| One text read three ways | `learn/waysview.ts`, `viz/threeways.ts` | Draws the frames of `run entities`: the text once for each method with its mentions marked and labelled. A name that two methods find has one hue and one row in the table, also when they disagree where it begins |
| Names and arrows | `learn/arrowladder.ts`, `viz/relationstory.ts` | Draws the frames of `run relations`: the names of a text one under another, an arrow at a time beside them, equal names that become one row, and the walk over two arrows that no sentence has |
| A walk over the map | `learn/atlaswalk.ts`, `viz/atlasstory.ts`, `viz/labelspots.ts` | Draws the frames of `run atlas`: the chunks at the places of the server's projection, the line that reads them section by section, the closest match of each section with what came before, and the sections as one dot each. The scores come from the vectors, not from the picture. The dots are one Tab stop. `labelSpots` puts the number of each dot where it covers no other dot and no other number, and `nearest` finds the dot a reader points at where some overlap |
| Shelves of a catalog | `learn/catalogview.ts`, `viz/catalogstory.ts` | Draws the frames of `run catalog`: every entry as a tile on the shelf of its licence class, the entry that was asked for with its papers, and whether it is listed, installed and loaded |
| A reply as bytes | `learn/byteview.ts`, `viz/bytestory.ts` | Draws the frames of `run clients`: the bytes of a reply as one ribbon, the cuts that its shape says, and the first four bytes of a row read in the right order and in the wrong one. Each of the four says what one more in it does to the number |
| The pairs you tried | `learn/pairlist.ts`, `viz/pairruns.ts` | What `run embed` shows under two texts from the second run on: each pair on one scale from -0.2 to 1 with the first pair on top, and a sentence that says what changed. The list lives in the page and goes with it |
| A list that changes its order | `learn/listmoves.ts` | What the lists of `run recall`, `run context` and `learn/ranklist.ts` do when their order changes: a row that leaves fades out where it stands, one that stays moves to its new place, and a new one comes in once there is room for it |
| A figure that is told | `learn/narrated.ts`, `viz/sentence.ts`, `learn/worded.ts` | What a figure with a sentence for each frame does around its picture: the sentence, the clock, the line that reads what is pointed at, and what stays chosen from frame to frame. `viz/sentence.ts` is a sentence as words and names, and `learn/worded.ts` sets the names as code. A figure whose sentences follow a control of its own, as those of `run recall` follow the number of candidates, names the ones it may say later (`later`), so that there is room for them, and has them said with `again` |
| An analysis | `learn/analysis.ts`, `learn/cutdoc.ts`, `learn/viewdoc.ts`, `learn/normdoc.ts`, `learn/treedoc.ts`, `learn/piidoc.ts`, `learn/moneydoc.ts` | `analyzed` reads `AnalyzeDocumentProgressive` to its final event and gives the layers of its typed answer. `cutDoc` reads the sentences, token counts, boundary costs and chunks the two chunking blocks draw from. `normalizedOf` reads the text of every view and the edits between them. `parsesOf` reads the sentences of a text with the head and the relation of each word. `findingsOf`, `riskOf` and `editsOf` read the PII of a text, its score and the places that were rewritten. `docOf` reads its amounts of money, each with its currency, what decided it and what it comes to in another currency, and the names of countries that decided it |
| Pointing with a mouse or a finger | `learn/pointing.ts` | `pointAt` reads a part of a picture while a mouse is over it and when a finger taps it, and `pointIn` does so for an area whose parts the caller tells apart. A tap is read at its click, so a finger that scrolls the page reads nothing. A mouse that has not moved says nothing: the page scrolled under it (`rests`, `stray`) |
| A picture as one stop | `learn/picturewalk.ts` | `pictureWalk(root, under, step, read)` is for a picture what `rowWalk` is for a table: it reads the part a mouse is over, the part a finger taps and the part the keys walk to, and tells the caller which of the three it was. `under` gives the part that an event is on, and `step` gives where a key goes. The keys go on from the part last clicked or tapped. A part that was tapped stays read when the focus leaves, and one that the keys walked to does not |
| A table as one stop | `learn/rowwalk.ts` | `rowWalk(box, rows, point)` reads the row a mouse is over, the row a finger taps and the row the keys walk to, and tells the caller which of the three it was. It takes the rows' own Tab stops away and lets ArrowDown, ArrowUp, Home and End on the table's scroll box walk them, each row walked to scrolling into view; Escape lets go. `walkKey` is where a key goes, and a key with Alt, Ctrl or Meta is left to the browser. A row of a new table that comes under the mouse when Run scrolls to its answer is not read until the mouse moves. For rows that change places from frame to frame there is `moved`: a mouse at rest goes on reading the row it was put on, wherever that is now. While a row is walked to, scrolling the page under a pointer that did not move changes nothing: a row that comes under the pointer is not pointed at, and a picture that goes from under it does not let go of the row |
| The reading line in sight | `learn/readbar.ts` | `readIn(line, words, idle)` writes what a figure reads in its line, and `keepInSight(line, on)` is for a figure that writes the line itself. While the line is out of the window, its words are in a bar at the window's edge, on the side where the line is, or on the other side when the bar would cover what is pointed at |
| One move | `learn/tween.ts` | Runs a move over its time and stops when the figure leaves the page |
| The clock | `learn/clock.ts` | Play, Pause, Back, Step and the scrubber. `readingTimes` gives how long each frame of a story stays while playing: its figure's own time, or longer when its sentence needs it, at 260 ms for each word the sentence before it did not have. A first frame that is there at once has no move in its time |
| The sample texts | `samples.ts` | `asset` loads a file of the workbench's sample texts, for the Analyze tab's picker and for a block that sends a whole book. It holds the page's one `fetch` outside the upload module ([demo.md](demo.md), The Connect bridge). `learn/sampletexts.ts` keeps the catalog and each text a block has loaded, and makes the choice among them |
| A sample text to search | `learn/book.ts` | What `run recall` and `run quantize` start from: the sentences of a sample text, the ranges of int8 from some of them, and vectors in three forms from one run of the model. It asks for each once, sends as many texts in a call as the model takes, and tries again when every session of the model is in use. `run context`, which searches a page and not a sample text, takes its model and its vectors from here too |

`demo/web/src/learn/runs/centroids.ts` puts these together and is the
one to start from. What it does, a new figure does too:

- **One step per frame.** A frame shows one thing happen: an average
  forms, a centroid moves, one sentence lands. Most moves take one or two
  seconds, and a row of digits that is counted up takes a little over
  three. The picture then rests long enough to read the sentence.
- **The sentence is part of the frame.** It is in an element with
  `role="status"` above the picture, with room kept for its longest
  form so the page does not jump.
- **The picture never has a number the table lacks.** Under the figure
  is a table with every number, and pointing at a row lights its mark
  and the other way round.
- **Colour is never alone.** A label's colour comes from the palette in
  the stylesheet (`--hue-0` to `--hue-5`, with light and dark values,
  chosen to stay apart for readers who do not see red and green
  apart), and every coloured mark also has a name in the key, in the
  table and in its text reading.
- **The picture says only what is true.** A globe keeps three
  directions of a model's hundreds. `run centroids` keeps the
  directions its centroids lie in, so with up to three centroids every
  dot is in the region of the centroid it is really nearest, and the
  lesson says that distances between dots are not exact. `run kmeans`
  keeps the directions its sentences spread most along, where regions
  would not be exact, so it draws a line from each sentence to its
  centroid and a pool of light under each centroid, and no borders.
  `run nearest` puts the query at the top of the globe and each
  sentence at its true angle from it, so how far a dot is from the top
  is exact and so is every circle of one cosine. Which side a dot is on
  is a summary of the other directions, and the lesson says so.
- **Many small marks are one stop.** A picture with hundreds of marks,
  such as the 256 bars of `run cosine`, is one stop for the Tab key.
  The arrow keys, Home and End move a cursor over the marks, and a line
  of text under the picture reads the mark under the cursor or the
  pointer.
- **A control that changes no picture changes no frame.** The
  temperature and threshold sliders of `run centroids` change the table
  and the colour of a dot, and leave the reader on the frame they were
  on.
- **Where a block cannot run, it has a picture.** Its `image` is the
  finished frame, or the frame that its caption describes, taken from
  the page itself in the light scheme.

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
  reader walks its cells with its own table keys. The arrow keys on
  that box walk the table's rows (`learn/rowwalk.ts`): a row walked to
  lights what pointing at it lights and reads in the reading line.
- A tap reads what pointing with a mouse reads, and the reading stays
  when the finger lifts. A picture gets both from `learn/pointing.ts`,
  with its keys from `learn/picturewalk.ts`, and a table from
  `learn/rowwalk.ts`. Where parts are narrower than a finger, a tap reads
  one of those under it.
- What is read is on the screen. A figure writes its reading line
  through `learn/readbar.ts`, which shows the same words at the edge of
  the window while the line is out of sight. The line keeps the room of
  its tallest reading, so a row does not move from under the finger that
  tapped it. The browser run points at and taps the figures and the
  tables of every lesson at a phone's width and holds these two rules
  (`demo/web/e2e/learn-taps.test.ts`); a new lesson is in it from the
  day `manual/SUMMARY.md` lists it.
- A block that throws while it is set up says so in its own place, and
  the blocks after it still come up. A recipe that throws while it
  builds its request fails that run, with no gRPC status because nothing
  was sent, and the Run button works again.
- A figure that moves is played with the shared clock
  (`demo/web/src/learn/clock.ts`): Play, Pause, Back, Step and a
  scrubber over its frames. A figure the page draws by itself opens
  stopped on its first frame. A figure that answers the reader's own
  Run press opens playing (`autoplay`), because the press asked for
  it. A frame stays long enough to read its sentence: a figure gives
  the clock one time for each frame from `readingTimes`, so a frame of
  thirty new words is not gone in three seconds, and a frame that
  repeats the sentence before it with other numbers does not wait. With
  `prefers-reduced-motion` every figure opens on its last
  frame, the finished picture, and has no Play. The clock's state is
  tested under Node, and the browser run presses its buttons
  (`demo/web/e2e/learn-centroids.test.ts`). On a narrow page
  `manual.css` puts the clock right under the frame's sentence, above
  the picture, which can be taller than the window: a reader who steps
  has to see what each step says. Its buttons are one line there, and
  the scrubber with the count of frames the next
  (`demo/web/e2e/learn-taps.test.ts`).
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
| Another lesson, `../chunking/exact-cuts.md#change-the-budget` | That lesson's address, such as `/learn/chunking/exact-cuts#change-the-budget` |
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

An exercise is an example too. When a lesson asks its reader to change
something and then says what comes out, a test does the same. It takes
the block's settings and the sentence from the lesson itself, with
`Page` in `examples/manual/tests/page/mod.rs`:

```rust
let said = LESSON.says("The new line wins, with 0.44003.");
let got = search::run(&changed(&at, &block, &[("text", "Red, kites are there.")])).await?;
```

`Page::says` fails when the lesson no longer says it, and the check
after it fails when the server no longer answers it. An exercise that
needs no particular model runs with the small one in `testdata/`, so it
runs on every machine. The others read their model from the folder the
test names, and say that they were skipped without it. No test fetches
a model.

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

## Recorded exercises

Download the `manual-<commit>` artifact, unzip the whole folder and
open its `index.html` in a browser. Keep the files together if you
move it. You can read every lesson and replay 27 exercises offline.
Links to source files and other sites still need the network.

- Nine embedding calls in **Your first call**, **Embeddings and
  similarity**, **Centroids** and **Clients and integration**.
- Two exercises in **Views and offsets** and two in **Normalization**.
- Both paragraphs in **Tokens, sentences and subwords**.
- The four stem searches in **Stemming, lemmas and stopwords**.
- Two in **Numbers, dates, money and quantities**.
- Six in **The currency behind a dollar sign**.

To build the book, use Node in the repository root and an empty
output folder.

```sh
npm ci --prefix demo/web --ignore-scripts
cargo run -p turbo-manual -- record --embeddings --check
cargo run -p turbo-manual -- record --text --check
cargo run -p turbo-manual -- record --money --check
cargo run -p turbo-manual -- record --values --check
cargo run -p turbo-manual -- export --recorded out --base ./
```

Open `out/index.html`. Each Run button draws a recorded answer with
the live lesson's code. With `--base ./`, links name the HTML files
relative to the page and the script carries the checked answers.
A browser opening a local file can block module scripts and requests
for other files. The download needs neither. The texts are fixed.
The note names the device and any model. A missing or unreadable recording
leaves the static example visible. The other exercises keep their
figures. For other inputs, run `turbo-kserve --learn` and open
[the live lessons](http://127.0.0.1:8080/learn/).

Use `export --recorded-embeddings` for just the nine embedding blocks.
The export reads the source manual and uses the same pinned web
packages as the workbench. With Playwright's Chromium installed, run
`node demo/web/record/check-files.mjs out` to check the local files.

For a website, use `--base /book/` in place of `--base ./` and serve
the folder under `/book/`. Each click then loads one answer from that
site. Run `node demo/web/record/check.mjs out` to check that version.

The **manual** workflow saves this folder as an Actions artifact on
each push to main and each release tag starting with `v`. It also runs
on changes to the recorder on stacked branches. On a ready pull request
into main, look for the artifact in **ci** when it tests the page.
Building the archive publishes no website.

### Refresh the embedding answers

Start the server with both Potion models on CPU from a clean, known
commit. Follow [Match across languages](../manual/vectors/embeddings-and-similarity.md#optional-match-across-languages).
The default `--learn` setup lacks the multilingual model. You need both
models to refresh the recordings. Checking or serving them needs neither.
In another terminal at that same commit, run

```sh
cargo run -p turbo-manual -- record --embeddings --server http://127.0.0.1:8080 --server-commit "$(git rev-parse HEAD)"
```

This replaces the 9 responses and their notes under
`manual/recorded/`. The recorder checks the CPU, precision, source
revision and bundle digest against the server's capabilities. The
operator supplies the server commit. The server does not attest to it.
Each note holds that commit, the lesson inputs and the SHA-256 digests
of the request and response. The offline check compares the digests.
The page checks the pair again on replay so that a different answer
with the same dimensions cannot take its place. This detects accidental
mix-ups. It does not authenticate a site. Each `.pb` holds the
server's binary ModelInfer reply and is limited to 64 KiB. Run the
offline checks before committing. Explain why any answer changed.
Request timing and the order of protobuf map entries can vary between
runs even when all the vectors agree.

### Refresh the text exercises

Start a local workbench with the two CPU Potion models as above.
The English and Japanese paragraphs in Tokens, sentences and subwords
use one model each. The recorder checks the server before and after
each call. The recording itself names the bundle that split the text.
The other eight text exercises use rules and need no model.
In another terminal at the commit that built the server, run

```sh
cargo run -p turbo-manual -- record --text --server http://127.0.0.1:8080 --server-commit "$(git rev-parse HEAD)"
cargo run -p turbo-manual -- record --text --check
```

In Views and offsets each exercise records a single stream. The first
keeps the original and normalized texts and the mapping between them.
The second asks the server for UTF-16 units. Its figure counts the
same text in bytes and code points as well. A different unit or a
different view needs a new recording.

In Normalization the telegram goes through the steps first. Its six
queries follow in order, each in its own stream with the same steps.
The note lists the seven request digests in order, then the digest of
the compressed answer. With `normalize-query: no` the queries stay as
typed and only the telegram goes to the server. The eight pairs of
words fit in one call, with a bar between words.

Each stem search asks the server twice in the same language, once
for the text and once for the search. The file holds the two binary
`AnalyzeQueryResponse` messages in that order. Each starts with its
size as a protobuf varint. The note gives both request digests before
the digest of the file. The last exercise in the chapter needs the
English lemma model and keeps its still figure in this export.

### Refresh the ledger and calendar

Use the local workbench with the default query settings. Neither
exercise needs a model. As with the embeddings, supply the commit
that built the server. From that checkout, run

```sh
cargo run -p turbo-manual -- record --values --server http://127.0.0.1:8080 --server-commit "$(git rev-parse HEAD)"
cargo run -p turbo-manual -- record --values --check
```

The ledger records a single stream in the format below. The calendar
records a binary `AnalyzeQueryResponse`. Its request includes the
lesson's reference day, 2 October 1872. In the static book the 80 days
always end on 21 December 1872.

### Refresh the currency answers

Follow [The rate of the day](../manual/values/currencies.md#the-rate-of-the-day)
to start a local workbench with `examples/manual/ecb-rates.csv`. Use the
address of its HTTP listener and the commit that built the running server.
For example, from the same clean commit, run

```sh
cargo run -p turbo-manual -- record --money --server http://127.0.0.1:8080 --server-commit "$(git rev-parse HEAD)"
cargo run -p turbo-manual -- record --money --check
```

The six blocks use CPU rules. The first asks for the signs alone.
Each of the other five sends two requests, one for the signs and one
for the document. Each file holds both streams when there are two.
The figure shows their final results, as in the live lesson. It keeps
the lesson's target currency even if your browser suggests another one.
Check the prices and the undecided amounts against the lesson before
committing. The recorder cannot verify the name of the loaded CSV.

Serve each `.pb.gz` as a binary file with no HTTP content encoding.
The page checks the saved bytes before decompressing them. The limit is
64 KiB on disk and 256 KiB after decompression. Inside the gzip member
each event has two little-endian unsigned 32-bit integers, the length
of its protobuf in bytes and its arrival time in microseconds since
the start of that call, followed by the binary `AnalyzeProgressiveEvent`.
A receipt ends each call. Each note lists the digests of the requests
in call order and then the digest of the whole saved file. Timings
change when you record a new run.

## Writing rules

A lesson is public teaching material. Write it for someone who has
never used TurboEmbed and may not know what an embedding is.

- One idea per lesson, ten to twenty minutes.
- A lesson reads like a person wrote it.
- Open with the question the lesson answers or what the reader will be
  able to do, and put the first Run button on the first screen.
- Start in the browser. The first thing the reader does is press Run
  in the workbench; setting up a server, the terminal call and the Rust
  program come after it, for readers who need or want them.
- Explain a term before you use it, in plain words. Say what an
  embedding is before the lesson shows a vector, a tensor or `FP32`.
- Use the terms the industry uses, and never make up vocabulary, above
  all near the top of a lesson. A name from the code is fine.
- Don't put several new terms into one sentence, above all near the end
  of a lesson.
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
  under [Sample texts](#sample-texts) where one fits. The one exception
  is the news article in that list, which is under CC BY 2.5: its lesson
  names the source, the date and the licence, and links both. A lesson
  that needs a model with licence terms to accept says so before the
  step that fetches it.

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
| "Australia announces levy bill to offset cost of Queensland floods", Wikinews (27 January 2011) | A news report as it was printed: places, amounts of money and the day of publication | [English](https://en.wikinews.org/wiki/Australia_announces_levy_bill_to_offset_cost_of_Queensland_floods), under [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/), not in the public domain. Where a lesson shows it, name the title, Wikinews, the date and the licence, and link both |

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

## Checking Named entities three ways

The rules run without a model. The other blocks check the loaded
bundles separately. Each sends its own progressive analysis, with
typed annotations. The page uses UTF-16 spans to mark the original
text and joins names that occur in one sentence. It makes no second
request for a graph. The program prints UTF-8 byte spans.

For the model checks set `TURBO_E2E_GLINER_SMALL_21` to a local
converted GLiNER small v2.1 package whose terms you have accepted and
`TURBO_E2E_WNUT17_MINILM` to the tagger bundle below. The lesson
installs neither model.

The tagger uses the frozen `sentence-transformers/all-MiniLM-L6-v2`
encoder from [the bundle recipe](../bundle/recipes/all-minilm-l6-v2.json)
and [WNUT-17](../trainer/recipes/wnut17.md), Derczynski, Nichols, van
Erp and Limsopatham (2017), CC BY 4.0. Follow those recipes to make
the encoder and fetch the three recorded files. With the paths set
as below, train and assemble a local copy in fresh directories.

```sh
cargo build --release -p turbo-trainer-recipes --bin turbo-train-head
target/release/turbo-train-head train --corpus wnut17 --dir corpora/wnut17 \
    --bundle all-minilm-l6-v2 --out runs/wnut17 --crf --threads 6 --commit "$(git rev-parse HEAD)"
target/release/turbo-train-head assemble --bundle all-minilm-l6-v2 \
    --run runs/wnut17 --out wnut17-minilm
export TURBO_E2E_WNUT17_MINILM="$PWD/wnut17-minilm"
```

For the matching terminal check start the server with both models
using these names. Set `TURBO_MANUAL_ENTITIES_SERVER` in the terminal
that runs the examples.

```sh
turbo-kserve --listen 127.0.0.1:8081 \
    --model "name=wnut17-minilm,bundle=$TURBO_E2E_WNUT17_MINILM,device=cpu,sessions=1" \
    --model "name=gliner-small,bundle=$TURBO_E2E_GLINER_SMALL_21,device=cpu,sessions=1"
```

```sh
TURBO_MANUAL_ENTITIES_SERVER=http://127.0.0.1:8081 \
    cargo test -p turbo-manual-examples --test entities
```

## Checking the local preset

Start `turbo-kserve --learn` with the default build. From another
terminal, run the browser checks against that workbench.

```sh
TURBO_E2E_LEARN_URL=http://127.0.0.1:8080 bash scripts/e2e-web.sh
```

The preset check reads the lesson index, compares the enabled exercises
with the CPU and model requirements, and runs the first comparison. It
leaves the buttons that would change the catalog or train a model alone.

## Checking the relations lesson

Use the [two local packages](../manual/entities/relations.md#setting-up) with
the names `gliner-small` and `relations` from the lesson. Review the terms
before fetching either checkpoint. The tests do not install packages.
Start the workbench from the commit under test as in the lesson. Point
the browser check at that workbench and the terminal check at its gRPC
listener. Both tests send the examples from the lesson.

```sh
TURBO_E2E_RELATIONS_URL=http://127.0.0.1:8080 bash scripts/e2e-web.sh
TURBO_MANUAL_RELATIONS_SERVER=http://127.0.0.1:8081 \
  cargo test --locked -p turbo-manual-examples --test relations
```

Without those variables the missing-model and request checks still run.
