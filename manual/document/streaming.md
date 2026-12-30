---
title: Streaming analysis
summary: Analyze a whole book and get each result as soon as it is ready. Then cancel a call halfway, and give one a deadline.
time: 15 min
needs: task embed, profile default-v1
---

# Streaming analysis

It takes nine steps to analyze a whole book, and the first of them has
finished long before the last. With a streaming call you don't have to
wait for all nine: the server sends each result as soon as it has it.

You need a workbench with `potion-base-8M` loaded.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. Click **Run**. The text is all of Lewis Carroll's
*Alice's Adventures in Wonderland*. The file comes from
[Project Gutenberg](https://www.gutenberg.org/ebooks/11).

```turbo run stream
sample: alice_in_wonderland.txt
model: potion-base-8M
caption: The twelve events of one analysis of a whole book, each at the time it reached this browser: the plan, one event for each of the nine steps, the finished document and a receipt.
image: figures/stream-whole.webp
```

## One request, twelve messages

The call is `AnalyzeDocumentProgressive`. gRPC calls this kind of method
**server streaming**: you send one request, and then you read messages
until the server says that it is done. A chat assistant that shows its
answer while it is still writing works the same way.

Each message is an **event**, and the picture has one row for each:

| Event | How many | What it brings |
|---|---|---|
| `started` | 1 | the plan: the names of all 9 steps, before any of them has run |
| `layers_ready` | 9 | one step has finished: what it wrote, and how long it ran |
| `complete` | 1 | the finished document |
| `receipt` | 1 | how the run ended, and which steps ran |

The first event names every step, so the page can draw nine empty rows
at once and fill each one when its event arrives. A step reads the text,
or what earlier steps wrote, and writes a **layer** of its own. For this
book the nine steps wrote:

| Step | Layer | What it wrote |
|---|---|---|
| `turbo-structure:blocks` | `turbo:structure` | 867 blocks, 860 of them paragraphs |
| `turbo-sentdetect:rules` | `turbo:sentences` | 1,393 sentences |
| `turbo-tokenize:uax29-untyped` | `turbo:tokens` | 29,948 words |
| `turbo:structure-boundaries` | `turbo:boundaries` | 1,393 boundary costs, one for the end of each sentence |
| `turbo-geo:names` | `turbo:entities` | 416 names, 6 of them places |
| `turbo:subwords` | `turbo:subwords` | 40,921 subwords, the words and parts of words the model reads |
| `turbo:chunker` | `turbo:chunks` | 9 chunks: 8 passages, and one for the whole book |
| `turbo:level-builder` | `turbo:levels` | 9 entries of an outline: the book and its 8 passages |
| `turbo:chunk-vectors` | `turbo:embeddings<turbo:chunks>` | 9 vectors, one for each chunk |

[The document graph](../graph/document-graph.md) draws these nine layers
one above the other for a short text.

The step `turbo-geo:names` looks words up in a list of 7,342 cities, and
`Alice` is on it, a city in Texas. That's why 402 of its 416 names are
`Alice`. A list can't tell the girl from the city. Look at the
**score** on a location. It tells how often a name used in the same
way was a place in texts where people had marked the places.

Nearly every `Alice` in the book scores 0.15, because it's also a
first name and nothing next to it points to a place. In the texts
used to write the rules, 73 of 478 such names were places. That gives
the group its score. It doesn't tell you how often Alice is a city in
this book. In *Alice, Texas* it would score 0.94.

To keep the places, take the locations that score 0.80 or more. This
book has six such mentions. Five are in one sentence, in which Alice mixes up London,
Paris and Rome. The sixth, Salt Lake City, is in the licence at the end
of the file.

Every event also has a number, its `sequence`, which counts up from 1
with no gaps. A program that has read 1 to 12 knows that it missed
nothing:

```proto source=server/proto/turbo_analysis.proto item=AnalyzeProgressiveEvent
message AnalyzeProgressiveEvent
{
  uint64 sequence = 1;

  oneof event
  {
    AnalysisStarted started = 2;
    AnalysisLayerBatch layers_ready = 3;
    AnalysisStepFailure step_failed = 4;
    DocumentGraphResponse complete = 5;
    // Sent after complete, or as a CANCELLED receipt before
    // DEADLINE_EXCEEDED if the worker detects expiry after the analyzer
    // returns. The cancellation receipt may list zero executed steps.
    // Expiry at the worker's initial check, before graph export, and
    // other stream errors carry no receipt. A stream without a terminal
    // receipt is incomplete.
    ProcessingReceipt receipt = 6;
  }
}
```

The times in the picture are measured in your browser: how long after
the page sent the call each event had arrived and been read. They change
from run to run, so run it twice and compare. Don't take them for the
speed of the server, though. Those times include the trip from the
server and the work your browser does to read the messages. The
[terminal section](#optional-run-it-from-a-terminal) near the end shows
the same call without a browser.

## Steps that run at the same time

Why do some events arrive so close together? Because the steps don't
wait in line. A step starts as soon as the layers it reads are there.
The server works out which step needs which, and gives each step a
**stage**. Stage 0 needs only the text, and each later stage needs
something from the one before it:

| Stage | Steps | What they read |
|---|---|---|
| 0 | `turbo-structure:blocks`, `turbo-sentdetect:rules` | only the text |
| 1 | `turbo-tokenize:uax29-untyped`, `turbo:structure-boundaries` | the sentences; for the boundary costs also the blocks |
| 2 | `turbo-geo:names`, `turbo:subwords` | the words |
| 3 | `turbo:chunker` | the blocks, the sentences, the boundary costs and the subwords |
| 4 | `turbo:level-builder`, `turbo:chunk-vectors` | the chunks; for the outline also the blocks and the sentences, for the vectors also the subwords |

Two steps of the same stage don't need each other. The server runs them
side by side, and their events can arrive in either order. The rows of
the picture follow the plan, and the number on a row's mark is the order
in which its event arrived. Look at `turbo-tokenize:uax29-untyped` and
`turbo:structure-boundaries`: finding 29,948 words takes longer than
working out 1,393 costs, so the second one usually reports first,
although the plan lists it later.

A step waits only for the layers it reads, not for a whole stage. No
other step reads the names, so nothing waits for `turbo-geo:names`. The
chunker can start as soon as it has the blocks, the sentences, the
boundary costs and the subwords, even if the server is still looking
for names.

Each `layers_ready` event also says how long its step ran on the server,
in `duration_us`, a number of microseconds. The table under the picture
shows it in the column **run time**. That is not the time in the column
**arrived**. When a step has finished, the server still has to pack up
the document and send it, and your browser has to read it.

There is one event you won't see here, because nothing you can send from
this page makes one of these steps fail. When a step does fail, the
server sends `step_failed` in place of `layers_ready`, with the names of
the steps that needed it and will not run. The other steps go on, and
the stream still ends with `complete` and a receipt, which then says
`FAILED`.

## Each step sends the whole document so far

What can a program do with the third event? Everything it could do with
the last one, for the layers that are there by then. A `layers_ready`
event doesn't bring only the new layer. It carries the whole document as
it stands, so a program can draw the sentences of the book while the
vectors are still being computed. The column **document so far** in the
table under the picture is the size of that copy. Here is one run
with this book. If a step from a later stage reports early, its layer
will already be in the copy you see.

| When these have reported | The document so far |
|---|---|
| both steps of stage 0 | 541.9 KB |
| both steps of stage 1 | 1.0 MB |
| both steps of stage 2 | 1.9 MB |
| the last step | 1.9 MB |

Most of it is two layers: the 29,948 words add about 480 KB and the
40,921 subwords about 820 KB.

You pay for this in bandwidth. Take two ways the steps could finish.
If the boundary costs come before the words and the names before the
subwords, the nine copies add up to about 11 MB. Put the words before
the costs and leave the names until last and it can take over 12 MB,
for a book of 170.6 KB. The sum depends on the order the steps
report in, because every copy after a large layer carries that layer
too. The line above the table gives the sum for your run. A program that
only wants the finished document still receives all of them.

So use this call when somebody is watching, or when you may want to stop
early: for a progress bar that names the step, for a page that fills in
as it goes, or for a tool that quits once it has what it needs.

## Cancel a call

A program that has what it needs can **cancel** the call. Click **Run**
on this block. It makes the same call, and the page cancels it as soon
as the fourth event has arrived.

```turbo run stream
sample: alice_in_wonderland.txt
model: potion-base-8M
stop-after: 4
caption: The same call, cancelled by the page after its fourth event: four rows are filled, and the other eight events never arrive.
image: figures/stream-cancel.webp
```

Four rows are filled and the rest stay empty. In the browser the call
ends with the status `canceled`. The page stops reading, so you see no
`complete` and no receipt. How much work did you save? You can't tell
from those four rows. Once the server notices the cancellation it
starts no further step. By then it may have sent more events, or
even finished the book.

You can cancel by hand as well. While a block runs, it has a **Stop**
button beside **Run**. This book is usually done before you reach the
button. *Pride and Prejudice* gives you a little longer: it is more than
four times as long, and its twelve events bring more than 50 MB into
your browser. Choose it in the first block, and be quick.

## Give a call a deadline

To cancel a call, somebody has to decide that it is time. With a
**deadline** the caller decides in advance how long it is willing to
wait. When the time is up a timer can end the call.
This block sends the longer book, *Pride and Prejudice*,
because a fast machine is done with *Alice's Adventures in Wonderland*
before the time is up.

```turbo run stream
sample: pride_and_prejudice.txt
model: potion-base-8M
deadline-ms: 75
caption: The same call with a longer book, Pride and Prejudice, and a deadline of 75 milliseconds: the deadline, the moment the call ended, and the events that arrived before it did.
image: figures/stream-deadline.webp
```

How many rows fill depends on your machine. On a slow or busy one it may
be none at all, and on a very fast one it may be all twelve. Choose
another time under **Deadline** and run it again.

The picture draws the deadline as a dashed line and the moment the call
ended as a solid one. The solid one usually comes later, often with a few
more rows filled in between. A page does one thing at a time: while it
is busy reading an event of several megabytes, its timer has to wait.

If you get all twelve events and the call finishes normally, you may
want to try a shorter time. When the deadline ends the call, the
status is `deadline_exceeded`. Three programs watch the clock:

- **This page.** Its client library starts a timer of its own. If that
  is the first to notice, the message is `the operation timed out`.
- **The workbench**, which passes the call on to the server together
  with the deadline. It keeps a timer too, and its message is
  `Connect deadline exceeded`.
- **The server.** Its message is `gRPC deadline exceeded`. If the
  worker notices the deadline after the analysis returns, it first
  sends a `CANCELLED` receipt. That receipt can list as few as zero
  steps. If time is up before the worker starts, there is no receipt.

The last frame of the picture tells you whose message reached the
page. Try the block a few times. You may get the same message every
time. If the page or workbench gives up first, it can miss a receipt
that the server sends later.

Give your own calls a deadline too. It limits how long you wait, and
gives the server a chance to stop work you no longer need.

## Many documents on one call

`AnalyzeDocumentProgressive` streams one way: one document goes in, and
many events come back. The server has a second streaming call,
`AnalyzeStream`, that streams both ways, which gRPC calls
**bidirectional streaming**. A program sends documents one after another
on a single call, each with an id, and the server answers each one with
that id. The answers come in the order the documents were sent or, if
the program asks for it, each as soon as it is done. There is one answer
for each document, by default its vector, and no events for the steps.
A document that fails gets a failure of its own, and the stream goes on.

The workbench accepts only one request message per call. Try this
in a terminal at the repository root, with the server still running
and `grpcurl` installed. The field `text` takes bytes, so `grpcurl`
expects base64. That's `QWxpY2U=` for *Alice*. Give the first document
a model the server doesn't have.

```sh
grpcurl -plaintext -import-path server/proto -proto turbo_analysis.proto -d @ \
    127.0.0.1:8081 turbo.result.v1.AnalysisService/AnalyzeStream <<'EOF'
{"header":{"order":"ANALYZE_ORDER_INPUT"}}
{"document":{"id":"a","model":"missing-model","text":"QWxpY2U="}}
{"document":{"id":"b","model":"potion-base-8M","text":"QWxpY2U="}}
EOF
```

Look for `failure` under `a` and `vectors` under `b`. You get the
vector on the same call even though the first document failed.
[The gRPC quickstart](../../docs/grpc-quickstart.md#3-analyzestream-with-grpcurl)
tries a longer text too.
[The reference](../../docs/grpc-analysis.md#streaming-bulk-document-analysis)
describes the messages and their limits.

## Optional: run it from a terminal

The block on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example stream -- \
    --sample alice_in_wonderland.txt \
    --model potion-base-8M
```

The [stream program](../examples/stream.rs) reads the book from the
repository's sample texts, makes the call, and prints a line the moment
each event arrives. This is one run on a desktop computer with an AMD
Ryzen 9 9950X3D. Your times will differ, and two steps of one stage may
change places. The document includes the name of the device that made
the vectors, so even the byte count on the `complete` line can differ.

```text
sent alice_in_wonderland.txt: 170566 bytes, profile default-v1, model potion-base-8M

    ms   #  event         step                          stage  run ms  wrote
     1   1  started       9 steps
     2   2  layers_ready  turbo-structure:blocks            0     0.2  turbo:structure 867
     3   3  layers_ready  turbo-sentdetect:rules            0     1.6  turbo:sentences 1393
     3   4  layers_ready  turbo:structure-boundaries        1     0.0  turbo:boundaries 1393
     5   5  layers_ready  turbo-tokenize:uax29-untyped      1     1.1  turbo:tokens 29948
    10   6  layers_ready  turbo:subwords                    2     2.5  turbo:subwords 40921
    12   7  layers_ready  turbo-geo:names                   2     3.1  turbo:entities 416
    16   8  layers_ready  turbo:chunker                     3     3.9  turbo:chunks 9
    17   9  layers_ready  turbo:level-builder               4     0.0  turbo:levels 9
    18  10  layers_ready  turbo:chunk-vectors               4     0.5  turbo:embeddings<turbo:chunks> 9
    20  11  complete      9 layers, a document of 1870850 bytes
    20  12  receipt       COMPLETE, 9 of 9 steps ran

12 events in 20 ms
```

The column `ms` is when the line was printed, counted from the moment
the call was sent, and `run ms` is how long the step itself ran. A step
with `0.0` took less than 0.05 ms. So the sentences of the whole book
were there after 3 ms, and everything after 20.

Add `--stop-after 4`, and the program cancels the call after the fourth
event, as the second block does. Try `--stop-after 12` instead. By
then you have the receipt and there is nothing left to cancel.

Leave off `--stop-after`. Add `--deadline-ms 10`. This program
talks directly to the server. If the server starts to answer in time,
you may see its cancellation receipt before the call ends. Here is
one such run:

```text
    ms   #  event         step                          stage  run ms  wrote
     1   1  started       9 steps
     2   2  layers_ready  turbo-structure:blocks            0     0.2  turbo:structure 867
     3   3  layers_ready  turbo-sentdetect:rules            0     1.6  turbo:sentences 1393
     3   4  layers_ready  turbo:structure-boundaries        1     0.0  turbo:boundaries 1393
     5   5  layers_ready  turbo-tokenize:uax29-untyped      1     1.0  turbo:tokens 29948
    11   6  layers_ready  turbo:subwords                    2     2.3  turbo:subwords 40921
    11   7  layers_ready  turbo-geo:names                   2     3.1  turbo:entities 416
    12   8  receipt       CANCELLED, 6 of 9 steps ran

the call ended with DEADLINE_EXCEEDED: gRPC deadline exceeded
8 events in 12 ms
```

In this run the receipt came after the 10 ms were over, because the server first
waits for the steps that are running. It lists the steps that reported
in time, here 6 of the 9. In your run it may be more or fewer. A step's
line can come a little after the deadline too, like the two at 11 ms
here, when the server was already sending it.

With `--deadline-ms 1` the time is sometimes up before the server has
started to answer. Then the client library's timer ends the call, and
the program prints `CANCELLED: Timeout expired`.

## Where to go next

Three things to try:

1. In the first block, choose *Company relationships*, a text of two
   sentences, and run it. All twelve events arrive almost together. There
   is little to gain from streaming when the whole job is that short.
2. In the second block, cancel after event 2, then after 6, then after
   8, and watch how many rows fill.
3. In the third block, choose a deadline of 1 ms. If the call ends before
   the plan arrives, no row fills. How long did the page wait?

The reference pages say more:

- [Progressive document analysis](../../docs/grpc-analysis.md#progressive-document-analysis-and-named-profiles)
  lists the events and the profiles a server offers.
- [The processing receipt](../../docs/grpc-analysis.md#the-processing-receipt)
  describes everything a receipt holds.
- [Deadlines](../../docs/grpc.md#deadlines)
  describes what the server does when a deadline passes.
- [The Connect bridge](../../docs/demo.md#the-connect-bridge)
  describes how a page's calls reach the server, and which calls it
  passes on.
