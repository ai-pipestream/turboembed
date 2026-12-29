---
title: Chunk levels and the document map
summary: Where does a story return to an earlier idea? Read the same journey in twelve chunks and in four.
time: 15 min
needs: task embed, profile default-v1
---

# Chunk levels and the document map

We leave by train and come home by train. Can you see the
return trip? Click **Run** with [Potion](../start/first-call.md).

```turbo run atlas
model: potion-base-8M
max-tokens: 32
text: # The railway
text: The morning train brought us to the port. A porter lifted two bicycles down from the train.
text: We left our bags at the station. The train rolled out and the station fell silent.
text: From the footbridge we could see the railway turn inland. The last train home was due at six.
text: # The harbour
text: A fishing boat came in with the tide. Gulls circled the boat as the crew unloaded the catch.
text: The crew sold the fish beside the harbour wall. We bought two fish for supper.
text: By noon the tide had turned. One by one the fishing boats put out to sea.
text: # The garden
text: In the school garden the children planted beans. They tied each row of beans to a line of sticks.
text: Rain filled the water barrel behind the garden shed. The beans had grown a foot since Monday.
text: We helped pull weeds from the garden. The children sent us away with enough beans for a week.
text: # The return
text: Our train was waiting at the station. A porter carried our bags to the train.
text: We put the bicycles in the last carriage. The station clock struck six as the train began to move.
text: The railway ran above the harbour wall. From the train we could see a fishing boat returning on the tide.
caption: The map joins the chunks in reading order. The river counts words. The matrix lets you check a pair of dots against the original vectors.
image: figures/atlas.webp
```

## Where the journey turns

Read the map from the first dot to the last. With this model
you should have twelve dots. The line doubles back near the end.
On a phone, slide the map or river sideways. Point at a dot
or use the numbered buttons below the map.
Try **12**. Even dots that nearly coincide have their own buttons.
The last chunk has a train in it. What else can you see out
of the carriage window?

Select **Level 1**. Each dot now covers a section. Read the
headings. The first and fourth sections have plenty in common.
The third is about growing beans. Which dot would you expect to
be further from the first?

## Count a word

Find **train** in the term river. Click its name and look for
the marks in the text below it. There are four in the first
section and four in the last. The river shows up to eight of
the most frequent terms. A wider stream means more occurrences.
Even “the” counts. This profile lowercases tokens and counts
those containing a letter or a number. “Boat” and “boats” have
separate counts.

## Check the distance

In the level 1 matrix find row 1, column 4. You can use the
arrow keys inside the square. My CPU run gave 0.876. Row 1,
column 3 gave 0.213. These are cosines of the original vectors.
The map shows just two directions of variation, chosen by
principal component analysis. Dots can look close because you
can't see the other directions. Both levels use the same projection,
but each axis stretches to fit the dots on display. A centimetre
on one map needn't mean the same thing on the next.

Switch back to level 0. Look at the outlines on the diagonal.
Each groups the chunks in one section. Compare chunks 1 and 10.
They share the train and the porter. I got 0.779. The colours
stretch over the range of scores at the level you're looking at.
Compare numbers when you switch levels.

## Show the call

We send the document once to `AnalyzeDocumentProgressive`
with the `default-v1` profile. The chunker uses a budget of 32
tokens here. It makes the small chunks and groups them by top-level
section. The profile also runs `turbo:level-builder`, which builds
a tree including the document and nested sections. The dots are
the chunks with vectors, so a row of the tree needn't get a dot.

We give the same graph to `ProjectChunks` once for each level
with pairs. A lone parent has no pair, so we skip it. Each reply includes a two-dimensional projection, term
counts and the pairs at the requested level. The buttons switch
between replies already here. Use two to 64 chunks per level for
this comparison and at most 256 distinct terms per chunk.

The matrix has the same score above and below the diagonal.
The server sends each pair once. Here's how the terminal
program looks up a cell, with row and column counted from zero.
We check for missing and zero vectors first.

```rust source=manual/examples/atlas.rs item=score
pub fn score(upper: &[f32], n: usize, i: usize, j: usize) -> f32 {
    if i == j {
        return 1.;
    }
    let (a, b) = (i.min(j), i.max(j));
    upper[a * (2 * n - a - 1) / 2 + b - a - 1]
}
```

## Optional: run it from a terminal

Open **Show the call** for the full command. The
[atlas program](../examples/atlas.rs) prints the coordinates,
up to six frequent terms per chunk and each matrix. For a shorter trip
try this from the repository root.

```sh
cargo run -p turbo-manual-examples --example atlas -- \
  --model potion-base-8M --max-tokens 32 \
  --text '# Leaving' --text 'The train leaves the station.' \
  --text '# Returning' --text 'The train pulls into the station.'
```

## Where to go next

1. Change the return trip to a walk through the garden. Which
   sections are closest now? Check the words and the scores.
2. Remove the four headings. What happened to the level buttons?
3. Add another boat to the garden. Will “boat” make the eight
   most frequent terms?

See [the chunk budget](exact-cuts.md), [chunk vectors](single-pass-vectors.md),
[analysis profiles](../../docs/grpc-analysis.md) and
[projections](../../docs/grpc-inspect.md).
