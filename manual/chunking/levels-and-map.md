---
title: Chunk levels and the document map
summary: A story leaves by train and comes home by train. Draw it as a line and see where it returns.
time: 15 min
needs: task embed, profile default-v1
---

# Chunk levels and the document map

We take the morning train to a harbour. We look at some boats, help in a
garden and go home by train. If you had to draw that day as one line,
where would it end? Click **Run** and watch the line, with
[Potion](../start/first-call.md) as the model.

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
caption: Twelve chunks in reading order. The line leaves the railway, goes to the harbour and the garden, and comes back.
image: figures/atlas.webp
```

## A map without a mapmaker

The text went in, and the server cut it into twelve chunks and made a
vector for each. Nobody told it that a harbour isn't a garden. The three
chunks about the garden still landed together, far away from everything
else.

Then the last section starts, and the line goes back to where it began.
Chunk 10 has never been seen before. Its best match among the nine before
it is chunk 1, at 0.779. For the harbour that best match was 0.340, and
for the garden 0.282. That jump is how a program can notice that a story
comes back to something.

Now point at **12**. It's the last chunk and it isn't at the railway with
the others. Why not? Read it. We're on the train, looking out of the
window at a fishing boat. Its closest chunk is 4, at the harbour, with
0.676. With chunk 1 it has 0.522. It sits between the two because it's
about both.

## Twelve dots or four

In the last frame each section is one chunk. The text is the same, and we
stepped back from it. The two sizes are called **levels**. Level 0 has the
small chunks and level 1 has the sections, one for each heading.

What do you win? Railway and return now score 0.876, more than any two of
their small chunks do. And what do you lose? The boat in the carriage
window. It's one sentence in a section about a train, and on the map it
now pulls that dot only a little way up.

Search has the same choice to make. A small chunk can answer a small
question. A section knows what it's about.

## Don't trust the picture

A map is flat, and these vectors have 256 numbers each. We keep the two
directions in which they differ most, which is called **principal
component analysis**, and drop the rest. So two dots can lie on top of
one another and still be different. Look at 2 and 11. They nearly touch,
and their cosine is 0.578. Chunks 1 and 10 are further apart on the map
and score 0.779.

For the real scores, open **Every pair of 12 chunks** under the map. The
matrix has a cell for each pair, worked out from the whole vectors. The
outlines show the sections. Find row 1 and look along it. You can see the
return trip there too, as a patch far from the diagonal.

## Follow one word

Open **The words of 12 chunks**. Each stream is a word, and it's as wide
as the word is frequent at that point. Click **train**. It's wide at the
start, goes dry at the harbour and in the garden, and comes back at the
end: four times in the first section, four in the last.

So could we have found the return by counting *train*? Here, yes. But try
to do it for a story that leaves by *train* and comes home by *railway*.
The words differ, and the vectors may still be close.

The widest stream is *the*, by the way. Counting doesn't know which words
matter.

## Show the call

We send the document once to `AnalyzeDocumentProgressive` with the
`default-v1` profile and a budget of 32 tokens for a chunk. The chunker
makes the small chunks and groups them by section. Then we give the
result to `ProjectChunks`, once for each level. Each reply has the
places on the map, the words with their counts and the scores of that
level.

If one level has only a single chunk, there's no pair to compare and we
leave it out. For this lesson, use two to 64 chunks and at most 256
different words in each.

The score of 1 with 4 is also the score of 4 with 1, so the server sends
each pair once, in one long row. Here is how the terminal program finds a
pair in it. It counts rows and columns from zero.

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

1. Rewrite the last section so that we walk home through the garden. Where
   does the line end now? Say it before you run it.
2. Take out the four headings. What's left of level 1?
3. Paste something you wrote yourself, with a heading for each part. Does
   it come back to anything? Did you mean it to?

See [the chunk budget](exact-cuts.md), [chunk vectors](single-pass-vectors.md),
[analysis profiles](../../docs/grpc-analysis.md) and
[projections](../../docs/grpc-inspect.md).
