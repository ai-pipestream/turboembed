---
title: Keywords and sparse terms
summary: The train comes up three times and the river only once. Which words would you keep for a search?
time: 10 min
---

# Keywords and sparse terms

You have room for a few words about a journey. Which would
you choose? Click **Run** on a [workbench](../start/first-call.md).
You can do this part without a model.

```turbo run salience
mode: keywords
text: The express train left the station at noon. A second train waited at the station. The express train crossed the river.
caption: The first phrase scores 1. The station turns up twice with the same score.
image: figures/keywords.webp
```

## Why is the river last?

Look down the rows. They follow the words of the passage.
Point at either *station*. Each row takes you to one mention.
You can also tap a row, or move through the rows with the
arrow keys.

**YAKE** picks words and short phrases from one text. It looks
at how soon a word turns up, how often and in how many sentences,
how it is capitalised and which words it keeps company with.
*Train* comes up three times. Each time it is part of a longer
phrase in the table.

Of the phrases it kept here, *express train left* scored highest
and *river* lowest. The server puts the best at 1 and the worst
at 0 when their scores differ. A zero still gets a row. Move
the last sentence to the start and run it again. Which phrases
kept their places in the ranking?

## What would you put in an index?

Start with the original passage again. The next **Run** needs
the [local sparse model](#setting-up). Without it, read the
picture and follow the numbers below.

```turbo run salience
mode: sparse
text: The express train left the station at noon. A second train waited at the station. The express train crossed the river.
caption: Express has the greatest weight, followed by river. Train has three hits. The model also gives weight to terms with no hit in the passage.
image: figures/sparse.webp
```

The model has a numbered vocabulary. Imagine a long row with
one place for every number. Most places have weight zero. We
can leave them out and keep just the numbers and weights of
the rest. That is a **sparse vector**.

Here it has 173 entries. The table shows the twelve heaviest.
Look at three of them.

- *River* has one hit but comes second, at 1.6786. The model
  learned which pieces to give weight to from other texts.
  Its weights and YAKE's scores have different scales. Compare
  the order within each list.
- *Train* has number 3345. Point at its row. All three mentions
  light up. The model gives the piece one weight for the whole
  passage, 1.6304. It doesn't give it three votes.
- Number 5485 has no hit. It is one of the 162 terms the model
  added. A search can match such a term even when the writer
  never used the word. The reply gives its number and weight.
  We would need the model's vocabulary to print the word.

For a piece in the passage the table shows its first spelling.
A piece can be part of a word. The number of hits counts places
with the same vocabulary number. Here number 100 stands for
`[UNK]`, a piece the model doesn't know. Several different
characters can have that number. Try `東京駅と汽車 時間 駅。` and
point at the row for ID 100. The four hits include two copies of *駅*.

Use the same model on the other
side of a search. Number 3345 can mean something else in
another vocabulary.

## Follow the train

The river diagram below the weights counts words in each chunk.
It shows up to eight frequent words. Pick *train* and then
*express*. There is a train in all three chunks but no express
in the middle one. *The* makes a wide stream. That is a good
reason to look beyond counts when you choose search terms.

## Show the call

Both blocks send `AnalyzeDocumentProgressive` with
`turbo-keywords:yake`. The second also asks for `turbo:sparse`
and chunks with a budget of 12 tokens. It uses the steps it
needs from `retrieval-v1` and calls `ProjectChunks` for the
word counts. The scores above the diagram cover the passage.

The span from the first *train* to the last would take in most
of the journey. Use the separate occurrences instead. This is
how the terminal program reads one of them in UTF-8 bytes.

```rust source=manual/examples/salience.rs item=source
pub fn source(text: &str, start: u32, end: u32) -> Result<&str, String> {
    text.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or_else(|| "invalid source span".to_owned())
}
```

The page asks for UTF-16 offsets to use in JavaScript.

## Setting up

The [OpenSearch model](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-v1)
is local only under the [catalogue rules](../../docs/licences.md).
Check the terms for MS MARCO before you use it. The script needs
`jq` and an existing acceptance for the download. It checks
the pinned files and imports the model on the CPU.

To read the terms without accepting them, use
`turbo-zoo accept LicenseRef-RestrictedPublic https://microsoft.github.io/msmarco/`.
Follow the [acceptance instructions](../../docs/zoo.md#acceptance-file)
if you decide to use the model. Use the same account and
`TURBO_ZOO_HOME` for the zoo and the script.

```sh
bash scripts/lesson-sparse.sh upstream-sparse opensearch-neural-sparse-encoding-v1
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model bundle=opensearch-neural-sparse-encoding-v1,device=cpu,sessions=1
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/retrieval/keywords-and-sparse`
and click **Run** under “What would you put in an index?” to try the sparse model.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example salience -- \
  --mode sparse --text 'The express train left the station at noon. A second train waited at the station. The express train crossed the river.'
```

## Where to go next

1. Replace the last *train* with *boat*. Which rows changed?
2. Try a place name you know. Does it get a single number or
   do you see pieces of it?

Read about [keywords](../../docs/keywords.md),
[sparse retrieval](../../docs/splate.md) and the
[document map](../chunking/levels-and-map.md).
