---
title: Chunking as an exact optimization
summary: Every way to split a text into chunks has a cost. Watch the server find the lowest one.
time: 20 min
needs: task embed, profile default-v1
---

# Chunking as an exact optimization

Where should a long text be split into **chunks** for search?
Watch two ways to split the same story.

You need a workbench with an embedding model loaded.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. If a **Model** menu appears, choose `potion-base-8M` to follow the
numbers in this lesson. Click **Run**.

```turbo run cuts
max-tokens: 64
text: Phileas Fogg lived alone in a house on Saville Row. Every day he walked to the Reform Club at half past eleven. One evening the talk at the whist table turned to a bank robbery. Fogg said that a man could now go around the world in eighty days.
text: His friends did not believe him. He bet twenty thousand pounds that he would do it himself. The train for Dover left that same evening at a quarter to nine. He took his new servant Passepartout and a carpet bag of banknotes.
text: A detective was waiting at Suez. Fix had a description of the bank robber, and it fitted Fogg. He asked London for a warrant and boarded the steamer to Bombay. The warrant would follow him around half the world.
text: The railway across India was not finished. The track stopped in the jungle fifty miles short of Allahabad. Fogg bought an elephant for two thousand pounds and hired a guide. On the way they rescued a young woman named Aouda. They reached Calcutta on the very day his schedule required.
caption: Seventeen sentences with the cost of every boundary between them, and two ways to split them into chunks of at most 64 tokens, with greedy chunking at a cost of 4510 and optimal chunking at 3106.
image: figures/cuts-strip.webp
```

This page shows the text and a picture of the last frame until the
workbench can run it. Open the lesson in the workbench to click
**Run**.

## Watch both ways to split the text

An embedding model turns a passage into one vector, as
[Embeddings and similarity](../vectors/embeddings-and-similarity.md)
shows. One vector for a whole book says little about any page of it. So
a long text is split into **chunks** first, and each chunk gets a
vector of its own. A search can then return the passage that answers a
question, and not the whole book.

Many programs fill a chunk to its limit and
start the next one wherever that happens to be, even in the middle of a
paragraph. TurboEmbed puts a cost on every possible split and finds the
chunks with the lowest total.

The box above holds the start of Jules Verne's *Around
the World in Eighty Days*, retold in four paragraphs, one on each line.

The server finds 17 sentences in the text, counts the tokens of each
one, and returns chunks of at most 64 tokens. A **token** is a word or
a part of a word, as the embedding model counts them
([Tokens, sentences and subwords](../text/tokens-sentences-subwords.md)
shows how). The figure plays two ways to make the chunks: greedy
chunking, which many programs use, and the server's. Use **Pause**,
**Back** and **Step** to go through it one frame at a time.

1. **The sentences.** Each block is one sentence, and its width is its
   number of tokens. The text has 213.
2. **The budget.** A chunk may have at most 64 tokens. The bar above the
   text is that long, so the text needs at least four chunks.
3. **The boundary costs.** Every boundary between two sentences has a
   cost: 400 where a paragraph ends, and 1000 in the middle of one.
4. **Greedy chunking.** It adds sentences to a chunk until the next one
   would not fit, then starts a new chunk. It splits the text after
   sentences 4, 9 and 14.
5. **The size penalty.** A chunk also has a cost for its size. It is 0
   at the target, 32 tokens, and grows with the distance from it. With
   the penalties, greedy chunking costs 4510.
6. **Optimal chunking.** The server splits the text after sentences 4,
   8 and 12, for 3106. No other way to split it within the budget costs
   less.

Point at a sentence or a chunk to read about it.

Look at the second greedy chunk. It has the whole paragraph about the
bet and then `A detective was waiting at Suez.`, the first sentence of
the next paragraph, so one vector has to stand for both. The chunk after
it starts with `Fix had a description of the bank robber`. Nothing in it
says who Fix is, or where he is waiting.

The server's chunks are the four paragraphs. No rule told it to split
where a paragraph ends. It added up costs, and the next three parts do
the same sum.

The server returns only its own chunks. The page works out the greedy
ones from the server's token counts and boundary costs.

## What a boundary costs

Some splits do more harm than others. Where a paragraph ends, the
subject often changes anyway. In the middle of one, a sentence may make
no sense without the one before it. So each kind of boundary has its own
cost, set in a few lines of the chunker:

```rust source=analysis/chunker/src/boundaries.rs item=Costs::default
fn default() -> Costs {
    let u = Boundaries::UNIT;
    Costs {
        section: 0,
        heading: u / 10,
        paragraph: u * 4 / 10,
        item: u * 6 / 10,
        sentence: u,
        after_heading: u * 4,
    }
}
```

`UNIT` is 1000. In a Markdown text, these are the costs you will meet:

| Boundary | cost |
|---|---:|
| where a section ends | 0 |
| where a paragraph ends | 400 |
| between two sentences of one paragraph | 1000 |
| after a heading | 4400 |

A heading ends like a paragraph, which costs 400, and `after_heading`
adds 4000. That keeps a heading with the text under it: to split them
costs more than four splits in the middle of a paragraph.

`heading` and `item` are rare. A new heading usually ends the section
before it, which costs 0, and every item of a list contains a paragraph,
so the boundary after it costs 400.

In this text, 3 of the 16 boundaries are the end of a paragraph and cost
400. The other 13 cost 1000. The costs have no unit. They matter only
next to each other, and next to the size penalty.

## The size penalty

Two splits between paragraphs cost 800, less than one split in the
middle of a paragraph. But the boundary costs alone wouldn't mind a
chunk of one short sentence next to a chunk filled to the limit. So every chunk also has a
**size penalty**.

The budget has a maximum and a **target**. The target is half the
maximum unless the request sets another, so it is 32 tokens here. A
chunk of 32 tokens has no penalty. For every other size, the penalty
grows with the square of the distance from the target:

```rust source=analysis/chunker/src/lib.rs item=penalty
pub fn penalty(size: u64, b: Budget) -> i128 {
    let t = i128::from(b.target.max(1));
    let d = i128::from(size) - t;
    i128::from(b.size_weight) * d * d / (t * t)
}
```

`size_weight` is 1000 unless the request sets another. The first
paragraph has 60 tokens, 28 more than the target:

```text
1000 × 28² / 32²  =  784000 / 1024  =  765.6, rounded down to 765
```

The square makes a small distance almost free and a large one
expensive:

| Distance from the target | size penalty |
|---:|---:|
| 4 tokens | 15 |
| 8 tokens | 62 |
| 16 tokens | 250 |
| 28 tokens | 765 |
| 32 tokens | 1000 |

The last row is a chunk of 64 tokens, the largest the budget allows. Its
penalty is as high as the cost of one split in the middle of a
paragraph.

A chunk costs the boundary it ends at plus its size penalty. The last
chunk ends where the text ends, so its cost is the penalty alone.

## Compare the two totals

The tables under the figure add it all up. Greedy chunking:

| chunk | sentences | tokens | boundary | penalty | cost |
|---:|---|---:|---:|---:|---:|
| 1 | 1 to 4 | 60 | 400 | 765 | 1165 |
| 2 | 5 to 9 | 57 | 1000 | 610 | 1610 |
| 3 | 10 to 14 | 59 | 1000 | 711 | 1711 |
| 4 | 15 to 17 | 37 | 0 | 24 | 24 |
| | | 213 | 2400 | 2110 | 4510 |

Optimal chunking:

| chunk | sentences | tokens | boundary | penalty | cost |
|---:|---|---:|---:|---:|---:|
| 1 | 1 to 4 | 60 | 400 | 765 | 1165 |
| 2 | 5 to 8 | 50 | 400 | 316 | 716 |
| 3 | 9 to 12 | 45 | 400 | 165 | 565 |
| 4 | 13 to 17 | 58 | 0 | 660 | 660 |
| | | 213 | 1200 | 1906 | 3106 |

Both ways make four chunks, and the first chunk is the same. The greedy
boundaries cost 2400, because two of them are in the middle of a
paragraph. The server's cost 1200. The greedy chunks don't do better on
size either: their penalties add up to 2110, and the server's to 1906.

Why didn't the server make every chunk 32 tokens long and avoid the
penalties? That takes about seven chunks, so six splits, and only three
boundaries cost 400. The splits alone would cost 4200. The lowest total
is a balance between the two costs, and here it is 3106.

## Change the budget

Move the slider under the figure, or type a number in the box beside it.
The page works out both ways again and sends nothing. To check its
answer, click the button next to the box, **Ask the server at 64**. The
number on the button follows the budget. The server makes its chunks at
that budget, and the page tells you whether they are the same.

These three budgets are worth trying. Type them in, or click the slider
and use the left and right arrow keys to move by one token.

- **60, then 59.** The first paragraph has 60 tokens. At 60 it fits in
  one chunk, and the text is split after sentences 4, 8 and 12, for
  3765. At 59 it no longer fits. The server adds a split after sentence
  2, and the total goes up to 4039.
- **113, then 114.** At 114 the split after sentence 8 disappears, and
  not because of the maximum: the new chunk has 95 tokens and would have
  fitted before. The target moved. Half of 113 is 56, rounded down, and
  half of 114 is 57. With a target of 57, that one chunk costs less than
  two of 50 and 45 tokens with a split between them: 1246 in all, and
  not 1261.
- **213.** The whole text fits in one chunk, and the server still splits
  it, after sentence 8. One chunk of 213 tokens is so far from the
  target, 106, that its penalty is 1018. Two chunks of 110 and 103 tokens
  cost 401, and 400 of that is the split.

At 256, the right end of the slider, the text is one chunk with a
penalty of 440. At 16, the left end, every sentence is a chunk of its
own. Sentence 8 has 17 tokens, and a sentence is never split, so its
chunk is marked as over the budget.

A request without a budget gets chunks as long as the model can read at
once, 8192 tokens for `potion-base-8M`. The whole story is then one
chunk.

## Find the lowest total with dynamic programming

How does the server know that no other way costs less than 3106? It
could add up every way there is. The text has 16 boundaries, and each
one is a split or it isn't, which makes 65,536 ways. In 47,146 of them
every chunk is within the budget. A computer does that in no time. But
each extra sentence nearly doubles the number, and a book has thousands
of sentences.

The server compares 70 chunks. Click **Run** to watch it.

```turbo run solve
max-tokens: 64
text: Phileas Fogg lived alone in a house on Saville Row. Every day he walked to the Reform Club at half past eleven. One evening the talk at the whist table turned to a bank robbery. Fogg said that a man could now go around the world in eighty days.
text: His friends did not believe him. He bet twenty thousand pounds that he would do it himself. The train for Dover left that same evening at a quarter to nine. He took his new servant Passepartout and a carpet bag of banknotes.
text: A detective was waiting at Suez. Fix had a description of the bank robber, and it fitted Fogg. He asked London for a warrant and boarded the steamer to Bombay. The warrant would follow him around half the world.
text: The railway across India was not finished. The track stopped in the jungle fifty miles short of Allahabad. Fogg bought an elephant for two thousand pounds and hired a guide. On the way they rescued a young woman named Aouda. They reached Calcutta on the very day his schedule required.
caption: A table with the lowest cost of splitting the text from each sentence on, filled from the last sentence back, and the chunks read from it.
image: figures/cuts-table.webp
```

It works because **the best way to split the rest of a text doesn't
depend on how the text before it was split**. If a chunk ends after
sentence 8, the best way to split sentences 9 to 17 is the same whatever
happened in the first eight. So the server works it out once and keeps
the answer in a table. To solve a problem from its small ends like this,
and reuse the answers, is called **dynamic programming**.

The table has one entry for each sentence: the lowest cost of splitting
the text from that sentence on. It is filled from the last sentence
back, because each entry needs the entries after it:

```text
the entry for sentence i  =  the lowest of these totals, one for each sentence j where a chunk from i can end:

    the boundary cost after j  +  the size penalty of i to j  +  the entry for sentence j + 1
```

Take sentence 9, `A detective was waiting at Suez.` A chunk that starts
there can end after sentence 9, 10, 11, 12 or 13. With sentence 14 it
would have 66 tokens, too many for the budget.

| the chunk ends after | boundary | penalty | rest | total |
|---:|---:|---:|---:|---:|
| 9 | 1000 | 610 | 1095 | 2705 |
| 10 | 1000 | 97 | 1139 | 2236 |
| 11 | 1000 | 8 | 1024 | 2032 |
| 12 | 400 | 165 | 660 | 1225 |
| 13 | 1000 | 430 | 316 | 1746 |

The rest is the entry for the sentence after the chunk, which is in the
table already. Ending after sentence 11 gives a chunk of 35 tokens with
a penalty of only 8. It still costs 807 more than ending after 12,
because it splits a paragraph and the rest costs more. So the entry for
sentence 9 is 1225, and the table remembers that its chunk ends after
sentence 12.

When the table reaches sentence 1, its entry is the answer: 3106. Now
read the chunks from the front. The one from sentence 1 ends after 4,
the one from 5 after 8, the one from 9 after 12, and the one from 13 at
the end of the text.

The sums are exact. Every cost is a whole number, because the one
division, in the size penalty, is always rounded down. When two ways
cost the same, the server takes the one with the shorter chunk where
they first differ, so the same text and the same budget always give the
same chunks. The work grows with the number of sentences times the
number that fit in a chunk. The function is `solve` in
[the chunker's optimizer](../../analysis/chunker/src/optimizer.rs).

## What "exact" does and doesn't mean

Exact means that with these costs, this target and this budget, no other
way to split the text costs less. It doesn't mean that these are the
best chunks for your search. That depends on how well the costs fit your
texts, so here is what goes into them:

- **Structure, not meaning.** The chunker sees sentences, paragraphs,
  headings and sections. It doesn't know that the third paragraph is
  about Fix. In a text typed as one paragraph every boundary costs 1000,
  so the size penalties decide between plans with the same number of splits.
- **Every top-level section starts a new chunk.** A section is top-level
  when its heading isn't under another heading, and text before the
  first heading counts as one too. The server splits each of them
  separately and never puts two into one chunk, however short they are.
  For a text with more than one, the two figures show only the server's
  chunks, because the page's calculation covers a single section.
- **This request keeps sentences whole.** One that is longer than the budget is a
  chunk of its own, and the answer marks it `over_budget`. Other requests can use clause cuts
  to split a long sentence. In these figures, a table or a block
  of code can be split where the server sees a sentence end.

You can change more than the maximum. `chunk_budget` takes `max_tokens`,
`target_tokens` and `size_weight`, and this lesson set only the first.
[The chunker's size weight](../../docs/chunker-size-weight.md) measures
what the weight does to real documents. The library can also raise or
lower the cost of a boundary by how much the subject changes there, or
by a word such as `however` at the start of the next sentence
([Lexical cohesion and discourse boundaries](../../docs/chunker-text-signals.md)).
The profile in this lesson, `default-v1`, uses structure alone.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example cuts -- \
    --model potion-base-8M --max-tokens 64 \
    --text 'Phileas Fogg lived alone in a house on Saville Row. Every day he walked to the Reform Club at half past eleven. One evening the talk at the whist table turned to a bank robbery. Fogg said that a man could now go around the world in eighty days.' \
    --text 'His friends did not believe him. He bet twenty thousand pounds that he would do it himself. The train for Dover left that same evening at a quarter to nine. He took his new servant Passepartout and a carpet bag of banknotes.' \
    --text 'A detective was waiting at Suez. Fix had a description of the bank robber, and it fitted Fogg. He asked London for a warrant and boarded the steamer to Bombay. The warrant would follow him around half the world.' \
    --text 'The railway across India was not finished. The track stopped in the jungle fifty miles short of Allahabad. Fogg bought an elephant for two thousand pounds and hired a guide. On the way they rescued a young woman named Aouda. They reached Calcutta on the very day his schedule required.'
```

The [cuts program](../examples/cuts.rs) makes the same call as the page.
Then it makes a second one, `ProjectChunks`, which compares other ways
to chunk a text that the server has already analysed. Greedy chunking is
called `fill_and_cut` there
([Document inspection, projection and export over gRPC](../../docs/grpc-inspect.md#projectchunks)).

```text
potion-base-8M: 17 sentences, 213 tokens, at most 64 a chunk, target 32

greedy chunking
chunk  sentences  tokens  boundary  penalty  cost
    1        1-4      60       400      765  1165
    2        5-9      57      1000      610  1610
    3      10-14      59      1000      711  1711
    4      15-17      37         0       24    24
total 4510

optimal chunking (the server's chunks)
chunk  sentences  tokens  boundary  penalty  cost
    1        1-4      60       400      765  1165
    2        5-8      50       400      316   716
    3       9-12      45       400      165   565
    4      13-17      58         0      660   660
total 3106
```

The [solve program](../examples/solve.rs) takes the same arguments.
Replace `--example cuts` with `--example solve`, and it fills the table
with the library's own optimizer and prints it, last sentence first:

```text
potion-base-8M: 17 sentences, 213 tokens, at most 64 a chunk, target 32

from  candidates  best end  boundary  penalty  rest  total
  17           1   the end         0      430     0    430
  16           2   the end         0       79     0     79
  15           3   the end         0       24     0     24
  14           4   the end         0      316     0    316
  13           5   the end         0      660     0    660
  12           5  after 14      1000        0    24   1024
  11           5  after 12       400       79   660   1139
  10           5  after 12       400       35   660   1095
   9           5  after 12       400      165   660   1225
   8           5   after 8       400      219  1225   1844
   7           4   after 8       400        0  1225   1625
   6           4   after 8       400      118  1225   1743
   5           5   after 8       400      316  1225   1941
   4           4   after 4       400      250  1941   2591
   3           4   after 4       400        0  1941   2341
   2           5   after 4       400      165  1941   2506
   1           4   after 4       400      765  1941   3106

split after 4, 8, 12: total 3106
70 candidate chunks, 47146 ways to split the text
```

The candidates of a row are the chunks that can start at its sentence.
There are 70 in all.

## Where to go next

- Join the four paragraphs into one line, so that every boundary costs
  1000. Will the server make more chunks or fewer? Guess, then click
  **Run**. It splits after sentences 3, 7, 10 and 14: five chunks of 37
  to 49 tokens, for 4633. Greedy chunking costs 5110.
- Put the line `# Around the world` above the first paragraph in both
  boxes. If you have changed them, **The lesson's own** brings the
  original text back. The heading and the paragraph have 64 tokens
  together. As one chunk they cost 400 for the boundary and 1000 for the
  size. As two chunks of 32 they cost 1000 and 400 for the boundaries,
  and nothing for the size. That is a tie. Look at sentence 1 in the
  second figure: which end does the server take?
- Add a sentence of more than 64 tokens and find its chunk. How high is
  the penalty?
- Paste a few paragraphs of your own, and try the budget you would give
  your own embedding model.
- [The analysis result layer over gRPC](../../docs/grpc-analysis.md#progressive-document-analysis-and-named-profiles)
  describes the call and its profiles.
- [Chunker cut identity and DP margins](../../docs/chunker-cut-identity.md)
  shows how to ask how much more the second-best split costs.
- [Integrating turboembed](../../docs/integration.md#the-pipeline)
  runs the chunker from Rust, without a server.
