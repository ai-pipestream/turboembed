---
title: Single-pass chunk vectors
summary: Read the same four words twice. Do they get the same vector?
time: 12 min
needs: task embed
---

# Single-pass chunk vectors

Which bank did we leave? Click **Run** and find the two copies
of the same sentence. You need [MiniLM](#setting-up).

```turbo run pooled
model: all-minilm-l6-v2
max-tokens: 11
text: The bank approved a loan. We left the bank. Ducks were swimming in the river. We left the bank.
caption: The cuts put each copy of “We left the bank.” in a chunk of its own. The matrix compares the two readings of each pair.
image: figures/pooled.webp
```

## Read the row for 2 and 4

In **Apart**, MiniLM gets “We left the bank.” twice. Each time it
starts from the beginning of that sentence. You get the same vector
back. Its cosine with itself is 1.

In **Together**, MiniLM sees all four sentences at once. Each
piece of a word gets a vector that can depend on the other pieces
in the window. Only then do we average the vectors within each cut,
leaving out the special tokens. That's how we get four vectors
from one pass.

On my CPU the cosine for chunks 2 and 4 was 0.9776. Can we say
that MiniLM found a lender in one sentence and a riverbank in the
other? The words moved to a different position too. And when you
embed a sentence on its own, pooling can include the special tokens.
A difference tells us the vectors changed. It doesn't tell us why.

## How big is one pass?

The [chunk budget](exact-cuts.md) here is 11 tokens. The window
is much bigger. Our 23 pieces and MiniLM's two special tokens fit
in 256 places. A long document can take many windows. This comparison
stops if it would need another one, a sentence won't fit, or we
get fewer than two or more than eight chunks.

## Show the call

The first request, `AnalyzeDocumentProgressive`, runs
`turbo-structure:blocks`, `turbo-sentdetect:rules`,
`turbo-tokenize:uax29-untyped`, `turbo:structure-boundaries`,
`turbo:subwords`, `turbo:chunker` and `turbo:chunk-vectors`.
We set `typed_result.chunk_text` to get back the exact text of
each chunk. We keep level zero, leaving out chunks made of other chunks.

For **Together**, `ProjectChunks` gives us the cosines of the
original vectors. We check the chunk indexes in its reply. Four
chunks make six pairs. We only need the part of the matrix above
the diagonal. Here's the order, counting from zero in the program.

```rust source=manual/examples/pooled.rs item=pairs
pub fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}
```

For **Apart**, we check the batch size with `ModelMetadata` and
give `ModelInfer` one row per chunk. Several rows can travel in
one request. Each row still has its own context. We calculate the
same six cosines from the reply. Timing the whole comparison
includes both readings and the calls between them.

## Setting up

From the repository root, fetch the pinned
[MiniLM files](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf)
(about 180 MB) and import them into a new bundle directory.
Start the workbench with the same model name as above.

```sh
bash scripts/lesson-pooled.sh minilm all-minilm-l6-v2
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model bundle=all-minilm-l6-v2,device=cpu,sessions=1
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/chunking/single-pass-vectors`
and click **Run** at the top of the lesson.

## Optional: run it from a terminal

The [pooled program](../examples/pooled.rs) prints both columns.

```sh
cargo run -p turbo-manual-examples --example pooled -- \
  --model all-minilm-l6-v2 --max-tokens 11 \
  --text 'The bank approved a loan. We left the bank. Ducks were swimming in the river. We left the bank.'
```

## Where to go next

1. Replace the sentence about ducks with another copy of the first
   sentence. Do you get 1 in both columns for the repeated pairs?
2. Swap the first and third sentences. Check the cuts before you
   compare the scores. Which pairs still have the same text?
3. Write a short story that uses the word “bat” twice. Can you tell
   from the scores alone which bat can fly?

See [document analysis](../../docs/grpc-analysis.md),
[embeddings](../../docs/embeddings.md) and
[inspecting the graph](../../docs/grpc-inspect.md).
