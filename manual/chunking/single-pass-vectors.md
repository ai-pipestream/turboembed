---
title: Single-pass chunk vectors
summary: He cost two thousand pounds. Who did? Let the model read the whole text before you cut it.
time: 12 min
needs: task embed
---

# Single-pass chunk vectors

Kiouni was an elephant. He cost two thousand pounds. Ask what the
elephant cost, and the answer is in the second sentence. But that
sentence never says *elephant*. It says *he*.

Cut the text into sentences, embed each one, and *he* could be anybody.
What if the model read the whole text first, and we cut it afterwards?
Click **Run**. You need [MiniLM](#setting-up).

```turbo run pooled
model: all-minilm-l6-v2
max-tokens: 12
query: What was the price of the elephant?
text: Kiouni was an elephant. He cost two thousand pounds. Passepartout was a servant. He lost his shoes in a temple.
caption: Embedded one by one, the sentence that names the elephant comes first. From one pass over the whole text, the sentence with the price does.
image: figures/pooled-question.webp
```

The first ranking embeds each sentence by itself, and the elephant wins
without a price in it: 0.4861 against 0.4051. In the second, the four
vectors come from one pass over the whole text. The price goes to the
top with 0.5451, and *Kiouni was an elephant.* falls to 0.4380. Not a
word in any of the chunks has changed.

## Watch the window

How does the elephant get into a sentence that doesn't mention it? Take
a text where the same four words come twice.

```turbo run pooled
model: all-minilm-l6-v2
max-tokens: 11
text: The bank approved a loan. We left the bank. Ducks were swimming in the river. We left the bank.
caption: The cuts put each copy of “We left the bank.” in a chunk of its own. The two copies are equal apart and differ when the model reads them in one window.
image: figures/pooled.webp
```

A model like MiniLM cuts a text into **pieces**, which are words or
parts of words, and gives every piece a vector. While it reads, each
piece looks at the others in its **window**, the stretch of text that
goes through the model at once. A chunk's vector is the average of its
pieces.

1. **Apart.** Four windows, one for each sentence. *We left the bank.*
   goes in twice and the same vector comes out twice. A vector has a
   cosine of 1.0000 with itself.
2. **Together.** One window with all 23 pieces. Now *bank* in chunk 2
   can look at *loan*, and both banks can look at the ducks.
3. **The cuts.** They come after the reading, and only choose which
   pieces go into which average.
4. **The two copies.** Their cosine is 0.9776. Same words, two vectors.

You will find this called **late chunking**, because the cut comes last.

## Did it find two kinds of bank?

It would be a lovely story: a lender in chunk 2, a riverbank in chunk 4.
Read the rows for 2 and 3 and for 3 and 4 before you tell it. The copy
nearer to the ducks is chunk 2, with 0.7791. Chunk 4, which comes right
after them, has 0.7690.

So the context got in, but these four numbers don't show what it did
there. The second copy also stands at another place in the window, and
that changes a vector too. A difference tells you that something
changed. To learn whether it helps, do what we did with the elephant:
ask a question you know the answer to, and see what comes first.

The last frame shows the price. Everybody in the window moves closer
together. The loan and the ducks go from 0.1784 to 0.5953, and nobody
would say that sentence 3 is now about money. Never compare a score
from one column with a score from the other.

## How big is one pass?

A chunk may have at most 11 tokens here, the
[chunk budget](exact-cuts.md). The window is much bigger. MiniLM's has
256 places, and our 23 pieces and the model's two special tokens leave
most of them empty. A long document takes several windows, and a piece
can't look outside its own. This block stops if the text needs a second
window, if a sentence doesn't fit the budget, or if it doesn't get two
to eight chunks.

## Show the call

`AnalyzeDocumentProgressive` cuts the text and makes the vectors in one
go. The step that reads first and cuts later is `turbo:chunk-vectors`.
It leaves the special tokens out of the averages.

`ProjectChunks` compares those vectors inside the server and sends back
a cosine for each pair, and for the question if there is one. Four chunks
make six pairs. The program counts them from zero, in the order of the
reply:

```rust source=manual/examples/pooled.rs item=pairs
pub fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)))
}
```

For **apart**, `ModelInfer` gets one row for each chunk. The rows
travel in one request and never see one another.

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

The [pooled program](../examples/pooled.rs) prints both columns. Leave
out `--query` to compare the chunks with one another.

```sh
cargo run -p turbo-manual-examples --example pooled -- \
  --model all-minilm-l6-v2 --max-tokens 12 \
  --query 'What was the price of the elephant?' \
  --text 'Kiouni was an elephant. He cost two thousand pounds. Passepartout was a servant. He lost his shoes in a temple.'
```

## Where to go next

1. Ask *Who lost his shoes?* Did the shared window help, or was that
   sentence doing fine by itself?
2. In the second block, replace the ducks with another copy of the first
   sentence. Which pairs are at 1.0000 apart, and what happens to them
   together?
3. Take a paragraph of your own that names somebody once and says *she*
   or *it* after that. Ask about one of the later sentences.

See [document analysis](../../docs/grpc-analysis.md),
[embeddings](../../docs/embeddings.md) and
[inspecting the graph](../../docs/grpc-inspect.md).
