---
title: Prompts, pooling and vector widths
summary: Can you keep a third of each vector and still find the ship? Compare four ways of asking the same question.
time: 12 min
needs: task embed
---

# Prompts, pooling and vector widths

Fogg took a train across America and a ship across the Atlantic.
Which passage answers the question below? Click **Run**. You need
the Snowflake model in [Setting up](#setting-up).

```turbo run widths
model: snowflake-arctic-embed-m-v1.5
query: How did Fogg cross the Atlantic?
text: Fogg sailed from New York on the Henrietta.
text: The train took Fogg across the United States.
text: Passepartout packed two shirts.
text: The Atlantic is an ocean.
caption: In the original example, without a prompt the train comes first. The query prompt puts the ship first at both widths. Mean pooling puts the train back on top.
image: figures/prompt-widths.webp
```

## What changed?

Read down a column. Each number is the cosine between the question
and a passage. The place is in parentheses. Click the column heading
to read the passage that came first.

In **Plain 768** the train wins. It has Fogg and a crossing, but it
won't get him to England. In **Prompt 768** the ship wins. Its cosine
actually went down, from 0.8236 to 0.4603. The train's went down more.
It's the order within a column that answers our question.

The passages got exactly the same vectors in both columns. What
changed was the question. The server put these words in front of it,
with a space at the end:

```text
Represent this sentence for searching relevant passages:
```

That's the **prompt**. This model learnt to tell a question from
a passage that way. The request says `PROMPT_QUERY`. The words come
from the model's `prefix_query`, which you can read with
`ModelMetadata`. Don't type them into the question too.

## How much of a vector do you need?

This model was trained to put useful information near the beginning
of each vector. In **Prompt 256** we ask the server to keep the first
256 numbers on both sides. It scales each shorter vector to length
one. The ship still wins, this time by about 0.0045. That's close.
A different question can give a different order.

At four bytes a number, the vector for a passage went from 3,072
bytes to 1,024. A million passages save 2,048,000,000 bytes of
vector storage. You still need room for the index and the text. And
the encoder still does the work of reading the whole passage.

Ask `Capabilities` for the model's `widths`. The first is its full
width. A model that lists only 768 won't take `output_dim` 256.
Cutting an arbitrary model's vectors yourself gives you no reason to
expect the order to hold.

## One vector out of many

The encoder gives you one vector per token. **Pooling** makes one
vector for the passage. The first three columns take the vector at
the special token at the beginning, called CLS. The encoder has
already let it read the other tokens.

In **Mean 768** we go back to the full width and keep the prompt.
This time we average the token vectors for the question and for each
passage. The train just beats the ship. This model comes with CLS
pooling. Try the model's setting first.

All four columns use the same rule to give a passage its place.
Count how many cosines are higher and add one. Two passages can tie.
Use the scores before rounding them for the table.

```rust source=manual/examples/widths.rs item=scores
pub fn scores(query: &[f32], docs: &[Vec<f32>]) -> Vec<String> {
    let values: Vec<_> = docs.iter().map(|row| cosine(wide(query), wide(row))).collect();
    values
        .iter()
        .map(|s| {
            let rank = 1 + values.iter().filter(|v| *v > s).count();
            format!("{s:.4} (#{rank})")
        })
        .collect()
}
```

**Show the call** shows the first request to `ModelInfer`, with the
question and all the passages. The second sends just the question
with the prompt. The last two columns need two calls each, one for
the passages and one for the question. That's six calls after
`ModelMetadata`. Each asks for `NORMALIZE_L2`. All six also ask for
`TRUNCATE_NONE`. If a passage or the question with its prompt is too
long, shorten it and run again. Otherwise we might compare two
passages that lost the very words that tell them apart.

## Setting up

Use a new local import of
[Snowflake's arctic-embed-m-v1.5](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5).
The run above used revision `e58a8f756156a1293d763f17e3aae643474e9b8a` on the CPU.
Download the [checkpoint files at that revision](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5/tree/e58a8f756156a1293d763f17e3aae643474e9b8a)
into `arctic` at the repository root. Take the tokenizer and configuration
files, including `1_Pooling`, and `model.safetensors`. The source and
commit flags record where the files came from. They do not fetch them.

```sh
cargo run --release -p turbo-bundle -- import \
  --id snowflake-arctic-embed-m-v1.5 --license Apache-2.0 \
  --source https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5 \
  --commit e58a8f756156a1293d763f17e3aae643474e9b8a \
  --pooling cls --normalize l2 \
  --prefix-query 'Represent this sentence for searching relevant passages: ' \
  arctic snowflake-arctic-embed-m-v1.5
```

The importer doesn't read the model card. In this new local bundle's
`manifest.json`, add `output_dims` to `embed` with the list `[256]`.
That width comes from the model card. Leave `dim` at 768. Check the
bundle and start a workbench:

```sh
cargo run --release -p turbo-bundle -- verify snowflake-arctic-embed-m-v1.5
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model bundle=snowflake-arctic-embed-m-v1.5,device=cpu,sessions=1
```

## Optional: run it from a terminal

The [widths program](../examples/widths.rs) prints the same matrix.

```sh
cargo run -p turbo-manual-examples --example widths -- \
  --model snowflake-arctic-embed-m-v1.5 \
  --query 'How did Fogg cross the Atlantic?' \
  --text 'Fogg sailed from New York on the Henrietta.' \
  --text 'The train took Fogg across the United States.' \
  --text 'Passepartout packed two shirts.' \
  --text 'The Atlantic is an ocean.'
```

## Where to go next

1. Ask `What did Passepartout pack?` Does the same passage win in
   all four columns?
2. Put the same passage in twice. Check the two places in each column.
3. Try four passages of your own, with a question you know the answer
   to. Would you trade the extra space for the order you get at 768?

See [declared widths](../../docs/bundle.md#declared-widths),
[embedding options](../../docs/kserve.md) and
[smaller vectors](../../docs/embeddings.md).
