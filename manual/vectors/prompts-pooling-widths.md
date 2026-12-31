---
title: Prompts, pooling and vector widths
summary: One question, four passages, one model. Three settings decide whether the ship or the train wins.
time: 12 min
needs: task embed
---

# Prompts, pooling and vector widths

*How did Fogg cross the Atlantic?* You and I know it was a ship. Ask a
good embedding model and it may tell you he took the train.

It isn't the model's fault. We asked it badly. Click **Run** and watch
the ship and the train change places three times, with the same four
passages and the same model. You need the Snowflake model in
[Setting up](#setting-up).

```turbo run widths
model: snowflake-arctic-embed-m-v1.5
query: How did Fogg cross the Atlantic?
text: Fogg sailed from New York on the Henrietta.
text: The train took Fogg across the United States.
text: Passepartout packed two shirts.
text: The Atlantic is an ocean.
caption: The query prompt puts the ship first, a third of the numbers is enough to keep it there, and mean pooling hands the lead back to the train.
image: figures/prompt-widths.webp
```

We wrote the question and the four passages for this lesson, drawing on
Jules Verne's [*Around the World in Eighty Days*](https://www.gutenberg.org/ebooks/103).

Every number is the [cosine](../start/first-call.md) between the
question and a passage. The figure changes one setting at a time.

## Tell the model it's a question

In the first frame the train is ahead, 0.8311 to 0.8236. You can see how
it got there. The passage has Fogg in it and a crossing. It's just the
wrong crossing.

In the second frame the ship comes first. The passages didn't change.
Their vectors are the same to the last digit. What changed was the
question. The server put these words in front of it, with a space at the
end:

```text
Represent this sentence for searching relevant passages:
```

That's a **prompt**. When this model was trained, every question began
with those words and no passage did. So they tell it which side it's on:
don't look for a text that *sounds like* this one, look for one that
*answers* it.

Now look at the ship's cosine. It went from 0.8236 to 0.4603. That looks
like a disaster, and it's the best thing that happened to it, because
the train went down further, to 0.4498. A cosine alone means little. The
order is what you get from a search.

You don't type the prompt yourself. The request says `PROMPT_QUERY`, and
the server takes the words from the model's own `prefix_query`. Type them
too, and the model reads them twice.

## Keep a third of the numbers

The vectors have 768 numbers. In the third frame we keep the first 256,
throw away the rest and scale what is left to length one.

The ship still wins. By how much? 0.5051 to 0.5006, or 0.0045. With all
768 numbers the lead was 0.0105. We kept a third of the vector and less
than half of the lead.

What did we get for it? At four bytes a number, a passage goes from
3,072 bytes to 1,024. A million passages save 2,048,000,000 bytes. The
model does as much work as before, since it still has to read the whole
text to give you the first 256 numbers.

You can't do this to any model. This one was trained to put what matters
most at the front. For a model that wasn't, the first 256 numbers are
just 256 numbers. `Capabilities` lists the `widths` a model allows, and
the server refuses the others.

## One vector out of many

The model gives a vector for every token. **Pooling** turns them into
one. In the first three frames we took the vector of a special token at
the front, called CLS. It has no text of its own. Its job is to read all
the others.

In the last frame we average all the tokens instead. That's called
**mean pooling**, and plenty of good models work that way. This one
doesn't. The train is back in front, 0.6151 to 0.6135.

Nothing failed. There was no warning, and the numbers look as good as
any. That's what makes this mistake expensive: you'd only notice when
somebody couldn't find the ship. Use the pooling the model came with. If
you leave the setting out, the server does.

## Read the lead before you round it

Four decimal places can hide a tie, or make one up. The program compares
the scores first and rounds them afterwards for the table. A place is
one more than the number of scores that are higher, so two equal
passages share it.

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

One question can't tell you which setting is best. It can show you that
the setting matters. For your own search, collect twenty questions whose
answer you know, and count.

## Show the call

**Show the call** has the first of six requests to `ModelInfer`, the one
with the plain question and all four passages. The second sends only the
question, with `PROMPT_QUERY`. The last two settings take two calls
each, one for the passages and one for the question.

All six ask for `NORMALIZE_L2` and `TRUNCATE_NONE`. The second one is
there to protect us. A text that is too long gets refused, not cut.
Otherwise we might compare two passages that lost the very words that
tell them apart.

## Setting up

Use a new local import of
[Snowflake's arctic-embed-m-v1.5](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5).
The numbers above come from revision `e58a8f756156a1293d763f17e3aae643474e9b8a` on the CPU.
From the repository root, give the setup script a directory for
the [checkpoint files](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5/tree/e58a8f756156a1293d763f17e3aae643474e9b8a)
and a new directory for the bundle. It downloads about 436 MB,
checks the files, imports the model with its prompt and declares
256 as the shorter width from the model card. Then it verifies the
bundle. Use the same name for the model when you start the workbench.

```sh
bash scripts/lesson-widths.sh arctic snowflake-arctic-embed-m-v1.5
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model bundle=snowflake-arctic-embed-m-v1.5,device=cpu,sessions=1
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/vectors/prompts-pooling-widths`
and click **Run** at the top of the lesson.

## Optional: run it from a terminal

The [widths program](../examples/widths.rs) prints the four settings side by side.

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

1. Ask *How did Fogg cross America?* Which passage should win now, and
   does any setting get it wrong?
2. Ask *What did Passepartout pack?* The winner is the same in all four
   frames. What makes this question so much easier than ours?
3. Try four passages of your own, with a question you know the answer
   to. Would you trade the extra space for the order you get at 768?

See [declared widths](../../docs/bundle.md#declared-widths),
[embedding options](../../docs/kserve.md) and
[smaller vectors](../../docs/embeddings.md).
