---
title: Reranking and extractive answers
summary: A passage can score 0.99865 and still not have the answer. Two models tell you which is which.
time: 12 min
needs: task rerank, task extractive-qa
---

# Reranking and extractive answers

Someone found the red kite. Where? A search gave you three passages, and
you'd like the answer, not some reading to do.

Two models share the work. The first puts the passages in order. The
second looks for the words that answer you. Both run on your machine,
and this page downloads neither, so [check their terms](#setting-up)
first. Then click **Run**.

```turbo run answers
query: Where was the red kite found?
text: The red kite was lost on Tuesday.
text: Mina found the red kite under the footbridge.
text: The red train left at noon.
caption: The second passage moves to first place, and the answer is a piece of that passage.
image: figures/kite-answer.webp
```

## How well do they go together?

The three passages could be the first hits of a
[search](index-and-search.md). That search compared words. The first
model here, the **reranker**, reads the question and a passage side by
side, as one text, and says how well the two go together. It does that
three times, once per passage, and sorts by the score.

Mina's passage goes from place 2 to first with 0.99954. The train gets
0.00007, and we can forget it. That's **reranking**. Reading every pair
is slow work, so you do it with the few passages a search has already
found and not with a million.

Look at **p1**, though. *The red kite was lost on Tuesday* gets 0.84891.
That's a high score for a passage that doesn't tell us where.

## Where are the words?

The second model gets the question and one passage at a time. It may
point to a stretch of the passage or point to nothing. When it points
to nothing we say it **abstains**. It never writes a word of its own.
That's why it's called **extractive** question answering: you can put
your finger on every answer it gives.

In p2 it points to *under the footbridge*. In p1 it abstains, and the
0.84891 doesn't change its mind.

## The question nobody can answer

We know where the kite was *found*. Where was it *lost*? Read the three
passages first. Do any of them say?

```turbo run answers
query: Where was the red kite lost?
text: The red kite was lost on Tuesday.
text: Mina found the red kite under the footbridge.
text: The red train left at noon.
caption: Two passages score above 0.99, and neither of them has the answer.
image: figures/kite-no-answer.webp
```

Now p1 has 0.99865 and p2 has 0.99259. If you only read the scores,
you'd think you had found the answer twice. But the second model
abstains three times, and it's right. We know the day and not the place.

So keep the two numbers apart in your program. The score says *this
passage is about your question*. It doesn't say *the answer is in here*.
When every passage abstains, show the passages if you like, but don't
show an answer.

Can the second model be wrong too? Of course. On these three passages we
can check it by reading them. How often it's right on yours is something
you'd have to measure on yours.

## Count to the answer

Go back to the first figure and point at p2. The reply says the answer
is characters 24 to 44. Start at zero, count the spaces too and stop
before 44, which is the full stop.

The unit is the **code point**, not the byte. Put `🚲 ` in front of
*Mina* and run it again. The bicycle takes four bytes, but it's one code
point, and with the space the answer moves by two, to 26..46. This is
how the terminal program takes the answer out of the passage.

```rust source=manual/examples/answers.rs item=extract
pub fn extract(text: &str, start: u32, end: u32) -> Result<String, String> {
    let points: Vec<_> = text.chars().collect();
    let span = points.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or("invalid answer range")?;
    Ok(span.iter().collect())
}
```

[Views and offsets](../start/views-and-offsets.md) has the other units.

## Show the call

One call does it all. `RerankAndHighlight` takes the question, the
passages and the names of the two models. `highlight_mode` is
`EXTRACTIVE_QA`, which is how the second model gets its turn, and we ask
for at most one stretch per passage.

In the answer each passage has its score in `calibrated_probability`,
its old place in `input_index`, and either one entry in `highlights` or
`qa_abstained`. The score is squeezed into 0 to 1 by a logistic
function. The name of the field promises a bit much: we haven't measured
how often a passage with 0.9 really has the answer, and the second
figure shows you why it matters.

## Setting up

Read the [catalogue rules](../../docs/licences.md) before
you fetch either model. The MiniLM reranker was trained on
[MS MARCO](https://microsoft.github.io/msmarco/), with terms
for non-commercial use. The deepset RoBERTa model was trained
on SQuAD 2.0, which has share-alike terms. Use both locally.

Follow [the reference image instructions](../../docs/setup/bundles.md#the-reference-image)
to make copies of the two recipes in `models/recipes` with
your local image id. For the reranker follow the
[acceptance instructions](../../docs/zoo.md#acceptance-file)
for MS MARCO. The [QA recipe](../../docs/extractive-qa.md)
requires `--accept-terms` on each fetch, even with a recorded
acceptance in the zoo. Read the terms above and run these
commands only if you agree.

```sh
cargo run -p turbo-bundle -- make models/recipes/ms-marco-minilm-l6-v2-rerank.json upstream-passages passages
cargo run -p turbo-bundle -- make --accept-terms models/recipes/roberta-base-squad2.json upstream-answers answers
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model name=passages,bundle=passages,device=cpu,sessions=1 \
  --model name=answers,bundle=answers,device=cpu,sessions=1
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/retrieval/rerank-and-answers`
and click **Run** to see which passage has the answer.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example answers -- \
  --model passages --qa-model answers --query 'Where was the red kite found?' \
  --text 'The red kite was lost on Tuesday.' \
  --text 'Mina found the red kite under the footbridge.' \
  --text 'The red train left at noon.'
```

## Where to go next

1. Ask *When was the red kite lost?* Which passage comes first now,
   and which words does the second model point to?
2. Ask *Who made the red kite?* The best passage scores 0.87101.
   Before you look, do you expect an answer?
3. Add a fourth passage that says where the kite was lost. Do all the
   models agree on it now?

See [reranking](../../docs/reranking.md) and the
[request and reply](../../docs/grpc-analysis.md#rerank-and-highlight).
