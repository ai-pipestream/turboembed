---
title: Reranking and extractive answers
summary: A passage can score well and still leave the question unanswered.
time: 10 min
needs: task rerank, task extractive-qa
---

# Reranking and extractive answers

Where did the kite turn up? **Run** uses two local models.
It downloads neither. [Check their terms](#setting-up) first.

```turbo run answers
query: Where was the red kite found?
text: The red kite was lost on Tuesday.
text: Mina found the red kite under the footbridge.
text: The red train left at noon.
caption: The second passage comes first, and the answer is a piece of that passage.
image: figures/kite-answer.webp
```

## Two questions for two models

We already have three passages. They might be the first
three hits of a [search](index-and-search.md). Keep their
original numbers. **p2** means the second line we put in.

The first model reads the question and a passage together.
How well do they go together? It scores each of the three
pairs and puts the passages in order. That is **reranking**.

Look at the orange bars. A full bar means 1. Here p2 gets
about 0.99954 and p1 gets 0.84891. We can almost forget
the train. But is an answer in p1?

The second model gets the same question and each passage
in turn. It can pick out a stretch of the passage or
**abstain**, that is, give no answer. We asked for at most
one stretch per passage. This is **extractive** question
answering. You can check every answer against the words
on the page.

Point at p1, or move to it with the arrow keys. It tells us
when the kite was lost. We asked where it was found. The
second model abstained. The length of the bar comes from the
first model. It says nothing about how sure the second one
is. In this run the server puts the first model's score on a
scale from 0 to 1 with a logistic function. We haven't measured
how often a passage at any given score answers a question.

## Count from the start of the passage

In p2 the answer is *under the footbridge*. Start at zero,
count spaces too and stop just before the full stop. We keep
code points 24 through 43. The range reads `24..44`.

Try putting `🚲 ` before *Mina*. That adds two code points,
one for the bicycle and one for the space. See if the model
picks out the same words.

```rust source=manual/examples/answers.rs item=extract
pub fn extract(text: &str, start: u32, end: u32) -> Result<String, String> {
    let points: Vec<_> = text.chars().collect();
    let span = points.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or("invalid answer range")?;
    Ok(span.iter().collect())
}
```

## Show the call

The line above the table shows how `AnalyzeQuery` reads
the question as [folded words](../text/stems-lemmas-stopwords.md) in English.
It loses the capital W and the question mark. Open **Show the
call**. Which question did we send the models?

`RerankAndHighlight` gets the original question, punctuation
and all. The words are there for comparison. The same call
gives us both the order and the answer ranges. We ask for
`EXTRACTIVE_QA` so the server uses the second model for the
highlights. With different models the answers may change.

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
and click **Run** to see which passage answers the question.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example answers -- \
  --model passages --qa-model answers --query 'Where was the red kite found?' \
  --text 'The red kite was lost on Tuesday.' \
  --text 'Mina found the red kite under the footbridge.' \
  --text 'The red train left at noon.'
```

## Where to go next

1. Ask *When was the red kite lost?* Which passage comes
   first now? We got *Tuesday*.
2. Ask *Who made the red kite?* If you get an answer,
   can you find evidence for it in the passage?

See [reranking](../../docs/reranking.md) and the
[request and reply](../../docs/grpc-analysis.md#rerank-and-highlight).
