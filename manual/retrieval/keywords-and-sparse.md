---
title: Keywords and sparse terms
summary: A search for "ferry" finds a story that never says ferry. Guess the words a model adds to a text.
time: 15 min
---

# Keywords and sparse terms

You may keep three words of this little journey, and somebody has to
find it again with them. Which three? Choose yours before you click
**Run**. This first part needs no model, just a
[workbench](../start/first-call.md).

```turbo run salience
mode: keywords
text: The express train left the station at noon. A second train waited at the station. The express train crossed the river.
caption: YAKE likes the first phrase best and the river least.
image: figures/keywords.webp
```

## Why is the river last?

I'd have kept the river. It's the only thing in the story you could
swim in.

The method here is called **YAKE**. It has never read anything but these
three sentences. It can't know what a river is, so it goes by what it
can see: how early a word comes, how often, in how many sentences,
whether it has a capital, and which words stand around it. The best
phrase gets 1, the worst gets 0 and the rest lie in between.

*River* comes up once, in the last words of the text. That's enough to
lose. Move the last sentence to the front and run it again. Now *express
train crossed* has the 1, and *noon* is at the bottom. The story is the
same. The keywords aren't.

That's the bargain. YAKE is quick, needs no model and works on any text.
And it can only give you words that are already there.

## Guess the words that aren't there

Suppose a friend remembers the story as *the one with the ferry*. They
search for *ferry*. No sentence says it, so a search for words comes back
with nothing.

Here's another idea. Let a model read the text and write down the words
that somebody might look for, each with a weight. Some of them are in
the text. The others it adds on its own. The result is a long list of
words with a weight of zero nearly everywhere, and we only keep what
isn't zero. That's a **sparse vector**.

Now you play. The model adds 162 terms to our three sentences. The first
box has nine guesses. Take some out, put in your own, one word each, and
see how many you get. You need the [local sparse model](#setting-up). If
you don't have it, step through the picture.

```turbo run salience
mode: sparse
guess: rivers trains crossing ferry railroad bridge ticket platform boat
query: ferry
text: The express train left the station at noon. A second train waited at the station. The express train crossed the river.
caption: The orange terms aren't in the passage. The model added them, and a search can find the passage by one of them.
image: figures/sparse.webp
```

### The words of the passage

*The* is there five times and *express* twice. Count words, and *the*
wins. The model gives *the* 0.4252 and *express* 2.3626. It learned from
other texts which words help to find one. *River*, YAKE's last choice,
comes second here with 1.6786. (Compare places between the two methods,
not numbers. They use different scales.)

### The words it added

Seven of the nine guesses are right. *Rivers*, *crossing* and *trains*
are close to what we wrote. *Ferry* and *bridge* are not. The model has
read enough to know how people get across a river.

Why do we have to guess at all? The reply has numbers, not words. Every
term is a place in the model's vocabulary: *ferry* is 7115. The page
sends your guesses through the model's own tokenizer, gets their numbers
and looks for them on the list. A word the tokenizer cuts in two never
matches. The table still has two terms near the top that my guesses
didn't name. Can you?

### The search

Now the friend searches for *ferry*. The model weighs the search as
well, and gives *ferry* 3.0747. The passage has *ferry* with 0.8939.
Multiply the two, and do the same for every term both sides have. Here
it's only one: 0.8939 × 3.0747 = 2.7484. The story is found.

## The bus that never came

Before you fall in love with this, search for *bus*. Read the three
sentences again if you like. There is no bus.

It scores 2.6401, nearly as much as the ferry. There's no ferry in the
story either, if we're honest. The model doesn't know what happened. It
knows what often goes together, and it gives the same credit to a lucky
guess and to a wrong one.

Now put *boat* in place of the last *train* and search for *boat*, which
scored 0 before. It goes to 7.6908. A word that is really there beats the
added ones easily. That's why people like to mix the two kinds of search,
as we did with [words and phrases](index-and-search.md).

## Show the call

The first block sends `AnalyzeDocumentProgressive` with the step
`turbo-keywords:yake`. The second asks for `turbo:sparse` instead, and
sends three requests: the passage, your guesses and the search. The
guesses only need `turbo:subwords`, the step that cuts words into
pieces.

An entry has a `term_id`, a `weight` and its `occurrences`. *Train* is
one entry, with three occurrences and one weight for all of them. An
added term has none. This is how the terminal program reads one of them.
It asks for UTF-8 bytes, and the page asks for the UTF-16 units that
JavaScript uses.

```rust source=manual/examples/salience.rs item=source
pub fn source(text: &str, start: u32, end: u32) -> Result<&str, String> {
    text.get(start as usize..end as usize).filter(|s| !s.is_empty()).ok_or_else(|| "invalid source span".to_owned())
}
```

Always use the same model for the texts and for the search. In another
model's vocabulary, 7115 is some other word.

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
and click **Run** under “Guess the words that aren't there”.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example salience -- \
  --mode sparse --guess 'rivers ferry bridge ticket boat' --query ferry \
  --text 'The express train left the station at noon. A second train waited at the station. The express train crossed the river.'
```

## Where to go next

1. Can you name three added terms that aren't in my list? Think of what
   else happens at a station.
2. Search for *midday departure*. The story says *noon* and *left*. Will
   it be found?
3. Try `東京駅と汽車 時間 駅。` as the passage. This model learned English.
   What does it do with characters it doesn't know?

Read about [keywords](../../docs/keywords.md),
[sparse retrieval](../../docs/splate.md) and the
[document map](../chunking/levels-and-map.md).
