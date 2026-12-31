---
title: Vocabulary and drift
summary: We taught the server about kites. Now the trains are coming in. How would you notice?
time: 15 min
needs: task embed, write LearnVocabulary, write DeleteVocabularyArtifact, write SetCollection, write CreateIndex, write IndexDocuments, write DeleteIndex, write DeleteCollection
---

# Vocabulary and drift

You set up a search for a kite club. Since spring, somebody has been
filing railway reports in it, and nobody told you. Could the server have?
Let's list the club's words once and check each new document against
them. **Run** needs a [separate local server](#setting-up).

```turbo run drift
seed: a red kite flew over the hill
seed: the blue kite had a long tail
text: the red kite had a long tail
text: a kite fell on the train
text: the train left the station at noon
text: the train crossed the river
text: the red kite flew over the train
caption: The words that are not on the list pile up as the trains come in.
image: figures/drift.webp
```

## A list and a pile

The two lines in the first box give us a **vocabulary**: every word in
them, once. That makes 11. We use it as the **baseline**, the thing we
compare with, and from then on it doesn't change.

Then the five documents come in, one at a time. A word that is on the
list is fine. A word that isn't goes on the pile. The reading is the
share of the document's words that are outside.

- *The red kite had a long tail.* All seven are on the list: 0.0%.
- *The train left the station at noon.* Five of seven aren't: 71.4%. Only
  the two *the* are.
- *The red kite flew over the train.* Down to one in seven, 14.3%.

This is called **drift**: what comes in moves away from what you
prepared for. One high reading may be a typing mistake or a visitor. A
run of them, with the same words on the pile, is a new subject.

Notice *train*. It comes in four times and it's outside four times.
Seeing a word doesn't put it on the list. If it did, the reading would
sink by itself, and you'd sleep through the railway.

## What does zero mean?

Read the first document again. *The red kite had a long tail.* Did you
think of paper and string? A red kite is also a bird, and it does have a
long tail.

The server can't tell. It checks words and not meanings, so a birdwatcher
could fill your collection and the reading would stay close to zero. And
in the other direction, *a kite fell on the train* gets 50.0% partly for
*fell* and *on*. With two lines to learn from, even *on* is news. A real
baseline needs far more text than ours.

So a reading isn't good or bad. It tells you when to look.

## Accept the trains

Suppose the club really has taken up trains. Then the list is out of
date, and the readings are only noise. Make a decision: add this line to
the first box, and run it again.

```text
the train left the station
```

Before you do, guess the reading for *a kite fell on the train*, which
was 50.0%.

It's 33.3% now. *Train* is on the list, *fell* and *on* still aren't. The
last document goes from 14.3% to 0.0%. The river stays outside.

That's a new baseline. Nobody can tell you when it's time for one. If you
set it every night, no change will ever look like one, and if you never
do, you'll stop reading the reports.

## One count, two questions

Put *train train kite* in the second box, alone, with the two lines you
began with in the first. Two of its three words are outside, so the
reading is 66.7%. The pile gets *train* only once.

The percentage counts every time a word comes up. The pile lists each
term one time, and it lists **stems**: *crossed* is there as *cross*, so
that *crossing* and *crosses* count as the same. (Your reading may name a
word in a form nobody would write. That's what
[stemming](../text/stems-lemmas-stopwords.md) does.)

## Show the call

Open **Show the call** for `WatchCollection`. A collection
keeps counts across one or more indexes. We use one.
The watch and the collection both have a threshold of zero, so even a
document with nothing outside gives us a report. On a real server you'd
set it higher and hear only about the odd ones.

- `LearnVocabulary` takes the first box as a stream and
  stores a file. `ListVocabularies` lets us check the receipt.
  `DownloadVocabulary` gives us the file with the words and
  counts in it.
- `CreateIndex` names a fresh index and collection.
  `SetCollection` takes the words we read from the file.
  The index [stems](../text/stems-lemmas-stopwords.md) both
  the baseline and the new words.
- Each `IndexDocuments` upload brings one report on the
  watch. We check it against the report on the upload itself.
- `AnalyzeQuery` gives the page the stem of every word, so that it can
  mark the right ones. They have to add up to the report.

## Why give a vocabulary a new name?

Two people learning the same words can get the same file.
The store names it by its contents, including the language
in the header. We put a private tag after `en-x-` in that
header so each run gets its own file. Here is the terminal
example's pair of names.

```rust source=manual/examples/drift.rs item=names
pub fn names() -> (String, String) {
    let random = RandomState::new();
    let bits = format!("{:016x}{:016x}", random.hash_one(0), random.hash_one(1));
    let language = format!("en-x-{}-{}-{}-{}", &bits[..8], &bits[8..16], &bits[16..24], &bits[24..]);
    (format!("drift-{bits}"), language)
}
```

## Setting up

Use an empty directory and an isolated server. These permissions
let anyone with access remove other indexes, collections and
vocabularies too. Keep the listeners on the loopback address.

With [Potion](../start/first-call.md) in `potion-base-8M`,
run this from the repository root.

```sh
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --admin --vocabulary-dir "$(mktemp -d)" \
  --model bundle=potion-base-8M,device=cpu,sessions=1 \
  --workbench-allow /turbo.search.v1.TurboSearchService/CreateIndex \
  --workbench-allow /turbo.search.v1.TurboSearchService/SetCollection \
  --workbench-allow /turbo.search.v1.TurboSearchService/IndexDocuments \
  --workbench-allow /turbo.search.v1.TurboSearchService/DeleteIndex \
  --workbench-allow /turbo.search.v1.TurboSearchService/DeleteCollection \
  --workbench-allow /turbo.vocabulary.v1.TurboVocabularyService/LearnVocabulary \
  --workbench-allow /turbo.vocabulary.v1.TurboVocabularyService/DeleteVocabularyArtifact
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/retrieval/vocabulary-and-drift`
and click **Run** to watch the pile grow.

Wait while the example removes the index, the collection and
the vocabulary. **Stop** lets a write finish before cleanup.
If you lose the connection or close the program, check
**Search**, **Collections** and **Vocabulary** for leftovers.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example drift -- \
  --seed 'a red kite flew over the hill' \
  --seed 'the blue kite had a long tail' \
  --text 'the red kite had a long tail' \
  --text 'a kite fell on the train' \
  --text 'the train left the station at noon' \
  --text 'the train crossed the river' \
  --text 'the red kite flew over the train'
```

## Where to go next

1. Write a document about a train that reads 0.0%, using only words from
   the first list. How far do you get?
2. Take two sentences from your own notes as the list and three from
   another subject as documents. Which small words raise the reading for
   no good reason?

See [learning a vocabulary](../../docs/grpc-vocabulary.md)
and [collection watches](../../docs/grpc-search.md#collections-and-drift-watchers).
