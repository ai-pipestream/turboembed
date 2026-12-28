---
title: Vocabulary and drift
summary: How much of each new document lies outside the words we started with?
time: 15 min
needs: task embed, write LearnVocabulary, write DeleteVocabularyArtifact, write SetCollection, write CreateIndex, write IndexDocuments, write DeleteIndex, write DeleteCollection
---

# Vocabulary and drift

We know about kites. What happens when the trains come in?
Use **Run** only on a [separate local server](#setting-up).

```turbo run drift
seed: red kite
seed: blue kite
text: red kite
text: red train
text: train train kite
caption: The reports arrive in order as each line goes into the index.
image: figures/drift.webp
```

## Two lines to learn from

Look at the first box. There are four words but only three
different ones. *Kite* occurs twice. *Red* and *blue* occur
once each. That gives us a **vocabulary**, a list of the
different words we saw.

We use all three words as a **baseline**. We will compare
each new document with the same list.

## Three lines to measure

Each line in the second box is a new document. We send the
lines one at a time to a [search index](index-and-search.md).
Each time we get a report back on a stream we opened before
we sent the first line. Point at a row, or use the arrow keys
to walk down the table.

1. *Red kite*. Both words are in the list. The first bar is
   empty. Nothing lies outside the baseline.
2. *Red train*. One word in two is outside. The bar is half
   full, 50%.
3. *Train train kite*. Two words in three are outside, about
   66.7%. Why does the report still name just one?

The percentage counts **occurrences**. The list of outside
terms gives each stem just once. An empty list reads
*(none)*. Try putting the word *none* on a line by itself.
It should appear without brackets. We keep comparing with the
original three words. Seeing *train* on the second line did
nothing to put it in the baseline for the third.

This is one way to watch for **drift**, a change in what is
coming in. A high reading could mean a new subject or a
spelling mistake. A change in the meaning of a familiar
word could pass unnoticed.

## Show the call

Open **Show the call** for `WatchCollection`. A collection
keeps counts across one or more indexes. We use one.
The watch and the collection both have a threshold of zero.
Even the first document gives us a report.

- `LearnVocabulary` takes the first box as a stream and
  stores a file. `ListVocabularies` lets us check the receipt.
  `DownloadVocabulary` gives us the file with the words and
  counts in it.
- `CreateIndex` names a fresh index and collection.
  `SetCollection` takes the words we read from the file.
  The index [stems](../text/stems-lemmas-stopwords.md) both
  the baseline and the new words. Try *kites*.
- Each `IndexDocuments` upload brings one report on the
  watch. We check it against the report on the upload itself.
  The table shows arrival order. It doesn't measure speed.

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
and click **Run** to see which words fall outside the vocabulary.

Wait while the example removes the index, the collection and
the vocabulary. **Stop** lets a write finish before cleanup.
If you lose the connection or close the program, check
**Search**, **Collections** and **Vocabulary** for leftovers.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example drift -- \
  --seed 'red kite' --seed 'blue kite' --text 'red kite' \
  --text 'red train' --text 'train train kite'
```

## Where to go next

1. Add *blue train* to the first box. Which bars change?
2. Change the last document to *train boat kite*. How many
   outside terms do you expect? What percentage?

See [learning a vocabulary](../../docs/grpc-vocabulary.md)
and [collection watches](../../docs/grpc-search.md#collections-and-drift-watchers).
