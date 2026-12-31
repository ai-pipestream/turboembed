---
title: Index and search
summary: The wrong kite wins on words alone. Watch what brings the right one to the top.
time: 10 min
needs: task embed, write CreateIndex, write IndexDocuments, write DeleteIndex, write DeleteCollection
---

# Index and search

You're looking for a *red kite*. Three sentences have at least one of
your words in them. Which should come first? Pick one before you click
**Run**. The page builds a small index on your
[local workbench](#setting-up), searches it and deletes it.

```turbo run search
query: red kite
fusion: score
text: A red kite circled the hill.
text: The kite was red.
text: A red fox slept.
caption: The second document wins on words alone, until the phrase carries the first one past it.
image: figures/search-scores.webp
```

Step back to the first frame and watch the second document lose its
place. It had both words. What did the first one have?

## Two searches in one

The figure plays two searches, one after the other, and adds them up.

**First, the words.** Look for *red* and *kite* anywhere in a sentence.
The first two documents have both. The third has a fox where we wanted
a kite, but the fox is red, and one word is enough to get on the list.

Why does *The kite was red* get 0.29136 and *A red kite circled the
hill* only 0.24562 for the same two words? The rule behind the numbers
is called **BM25**, and it asks two things.

- *How long is the text?* Two hits in a short sentence count for more
  than two hits in a long one. Here the winner is just the shorter of
  the two.
- *How rare is the word?* All three sentences have *red*, so it says
  little about any of them. The fox gets 0.06446 for it.

**Then, the phrase.** Now the words have to stand side by side, in the
order you typed them. Only the first document can say that. It gets
another 0.24562 and moves up to 0.49125. (Add the two on paper and you
get 0.49124. The server adds first and rounds afterwards.)

So the word search made an honest mistake. It counted the words and
never looked at what stood next to what.

## Turn the question round

What do you expect for *kite red*? The words are the same. Type it into
the box and run it again before you read on.

The word scores don't move, to the last digit. But nobody wrote *kite
red*, so the second search finds nothing, no score changes, and *The
kite was red* stays on top.

The phrase isn't fussy about everything. Add the line *Red, kites are
there.* and go back to *red kite*. The comma drops out, and *kites* and
*kite* share a [stem](../text/stems-lemmas-stopwords.md). The new line
wins, with 0.44003.

## Add places instead of scores

Adding the two scores worked because both came from BM25. What if one
search gave you scores around 0.3 and another around 30? The second
would drown the first.

Choose **Reciprocal rank** and run it again. Now the scores are thrown
away and only the places count. First place is worth 1/61, second 1/62,
third 1/63. A document that isn't on a list gets nothing for it.

| document | words | phrase | together |
| --- | --- | --- | --- |
| A red kite circled the hill. | second, 1/62 | first, 1/61 | 0.03252 |
| The kite was red. | first, 1/61 | not on it | 0.01639 |
| A red fox slept. | third, 1/63 | not on it | 0.01587 |

The winner is the same. Now look at the fox. With scores it was far
behind *The kite was red*, 0.06446 to 0.29136. With places it's right on
its heels. A place says who came first. It doesn't say by how much.

Why 61 and not 1? Without the 60, first place would be worth 1 and
second a half, and a single lucky first place could decide everything.
With it, two decent places beat one good one.

## Show the call

An **index** lets the server look up a word and go straight
to the chunks that have it. On each run the program makes a
fresh one in memory.

1. `ListCollections` checks the new name is free.
   `CreateIndex` uses it for both index and collection. It takes the model identity
   and width for the index from the first loaded embedding
   model. This search uses only words and phrases.
2. `IndexDocuments` takes a stream with one message per
   document. The page sends it through the workbench upload
   bridge.
3. `Search` asks for up to five chunks. Open **Show the call**
   for this request. The example name changes with each run.
   In the answer, `join_contributions` gives the part each
   child of the join added. A word can match several places,
   so adding up the scores on the places can count it twice.
4. Indexing also makes a **collection** that keeps counts of
   the words. `DeleteIndex` leaves those counts behind. We use
   `DeleteCollection` to remove them. If a run stops early
   we check whether the collection exists before removing it.
   **Stop** waits for any upload in progress before cleanup.
   Wait for the receipt. If the connection breaks or you close
   the page or terminal, check **Search** and **Collections**
   for anything left over on your local workbench.

The command takes no index name from the reader. Here is how
it makes one.

```rust source=manual/examples/search.rs item=fresh_name
pub fn fresh_name() -> String {
    let random = RandomState::new();
    format!("lesson-{:016x}{:016x}", random.hash_one(0), random.hash_one(1))
}
```

## Setting up

Use a separate local server for this lesson. The four permissions
apply to every index on it. Anyone who can use this workbench can
delete an index or a collection. Leave both listeners on the loopback address.

With [Potion](../start/first-call.md) in `potion-base-8M`, run
this from the repository root.

```sh
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --model bundle=potion-base-8M,device=cpu,sessions=1 \
  --workbench-allow /turbo.search.v1.TurboSearchService/CreateIndex \
  --workbench-allow /turbo.search.v1.TurboSearchService/IndexDocuments \
  --workbench-allow /turbo.search.v1.TurboSearchService/DeleteIndex \
  --workbench-allow /turbo.search.v1.TurboSearchService/DeleteCollection
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/retrieval/index-and-search`
and click **Run** to create the example index and search it.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example search -- \
  --query 'red kite' --fusion score \
  --text 'A red kite circled the hill.' \
  --text 'The kite was red.' --text 'A red fox slept.'
```

## Where to go next

1. Add *A red kite flew over the red fox.* It has *red* twice and the
   phrase as well. Does it win? And why did the other three scores
   change, when you didn't touch those lines?
2. Search three lines from your own notes for two words you know are
   there. Did the phrase decide it, or the length?

See [search over gRPC](../../docs/grpc-search.md) and
[keywords and sparse terms](keywords-and-sparse.md).
