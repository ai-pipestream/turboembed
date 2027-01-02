---
title: Index and search
summary: A short sentence wins on words alone. What brings another hit to the top?
time: 10 min
needs: task embed, write CreateIndex, write IndexDocuments, write DeleteIndex, write DeleteCollection
---

# Index and search

Which kite wins? **Run** creates an index, adds three documents,
searches and deletes the index. Use a [local workbench](#setting-up).

```turbo run search
query: red kite
fusion: score
text: A red kite circled the hill.
text: The kite was red.
text: A red fox slept.
caption: The second document wins on words alone. The phrase gives the first document enough to pass it.
image: figures/search-scores.webp
```

## Two ways to match

Look for *red* and *kite* separately. Both are in the first two
documents. In the last one there is a fox instead of a kite,
but the fox is red. One matching word is enough to get into
this list.

The blue part of a bar is for the words. Point at the second
row or move down to it with the arrow keys. It gets 0.29136.
The first gets 0.24562 for the same words. Why less?

**BM25** takes account of the length of each chunk. Here each
document makes one chunk, and *The kite was red* is shorter
than *A red kite circled the hill*. It also matters how common
a word is. All three have *red*, so the word gives the fox
very little.

Now look for the **phrase** *red kite*. The words have to come
together, in that order, after the index has processed them.
Try *Red, kites are there.* The comma drops out and *kites*
and *kite* have the same stem. In our three original documents,
only the first document gets an orange
bar. Add its 0.24562 for the words and another 0.24562 for the
phrase. The server adds before it rounds. We see 0.49125.

## Add ranks instead

Choose **Reciprocal rank** and run it again. We have two lists.
The second document comes first on the list for words. The first
document comes second on that list and first on the one for the
phrase.

This time each place is worth 1 divided by (60 plus the place
number), counting from 1. The 60 keeps the first few places
close. A missing place adds nothing.

- The first document gets 1/62 + 1/61, or 0.03252.
- The second gets 1/61, or 0.01639.
- The fox gets 1/63, or 0.01587.

We still have the same winner. But compare the fox with the
second document. Their scores are much closer now. The longest
bar fills the space on each run. Read the numbers before
comparing bars from different runs.

## Show the call

An **index** lets the server look up a word and go straight
to the chunks that have it. On each run the program makes a
fresh one in memory.

1. `ListCollections` checks the new name is free.
   `CreateIndex` uses it for both index and collection. It takes the model identity
   and width for the index from the server's default
   embedding model. This search uses only words and phrases.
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

1. Turn the query round to *kite red*. Who wins now?
2. Add *A red kite flew over the red fox.* What happened to
   the scores of the other three?

See [search over gRPC](../../docs/grpc-search.md) and
[keywords and sparse terms](keywords-and-sparse.md).
