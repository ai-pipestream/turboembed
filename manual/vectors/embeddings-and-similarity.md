---
title: Embeddings and similarity
summary: Which passenger best fits the detective's description?
time: 15 min
needs: task embed
---

# Embeddings and similarity

Detective Fix waits on the quay at Suez. London has sent him a
description of the man who robbed the Bank of England. The steamer
Mongolia is coming in, and Fix must pick one passenger out of the
crowd. Which one fits the description best?

[Start a workbench](../start/first-call.md#start-a-local-workbench).
If a **Model** menu appears, choose `potion-base-8M` to follow the
numbers in this lesson. Click **Run**.

```turbo run nearest
query: A tall, well-dressed gentleman with fine manners and a calm face.
text: Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.
text: Passepartout is a cheerful French servant with tousled brown hair.
text: Sir Francis Cromarty is a brigadier-general on his way back to his brigade.
text: The Reverend Decimus Smith is a clergyman returning to his parish in Bombay.
text: A tax collector is travelling to his post at Goa.
text: The Mongolia is an iron steamer of 2,800 tons.
text: James Strand robbed the Bank of England and was arrested in Edinburgh.
caption: Seven sentences land on a globe, each as far from the description at the top as its vector is from the description's, and the nearest is marked.
image: figures/similarity-globe.webp
```

This page shows the sentences as text until the workbench can run
them. Open the lesson in the workbench to click **Run**.

## Watch the sentences land

The first box holds the description. The second holds seven sentences
written for this lesson about Jules Verne's *Around the World in
Eighty Days*. An **embedding model** turns each sentence into a list
of numbers, called an **embedding** or a **vector**. One score compares
the directions of two vectors, the **cosine similarity**.

The workbench sends all eight sentences to the model in one call and
gets eight vectors back, each a list of 256 numbers. Then it plays what
those numbers say. Use **Pause**, **Back** and **Step** to go through
it one frame at a time. Drag the globe to turn it.

Why a globe? Each of these eight vectors is **normalized**: it has
length 1, which means that the squares of its 256 numbers add up to 1.
So only the direction differs from one sentence to the next, and a
direction is a point on the surface of a ball. Each of the 256 numbers
is one **dimension** of the vector, so the model's ball has 256
dimensions, far more than anyone can draw. The globe is the ball you
can draw.

1. **The description.** The sentence you want to match is called the
   **query**. It is the diamond at the top of the globe.
2. **The circles.** Every point on a circle has the same cosine to the
   query: 0.75, 0.5, 0.25 and, on the widest, 0.
3. **The sentences.** Each one drops onto the globe at its own angle
   from the top. The Fogg sentence lands 41.6° away, just outside the 0.75
   circle: its cosine is 0.748. The Mongolia lands 94.3° away, just
   beyond the widest one.
4. **The ranking.** The dots are numbered, nearest first.

How far a dot is from the top is exact: it is the angle between that
sentence's vector and the query's. Which side of the globe a dot is on
is only a rough summary of the other 255 dimensions, so don't read
anything into the distance between two dots.

Point at a dot to read its sentence, or at a row of the table to find
its dot.

## Read the ranking

The table under the globe lists the sentences, nearest first. With
`potion-base-8M` it reads:

| rank | sentence | cosine | angle |
|---|---|---|---|
| 1 | Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed. | 0.748 | 41.6° |
| 2 | Passepartout is a cheerful French servant with tousled brown hair. | 0.273 | 74.2° |
| 3 | The Reverend Decimus Smith is a clergyman returning to his parish in Bombay. | 0.174 | 80.0° |
| 4 | Sir Francis Cromarty is a brigadier-general on his way back to his brigade. | 0.139 | 82.0° |
| 5 | James Strand robbed the Bank of England and was arrested in Edinburgh. | 0.071 | 85.9° |
| 6 | A tax collector is travelling to his post at Goa. | 0.056 | 86.8° |
| 7 | The Mongolia is an iron steamer of 2,800 tons. | -0.076 | 94.3° |

The cosine and the angle say the same thing twice. Two vectors that
point the same way are 0° apart, and their cosine is 1. At a right
angle, 90°, it is 0. Pointing opposite ways, 180° apart, it is -1.

Mr. Fogg is first at 0.748, far ahead of everyone else. His sentence
and the description share `tall`, `gentleman` and `calm`, and
`perfectly dressed` is close to `well-dressed`.

Passepartout is second at 0.273 without sharing a word that matters.
One word puts him there. `cheerful` says what a man is like, as
`calm` and `fine manners` do. Delete it from his sentence and click
**Run**: he drops to 0.170 and third place, just behind the
clergyman's 0.174. Put the word back before you go on.

The Mongolia is last at -0.076. A small negative cosine doesn't mean
the opposite of the description. Here the two directions are close to a right
angle. A score near zero by itself doesn't tell you whether the
sentences are related.

What if the model returns nothing but zeros? A zero vector has no
direction, so its cosine is undefined. Try replacing one passenger's
sentence with `フォッグ` on the English model. The example tells you
which text to change and leaves the ranking blank. Put the sentence
back before you go on.

Now look at rank 5. In Verne's story James Strand is the robber. His
sentence scores 0.071, because it says what he did and nothing about
how he looks. The description fits Mr. Fogg, and Mr. Fogg is innocent.
Fix trusts the resemblance, follows Fogg around the world and arrests
him in Liverpool, days after the police in Edinburgh have caught
Strand.

A cosine measures how much two texts resemble each other. It can't
tell you that they are about the same person, or that either is true.

To see the same sentences answer another question, replace the
description with `Who robbed the Bank of England?` and click **Run**.
James Strand is first at 0.697 and Mr. Fogg last at 0.033. What you get
back depends on what you ask for.

## Add up one cosine

Where does 0.748 come from? From one sum. Click **Run** to watch it.

```turbo run cosine
text: A tall, well-dressed gentleman with fine manners and a calm face.
text: Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.
caption: Two sentences as two strips of 256 bars and the product of the two numbers in every dimension, put in order of size on the last frame, with the total climbing to their cosine of 0.748.
image: figures/similarity-sum.webp
```

Each strip is one sentence: 256 bars for its 256 numbers, one bar for
each dimension, up for a positive number and down for a negative one.
The third strip shows the **products**: in each dimension, the first
sentence's number times the second's. A product is positive where the
two numbers have the same sign, both up or both down, and negative
where they don't. The line at the bottom adds the products from left to
right. If the figure opens on its last frame, press **Back** once to
see the dimensions in their own order.

Here 187 products are positive and add up to 0.778. The other 69 are
negative and take away 0.029. What is left is the cosine, 0.748: it is
the sum of the 256 products, and nothing else. (The page shows three
decimals, so two rounded numbers can differ from their rounded sum by
0.001, as these do.)

That works because both vectors are normalized: the squares of each
one's 256 numbers add up to 1. To see it, put the description on both
lines and click **Run**. Every product is now a number times itself, so
none is negative, and they add up to 1.000. Then click **The lesson's own**
above the box and **Run** again to get the two sentences back. The
rest of this section uses their numbers.

The table under the strips shows the sum in eight parts:

| dimensions | adds | total so far |
|---|---|---|
| 1 to 32 | 0.355 | 0.355 |
| 33 to 64 | 0.118 | 0.472 |
| 65 to 96 | 0.079 | 0.551 |
| 97 to 128 | 0.058 | 0.609 |
| 129 to 160 | 0.050 | 0.659 |
| 161 to 192 | 0.055 | 0.714 |
| 193 to 224 | 0.024 | 0.738 |
| 225 to 256 | 0.010 | 0.748 |

Each row is rounded on its own, which is why the eight numbers in the
middle column add up to 0.749 and the total reads 0.748. The first 32
dimensions add 0.355, almost half of the total, and the last 32 add
0.010. With the dimensions in their own order, the bars get shorter
from left to right too. That comes from how this model was made:
**principal component analysis** (PCA) put its dimensions in order of
how much they vary across the vocabulary, the most first
([Static models](../../docs/static.md) has the details).

The last frame puts the products in order of size, and the second
table under the strips lists the largest of them. The largest is in
dimension 13, where 0.247 times 0.236 is 0.058. The 14 largest products
together make half of the cosine, and the other half is spread over the
remaining 242 dimensions. No single dimension means `gentleman`: what
two sentences share is spread over many of them. Point at a bar to read
its dimension. From the keyboard, press Tab until the strips are
outlined, then use the arrow keys.

Now replace the second sentence with `The Mongolia is an iron steamer
of 2,800 tons.` and click **Run**. This time 126 products are positive
and add 0.296, and 130 are negative and take away 0.372. They almost
cancel, and -0.076 is left. The two sentences agree in about as many
dimensions as they disagree. That doesn't prove they have nothing to do
with each other. Strand, the man who really robbed the bank, scored only
0.071.

In the library the sum is one line.

```rust source=analysis/core/src/math.rs item=dot_f64
/// The dot product of two vectors of one length, summed in `f64`
/// in index order. Zips to the shorter slice, as the callers'
/// hand-written loops did.
pub fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum()
}
```

The sum of products is called the **dot product**. For normalized
vectors the dot product and the cosine are the same number. That is why
many vector databases normalize the vectors they store: a cosine is
then only a dot product, with no lengths to divide by.

## Test what the model notices

A score is only useful if you know what moves it. This example
compares one sentence with four others: the same event in other words,
a denial, the same words in another order, and
a sentence about something else. Predict the order of the four scores,
then click **Run**.

```turbo run embed
text: The steamer reached the port at dawn.
text: The ship arrived in the harbour at sunrise.
text: The steamer did not reach the port at dawn.
text: At dawn the port reached the steamer.
text: The judge fined them three hundred pounds.
image: figures/similarity-matrix.png
caption: The cosine between every pair of five sentences, with the first row comparing the first sentence with the other four.
```

With `potion-base-8M` the first row reads 1.000, 0.565, 0.931, 1.000
and -0.091.

- **Other words, 0.565.** The second sentence shares only `the` and
  `at` with the first, and still scores well. The model has learned
  which words are used alike: on their own, `port` and `harbour` score
  0.567, and `dawn` and `sunrise` 0.450.
- **With `not`, 0.931.** The third sentence says the opposite of the
  first and is almost as close to it as a copy would be. Look at
  what changed. `reached` became `did not reach`. Compare `did reach` with
  `did not reach` and you get 0.992, so *not* itself does next to nothing.
  A high cosine doesn't mean the sentences agree.
- **Another order, 1.000.** A port can't reach a steamer, but the
  fourth sentence has exactly the words of the first, and this model
  gives it the same vector. `potion-base-8M` looks up a row of
  numbers for each
  [subword](../text/tokens-sentences-subwords.md#subwords-what-the-model-reads),
  averages the rows and normalizes the result, so the order of the
  words makes no difference.
- **Something else, -0.091.** The judge has nothing to do with the
  steamer, and lands near a right angle as the Mongolia did above.

**Transformer** models read a whole sentence at once. They can tell
one word order from another, and they do see the `not`, although many
of them still give a negated sentence a high score. They also take
longer to run. Whichever model made the vectors, the cosine between two
of them is added up the same way.

## Optional: match across languages

Does a description in French find a sentence in English? That depends
on the model. `potion-base-8M` learned English only.
`potion-multilingual-128M` learned over a hundred languages. It tends
to put a sentence nearer to its translations than to sentences about
something else, though not as near as two sentences in one language.

To add it, stop the local server. From the repository root, make its
bundle. The model has an MIT licence, and the download is about
530 MB.

```sh
cargo run --release -p turbo-bundle -- make \
    minishlab/potion-multilingual-128M upstream/potion-multilingual-128M \
    bundles/potion-multilingual-128M
```

If you started your server with `--learn`, you don't have
the folder `bundles/potion-base-8M` yet.
[Make it first](../start/first-call.md#start-a-local-workbench). Then
start the server again with both models.

```sh
cargo run --release -p turbo-kserve -- --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2 \
    --model bundle=bundles/potion-multilingual-128M,device=cpu,sessions=2 \
    --workbench-listen 127.0.0.1:8080
```

Wait for `turbo-kserve: ready`, reload this page and click **Run**.
The query is Verne's own wording of the description, from chapter 3 of
[the French original](https://www.gutenberg.org/ebooks/800). The seven sentences
are the English ones from the top of the page.

```turbo run nearest
model: potion-multilingual-128M
query: un gentleman bien mis, de bonnes manières, l’air distingué
text: Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.
text: Passepartout is a cheerful French servant with tousled brown hair.
text: Sir Francis Cromarty is a brigadier-general on his way back to his brigade.
text: The Reverend Decimus Smith is a clergyman returning to his parish in Bombay.
text: A tax collector is travelling to his post at Goa.
text: The Mongolia is an iron steamer of 2,800 tons.
text: James Strand robbed the Bank of England and was arrested in Edinburgh.
caption: Verne's French description of the robber ranks the same seven English sentences, and Mr. Fogg is nearest again.
image: figures/similarity-languages.webp
```

Mr. Fogg is first again, at 0.483, with Sir Francis Cromarty next at
0.253. The French words find the English sentence they describe.

The same works from other languages. Here is the description in five of
them, in our own translation. Replace the query with one and click
**Run**. The last column is the cosine of whichever sentence came
second:

| Language | Query | Mr. Fogg | Second place |
|---|---|---|---|
| German | Ein gut gekleideter Herr mit guten Manieren und vornehmer Haltung. | 0.238 | 0.119 |
| Spanish | Un caballero bien vestido, de buenos modales y aire distinguido. | 0.234 | 0.219 |
| Japanese | 身なりがよく、礼儀正しく、気品のある紳士。 | 0.326 | 0.161 |
| Chinese | 一位衣着考究、举止文雅、气度不凡的绅士。 | 0.182 | 0.108 |
| Russian | Хорошо одетый джентльмен с прекрасными манерами и благородной осанкой. | 0.175 | 0.083 |

Mr. Fogg is nearest every time, in Spanish only just. Scores across
languages run lower than scores within one: with this model the
English description from the top of the page gives Mr. Fogg 0.851. So
compare ranks within one run, and not scores from one language to
another.

Now go back to the first example on this page. Paste Verne's French
description as its query, choose `potion-base-8M` and click **Run**.
Passepartout is first at 0.238 and Mr. Fogg second at 0.149. The
English model can split the French words into subwords. That doesn't
mean it learned to put a French description near the English sentence
that matches it.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example nearest -- \
    --model potion-base-8M \
    --query 'A tall, well-dressed gentleman with fine manners and a calm face.' \
    --text 'Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.' \
    --text 'Passepartout is a cheerful French servant with tousled brown hair.' \
    --text 'Sir Francis Cromarty is a brigadier-general on his way back to his brigade.' \
    --text 'The Reverend Decimus Smith is a clergyman returning to his parish in Bombay.' \
    --text 'A tax collector is travelling to his post at Goa.' \
    --text 'The Mongolia is an iron steamer of 2,800 tons.' \
    --text 'James Strand robbed the Bank of England and was arrested in Edinburgh.'
```

The [nearest program](../examples/nearest.rs) makes the same call as
the page and sorts the answers.

```text
potion-base-8M: 1 query and 7 texts, vectors of 256 numbers

rank  cosine  angle  text
   1   0.748   41.6  Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.
   2   0.273   74.2  Passepartout is a cheerful French servant with tousled brown hair.
   3   0.174   80.0  The Reverend Decimus Smith is a clergyman returning to his parish in Bombay.
   4   0.139   82.0  Sir Francis Cromarty is a brigadier-general on his way back to his brigade.
   5   0.071   85.9  James Strand robbed the Bank of England and was arrested in Edinburgh.
   6   0.056   86.8  A tax collector is travelling to his post at Goa.
   7  -0.076   94.3  The Mongolia is an iron steamer of 2,800 tons.
```

The [cosine program](../examples/cosine.rs) adds up one cosine in the
same eight parts.

```sh
cargo run -p turbo-manual-examples --example cosine -- \
    --model potion-base-8M \
    --text 'A tall, well-dressed gentleman with fine manners and a calm face.' \
    --text 'Mr. Fogg is a tall, handsome gentleman, always calm and perfectly dressed.'
```

```text
potion-base-8M: 2 vectors of 256 numbers

dimensions    adds   total
     1- 32   0.355   0.355
    33- 64   0.118   0.472
    65- 96   0.079   0.551
    97-128   0.058   0.609
   129-160   0.050   0.659
   161-192   0.055   0.714
   193-224   0.024   0.738
   225-256   0.010   0.748

187 products are positive and add 0.778
69 products are negative and add -0.029
the 14 largest products add up to half of the cosine
cosine 0.748, an angle of 41.6 degrees
```

To ask the model about itself, install `grpcurl` and call
`ModelMetadata`.

```proto source=server/proto/open_inference_grpc.proto item=GRPCInferenceService.ModelMetadata
rpc ModelMetadata(ModelMetadataRequest) returns (ModelMetadataResponse) {}
```

```sh
grpcurl -plaintext -d '{"name": "potion-base-8M"}' \
    127.0.0.1:8081 inference.GRPCInferenceService/ModelMetadata
```

Among the properties in the answer, with other lines between them,
are the three facts this lesson used:

```text
"model_info.dim": "256",
"model_info.normalize": "NORMALIZE_L2",
"model_info.pooling": "POOLING_MEAN",
```

`dim` is the number of dimensions, 256. `NORMALIZE_L2` scales
each nonzero vector to length 1, which is why the sum of products is
already the cosine. `POOLING_MEAN` says a sentence's vector is an
average, called **mean pooling**. Word order made no difference here
because this model looks up the same vector for a subword wherever
it appears. Other models can use the surrounding words before taking
the average.

## Where TurboEmbed uses the cosine

- **Semantic search.** Your query is embedded, and the stored passages
  of your documents are ranked by their cosine to it, as the first
  example ranked seven sentences.
  [Hybrid search and index lifecycle over gRPC](../../docs/grpc-search.md)
  describes the index and its calls.
- **Few-shot classification.** [Centroids](centroids.md), the next
  lesson, averages a few example sentences into one vector per label
  and gives a new sentence the label of the nearest.
- **Semantic chunking.** The library's `DriftBoundaries` step scores
  each gap between two sentences by how far the sentence vectors on
  either side of it drift apart, so that a long document can be split
  into chunks where the subject changes
  ([Integrating turboembed](../../docs/integration.md#the-pipeline)).

## Where to go next

- Describe someone you know in one sentence and write five sentences
  about other people. Predict the ranking before you click **Run**.
- Take two sentences from your own documents that say the same thing
  in different words. What is their cosine? Add `not` to one of them
  and run it again.
- In the sum, compare a sentence with a much longer one on the same
  subject. Are the largest products still in the same dimensions?
- [Embeddings: the core library and its backends](../../docs/embeddings.md).
- [Explore the inputs and outputs of ModelInfer](../../docs/kserve.md).
- [The potion models](../../docs/static.md#the-potion-models).
