---
title: Centroids
summary: Label a sentence by the examples it comes closest to.
time: 20 min
needs: task embed
---

# Centroids

Phileas Fogg went around the world by steamer and by train, and paid
for every mile out of a carpet bag full of banknotes. Show a program
four sentences about the sea, four about the railway and four about
money. Can it tell which of the three a new sentence is about?

[Start a workbench](../start/first-call.md#start-a-local-workbench).
If a **Model** menu appears,
choose `potion-base-8M` to follow the numbers in this lesson. Click
**Run**.

```turbo run centroids
example: sea: The steamer Mongolia crossed the Red Sea to Aden.
example: sea: A typhoon tossed the little pilot boat on the China Sea.
example: sea: The Rangoon dropped anchor in Hong Kong harbour.
example: sea: The sails filled and the schooner flew before the wind.
example: rail: The train left Bombay station at eight in the evening.
example: rail: The railway ended in the jungle, fifty miles short of Allahabad.
example: rail: A herd of buffalo stopped the train for three hours.
example: rail: The locomotive crossed the trembling bridge at full speed.
example: money: Phileas Fogg bet twenty thousand pounds at the Reform Club.
example: money: A thief had stolen fifty-five thousand pounds from the Bank of England.
example: money: The reward for catching the robber was two thousand pounds.
example: money: He packed the banknotes into a carpet bag.
text: Waves broke over the deck all night.
text: The train was attacked near Fort Kearney.
text: He won the wager with only seconds to spare.
text: Fogg bought the ship for sixty thousand dollars.
text: A sledge with sails carried them across the snow to Omaha.
text: They rode the elephant Kiouni through the forest.
caption: Twelve example sentences average into three centroids on a globe, and six new sentences land in the region of the centroid each is nearest.
image: figures/centroids-globe.webp
```

This page shows the sentences as text and a picture of the last frame
until the workbench can run them. Open the lesson in the workbench to
click **Run**.

## Watch the averages form

An **embedding model** turns a sentence into a list of numbers,
called a **vector**, and sentences
that say similar things get vectors that point in similar directions. A
**centroid** is the average of several vectors: one point that stands
for the whole group. A new sentence gets the label of the centroid its
vector points closest to. This is **few-shot classification**: a few
examples per label, and no training.

The examples above retell Jules Verne's *Around the
World in Eighty Days*, each as a label, a colon and a sentence. The six
sentences under them have no label yet.

The workbench sends all eighteen sentences to the model in one call,
gets eighteen vectors back, and plays what it does with them. Use
**Pause**, **Back** and **Step** to go through it one frame at a time.
Drag the globe to turn it.

A vector of zeros has no direction. If you get one, the page
and the program tell you which example or new sentence to change.
Try replacing it, or choose a model that knows its words.

Why a globe? The page **normalizes** every vector: it scales each one
to length 1 and leaves its direction as it was. A direction is a point
on the surface of a ball, so that is where every sentence is. The
model's ball has 256 dimensions. Three centroids always fit in a space
of three, so the globe shows that space and leaves out the other 253
dimensions.

1. **The examples.** Twelve dots, coloured by label. Dots of one colour
   sit on the same side of the globe, loosely.
2. **The average.** Lines run from the four sea dots to their average.
   It lands inside the globe, 0.674 of the way from the centre to the
   surface.
3. **The centroid.** The average is normalized too, which moves it
   straight out to the surface. That diamond is the sea centroid. Rail
   and money follow.
4. **The regions.** Every point of the globe takes the colour of the
   centroid nearest to it. A new sentence lands in one of the three
   regions, whatever it says.
5. **The new sentences.** Each one drops onto the globe and takes the
   colour of the region it lands in. One stays grey.

The regions are exact: a dot sits in the region of the centroid its
full vector is nearest. Distances between dots are not. Two dots that
touch on the globe can still differ in the other 253 dimensions.

Point at a dot to read its sentence, or at a row of the table to find
its dot.

## Read the scores

The first table under the globe has a row for each new sentence.
An exact tie goes to the first of the tied labels in the examples.
Even when the table shows **no label**, the probability belongs to
the nearest label. The threshold decides whether to use it.

With
`potion-base-8M` it reads:

| New sentence | sea | rail | money | label | probability |
|---|---|---|---|---|---|
| Waves broke over the deck all night. | 0.320 | 0.197 | 0.036 | sea | 0.739 |
| The train was attacked near Fort Kearney. | 0.134 | 0.321 | 0.098 | rail | 0.792 |
| He won the wager with only seconds to spare. | 0.038 | 0.112 | 0.238 | money | 0.705 |
| Fogg bought the ship for sixty thousand dollars. | 0.200 | 0.146 | 0.451 | money | 0.886 |
| A sledge with sails carried them across the snow to Omaha. | 0.368 | 0.170 | 0.147 | sea | 0.801 |
| They rode the elephant Kiouni through the forest. | 0.116 | 0.136 | 0.012 | no label | 0.474 |

The sea, rail and money columns are the **cosine similarity** of the
sentence and each centroid: 1 when the two vectors point the same way,
0 when they are at right angles.
[Embeddings and similarity](embeddings-and-similarity.md) shows how one
cosine is added up from the 256 numbers of two vectors. The label is
the column with the highest cosine, and
[the probability](#set-the-temperature-and-the-threshold) says how far
ahead of the others it is.

Read the first row. `Waves broke over the deck all night.` shares no
word with the sea examples except `the`, and still scores 0.320 for
sea against 0.036 for money. The model has learned that waves and decks
belong with ships.

The fourth row mentions a ship, and sea is its second choice at 0.200.
Money wins with 0.451, the highest cosine in the table: sixty thousand
dollars is close to the thousands of pounds in the money examples.

The fifth row is wrong. Verne's sledge had sails, but it crossed the
snow from Fort Kearney to Omaha, nowhere near the sea. The label is sea
because the word `sails` appears in a sea example and nothing in the
examples says a sail can work on land. A centroid knows its examples
and nothing else. Replace `with sails` by `with runners` and click
**Run**: the row changes to rail, at 0.250.

The last row has no label. Its best cosine is 0.136, for rail, hardly
ahead of sea at 0.116. Even the example it is closest to, the herd of
buffalo that stopped the train, has a cosine of only 0.135 with it. A
ride on an elephant is none of the three subjects, and
[the threshold](#set-the-temperature-and-the-threshold) is the rule
that says so.

## See why the average is shorter

Every example has length 1, yet the sea average has length 0.674.
Vectors that point in different directions partly cancel when you
average them. To see it, here are four points on a circle, spread so
that their average is as short as the sea examples' average. Drag a
point.

```turbo figure centroid-circle
angle: 10
angle: 60
angle: 90
angle: 145
caption: Four points on a circle, their average inside it, and the centroid where a line from the centre through the average meets the circle.
image: figures/centroid-circle.webp
```

Click **Close together**. The points agree, so the average has length
0.981 and almost reaches the circle. Click **All the way round**. The
points cancel exactly: the average is the centre, with length 0 and no
direction, so there is no centroid. The library refuses that case with
`embedding centroid has zero norm and cannot be L2-normalized`.

How short the average gets depends only on how much the vectors agree.
For `n` vectors of length 1 whose cosines to each other average `c`,
the average's length is the square root of `(1 + (n - 1) × c) / n`.
The second table under the globe shows it for each label:

| centroid | examples | pairwise cosine | length |
|---|---|---|---|
| sea | 4 | 0.273 | 0.674 |
| rail | 4 | 0.297 | 0.687 |
| money | 4 | 0.347 | 0.714 |

The four sea examples make six pairs, and the six cosines average
0.273. So `(1 + 3 × 0.273) / 4` is 0.455, and its square root is 0.674.
Four identical sentences would give 1. Four sentences at right angles
to each other would give 0.5. The length tells you how tightly a
label's examples agree: the money examples agree most and the sea
examples least.

The length says how tight a group is, not what it is about, so it
shouldn't decide a label. That's why the average is normalized: it
becomes a point on the ball like any sentence, and you compare it with
a sentence the same way you compare two sentences. A sentence's cosine
to a centroid is then its average cosine to the examples, divided by
that length. The sentence about the ship Fogg bought averages 0.322
with the four money examples, and 0.322 / 0.714 = 0.451, its cosine in
the first table.

In the library the average is one function, and `CentroidNorm::L2`
asks for it to be normalized.

```rust source=analysis/embed/src/centroids/mod.rs item=centroid
pub fn centroid<V: AsRef<[f32]>>(vectors: &[V], norm: CentroidNorm) -> Result<Option<Vec<f32>>, String> {
```

## Set the temperature and the threshold

The **probability** column comes from a **softmax**, the usual way to
turn scores into probabilities that add up to 1. Each cosine is divided
by a number called the **temperature**, the constant e is raised to
that power, and each result is divided by the sum of all three. For the
waves sentence at temperature 0.1, e to the power 3.20 is 24.5, e to
the 1.97 is 7.2 and e to the 0.36 is 1.4. They add up to 33.1, so the
probability of sea is 24.5 / 33.1, or 0.74. The table shows 0.739
because the page starts from cosines with all their digits.

Move the **Temperature** slider. At 0.01 the waves sentence's
probability for sea is 1.000. At 1 it is 0.379, barely more than a
third. The labels never change, because the temperature only decides
how far apart the probabilities are, never which centroid is nearest.
The 0.1 is this lesson's choice: the library scores with the
temperature you give it.

```rust source=analysis/embed/src/centroids/scoring.rs item=LabelCentroids::score_single_label
/// Scores `vector` across all labels using temperature-scaled softmax over
/// the `f64` dot products, writing the normalized probabilities to `probs`
/// and returning the winning `(Tag, probability)`.
pub fn score_single_label(&self, vector: &[f32], probs: &mut [f64]) -> Result<(Tag, f64), String> {
```

Don't read a probability as the chance that the label is right. The
sledge has 0.801 for sea, and it is wrong. Before 0.80 can mean right
eight times out of ten, the temperature has to be **calibrated** on
sentences whose labels you know
([Calibrated confidence](../../docs/calibration.md)), and this one
isn't.

Probabilities that add up to 1 can't say "none of these" either. The
elephant's 0.474 for rail looks like a weak vote for rail. It is really
three low cosines with little to choose between them. A **threshold**
can say it: when the best cosine is below the threshold, the sentence
gets no label. The page starts the threshold at 0.15. Move the
**Threshold** slider to 0.25 and the wager sentence, at 0.238, loses
its label too.

The threshold is your rule, applied after the scores come back. To
choose it, score sentences you know belong to none of your labels and
put the threshold above their best cosines. Put it too high and
sentences that do belong lose their labels, as the wager did.

## Find the groups without labels

The examples above came with labels. What if you only have sentences?

**K-means** groups vectors that have no labels. That is called
**clustering**. Each group is a **cluster**, and k is the number of
clusters, which you choose. K-means takes k of the sentences as its
first centroids, then repeats two steps: assign every sentence to its
nearest centroid, then move each centroid to the average of its
sentences. One round of both steps is an **iteration**, and the run
stops when an iteration changes nothing. TurboEmbed keeps every
centroid at length 1 and measures by cosine, which is called
**spherical k-means**.

Here are 24 sentences from the same journey with their labels taken
away. Click **Run**.

```turbo run kmeans
k: 3
seed: 4
restarts: 50
text: The steamer Mongolia crossed the Red Sea to Aden.
text: A typhoon tossed the little pilot boat on the China Sea.
text: The Rangoon dropped anchor in Hong Kong harbour.
text: The sails filled and the schooner flew before the wind.
text: Waves broke over the deck all night.
text: The General Grant steamed across the Pacific Ocean.
text: The crew burned the masts and cabins to keep up steam.
text: Fog hid the coast as the ship neared the harbour.
text: The train left Bombay station at eight in the evening.
text: The railway ended in the jungle, fifty miles short of Allahabad.
text: A herd of buffalo stopped the train for three hours.
text: The locomotive crossed the trembling bridge at full speed.
text: The train was attacked near Fort Kearney.
text: The engine pulled its carriages across the plains of Nebraska.
text: He hired a special train from Liverpool to London.
text: Snow lay deep on the tracks through the Rocky Mountains.
text: Phileas Fogg bet twenty thousand pounds at the Reform Club.
text: A thief had stolen fifty-five thousand pounds from the Bank of England.
text: The reward for catching the robber was two thousand pounds.
text: He packed the banknotes into a carpet bag.
text: He won the wager with only seconds to spare.
text: The whist players staked their money against him.
text: The journey had cost him nineteen thousand pounds.
text: The judge set bail at a thousand pounds each.
caption: Twenty-four sentences without labels settle into three clusters as three centroids move to the average of the sentences nearest them.
image: figures/centroids-kmeans.webp
```

The **seed** is a whole number that decides which sentences the run
starts from. The first is drawn at random, and each next one is
likelier the farther it lies from those already picked, which is called
**k-means++**. The same seed always gives the same run. Seed 4 starts on
the train leaving Bombay, the Rangoon dropping anchor and the crew
burning the masts: one train and two ships, with no centroid for money.

Watch the run repair that. Iteration 1 assigns 12, 8 and 4 sentences to
the three centroids. The centroid that started on the Rangoon collects
the money sentences, and each iteration pulls it further from the sea.
In iteration 7 the Rangoon sentence itself is the last to leave it for
the ships. Iteration 8 changes nothing, so the run stops with clusters
of 9, 7 and 8 sentences.

The table under the globe lists each cluster. The names `cell_0`,
`cell_1` and `cell_2` are only numbers, and they say `cell` because
the region nearest to one centroid is called its **Voronoi cell**. You
have to read the sentences to see that `cell_0` is the trains, `cell_1`
the money and `cell_2` the ships. One sentence is in the wrong place
for a reader: `He packed the banknotes into a carpet bag.` sits with the
trains at a cosine of 0.332, the lowest in the table.

The run ends with a **mean cosine** of 0.584. That is the average, over
all 24 sentences, of the cosine between a sentence and its own
centroid. It would be 1 if every sentence sat exactly on its centroid,
so a higher figure means tighter clusters.

Now click **Compare seeds 1 to 50**. Each bar is a whole run from
another seed, and its height is that run's mean cosine. Only seed 46
reaches the best figure, 0.588. Click its bar: the clusters are 8, 8
and 8, the three subjects exactly, with the banknotes among the money.
Seed 42 is the lowest at 0.495, and its clusters mix the three
subjects.

K-means only improves on where it starts, so a poor start can end in a
poor answer. Run several seeds and keep the one with the highest mean
cosine.

Set **Clusters** to 4, click **Play** and compare the seeds again. Then
do the same with 2. The best mean cosine over the 50 seeds is 0.513
for two clusters, 0.588 for three and 0.625 for four. The best score rose
each time here. It can also stay put or fall. Each seed gives one
start and the trainer stops after at most 25 iterations. If every
sentence is the same, one cluster already scores 1. So the mean
cosine can't choose k for you. Compare runs that have the same k,
and read the sentences to decide whether a split means something.

The page does these sums in your browser, step for step as the
library's trainer does them: the same seed gives the same picks and
the same clusters.

```rust source=analysis/embed/src/voronoi.rs item=train_voronoi_centroids
pub fn train_voronoi_centroids(
    model: ModelRef,
    dim: usize,
    samples: &[f32],
    opts: &VoronoiOptions,
) -> Result<VoronoiCentroids, String> {
```

## Optional: label sentences in other languages

Do English examples work for a French sentence? That depends on the
model. `potion-base-8M` learned English only. `potion-multilingual-128M`
learned over a hundred languages, and tends to put a sentence near its
translations.

To add it, stop the local server. From the repository root, make its
bundle. The model has an MIT licence, and the download is about
530 MB.

```sh
cargo run --release -p turbo-bundle -- make \
    minishlab/potion-multilingual-128M upstream/potion-multilingual-128M \
    bundles/potion-multilingual-128M
```

Start the server again with both models.

```sh
cargo run --release -p turbo-kserve -- --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2 \
    --model bundle=bundles/potion-multilingual-128M,device=cpu,sessions=2 \
    --workbench-listen 127.0.0.1:8080
```

Wait for `turbo-kserve: ready`, reload this page and click **Run**.
The examples are the same twelve English sentences. The first two new
sentences are Verne's own, from chapter 3 of
[the French original](https://www.gutenberg.org/ebooks/800): Fogg's wager, and
`Le train de Douvres part à huit heures quarante-cinq.` The others were
written for this lesson, in German, Spanish, Japanese, Chinese,
Portuguese and Russian.

```turbo run centroids
model: potion-multilingual-128M
example: sea: The steamer Mongolia crossed the Red Sea to Aden.
example: sea: A typhoon tossed the little pilot boat on the China Sea.
example: sea: The Rangoon dropped anchor in Hong Kong harbour.
example: sea: The sails filled and the schooner flew before the wind.
example: rail: The train left Bombay station at eight in the evening.
example: rail: The railway ended in the jungle, fifty miles short of Allahabad.
example: rail: A herd of buffalo stopped the train for three hours.
example: rail: The locomotive crossed the trembling bridge at full speed.
example: money: Phileas Fogg bet twenty thousand pounds at the Reform Club.
example: money: A thief had stolen fifty-five thousand pounds from the Bank of England.
example: money: The reward for catching the robber was two thousand pounds.
example: money: He packed the banknotes into a carpet bag.
text: Je parie vingt mille livres contre qui voudra que je ferai le tour de la terre en quatre-vingts jours ou moins, soit dix-neuf cent vingt heures ou cent quinze mille deux cents minutes.
text: Le train de Douvres part à huit heures quarante-cinq.
text: Der Dampfer Mongolia fuhr durch das Rote Meer nach Aden.
text: El tren salió de Bombay a las ocho de la tarde.
text: 列車は夜八時にボンベイを出発した。
text: 小船在中国海上遇到了台风。
text: Um ladrão roubou cinquenta e cinco mil libras do Banco de Inglaterra.
text: Они ехали на слоне Киуни через лес.
caption: The same twelve English examples label eight sentences in seven other languages.
image: figures/centroids-languages.webp
```

| New sentence | sea | rail | money | label | probability |
|---|---|---|---|---|---|
| Je parie vingt mille livres ... | 0.129 | 0.246 | 0.431 | money | 0.828 |
| Le train de Douvres part à huit heures quarante-cinq. | 0.159 | 0.548 | 0.293 | rail | 0.910 |
| Der Dampfer Mongolia fuhr durch das Rote Meer nach Aden. | 0.236 | 0.056 | -0.080 | sea | 0.828 |
| El tren salió de Bombay a las ocho de la tarde. | 0.170 | 0.563 | 0.151 | rail | 0.965 |
| 列車は夜八時にボンベイを出発した。 | 0.240 | 0.518 | 0.209 | rail | 0.903 |
| 小船在中国海上遇到了台风。 | 0.465 | 0.077 | 0.056 | sea | 0.964 |
| Um ladrão roubou cinquenta e cinco mil libras do Banco de Inglaterra. | 0.100 | 0.239 | 0.589 | money | 0.963 |
| Они ехали на слоне Киуни через лес. | 0.038 | 0.125 | 0.090 | no label | 0.471 |

Fogg's wager lands on money without one English word in it. The
Japanese train scores 0.518 for rail and the Chinese typhoon 0.465 for
sea, both higher than any cosine in the first table. The Russian
sentence is the elephant again, and it stays below the threshold in
Russian too.

Now go back to the first example on this page. Replace its six new
sentences with the wager, choose `potion-base-8M` and click **Run**.
Its cosines are 0.006, -0.030 and -0.007. To a model that learned
English only, the French sentence points nowhere in particular.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root.

```sh
cargo run -p turbo-manual-examples --example centroids -- \
    --model potion-base-8M \
    --example 'sea: The steamer Mongolia crossed the Red Sea to Aden.' \
    --example 'sea: A typhoon tossed the little pilot boat on the China Sea.' \
    --example 'sea: The Rangoon dropped anchor in Hong Kong harbour.' \
    --example 'sea: The sails filled and the schooner flew before the wind.' \
    --example 'rail: The train left Bombay station at eight in the evening.' \
    --example 'rail: The railway ended in the jungle, fifty miles short of Allahabad.' \
    --example 'rail: A herd of buffalo stopped the train for three hours.' \
    --example 'rail: The locomotive crossed the trembling bridge at full speed.' \
    --example 'money: Phileas Fogg bet twenty thousand pounds at the Reform Club.' \
    --example 'money: A thief had stolen fifty-five thousand pounds from the Bank of England.' \
    --example 'money: The reward for catching the robber was two thousand pounds.' \
    --example 'money: He packed the banknotes into a carpet bag.' \
    --text 'Waves broke over the deck all night.' \
    --text 'The train was attacked near Fort Kearney.' \
    --text 'He won the wager with only seconds to spare.' \
    --text 'Fogg bought the ship for sixty thousand dollars.' \
    --text 'A sledge with sails carried them across the snow to Omaha.' \
    --text 'They rode the elephant Kiouni through the forest.'
```

The [centroids program](../examples/centroids.rs) makes the same call
as the page and does the sums in plain Rust you can copy: `mean`,
`centroid` and `winner` are a few lines each.

```text
potion-base-8M: 12 examples under 3 labels, 6 texts, vectors of 256 numbers

label  examples  length
sea           4   0.674
rail          4   0.687
money         4   0.714

  sea   rail  money  probability  label  text
0.320  0.197  0.036        0.739  sea    Waves broke over the deck all night.
0.134  0.321  0.098        0.792  rail   The train was attacked near Fort Kearney.
0.038  0.112  0.238        0.705  money  He won the wager with only seconds to spare.
0.200  0.146  0.451        0.886  money  Fogg bought the ship for sixty thousand dollars.
0.368  0.170  0.147        0.801  sea    A sledge with sails carried them across the snow to Omaha.
0.116  0.136  0.012        0.474  rail   They rode the elephant Kiouni through the forest.
```

The program prints the nearest label for every text, so the elephant
reads `rail` here. It applies no threshold: that rule is yours to add.

The [k-means program](../examples/kmeans.rs) trains with the library's
`train_voronoi_centroids`. To get its command with all 24 sentences,
expand **Show the call** under the k-means example and copy the
command under **The same call in Rust**. Its output lists each sentence
with its cluster and ends with these two lines:

```text
clusters of 9, 7 and 8 texts, mean cosine 0.584
seeds 1 to 50: the best mean cosine is 0.588, first at seed 46, reached by 1 seed
```

## Optional: train centroids on the server

A server can train the centroids and keep them. `TrainVoronoiCentroids`
runs the same k-means and stores the result under an id.
`ListVoronoiCentroids` lists what is stored.

```proto source=server/proto/turbo_vocabulary.proto item=TurboVocabularyService.TrainVoronoiCentroids
rpc TrainVoronoiCentroids(stream TrainVoronoiCentroidsRequest) returns (VoronoiCentroidArtifactDescriptor) {}
```

The call writes to the server's store, so the server refuses it unless
it was started with `--admin` and `--vocabulary-dir PATH`. The caller
sends a stream: first a header that names the model, the number of
dimensions, the number of centroids and the seed, then the vectors
themselves in batches. For the 24 sentences above with seed 4, the
header is:

```json
{"header": {"model_id": "potion-base-8M", "dim": 256, "num_centroids": 3, "seed": 4,
            "tag_set_name": "cells", "temperature": 0.1}}
```

The answer describes what was stored. With `grpcurl` it reads:

```json
{
  "artifactId": "vcent-3692562fc61bb69d8639994f",
  "modelId": "potion-base-8M",
  "dim": 256,
  "numCentroids": 3,
  "sampleCount": "24",
  "meanCosine": 0.5835001746069015,
  "byteSize": "3162",
  "sha256": "97c8716d23b3da2eab69355ec389a46f28143217c2422c875f1c310ae51ae5cd",
  "clusterCounts": [
    "9",
    "7",
    "8"
  ]
}
```

`clusterCounts` and `meanCosine` are the clusters of 9, 7 and 8 and the
0.584 you watched the page reach. `byteSize` is small because a set of
centroids is small: three vectors of 256 four-byte numbers are 3,072
bytes, and the rest is a short header.
[The vocabulary store over gRPC](../../docs/grpc-vocabulary.md) lists
the other calls of this service.

## Where TurboEmbed uses centroids

- **Few-shot classification.** `LabelCentroids` is the first example on
  this page as a library type: example sentences averaged into one
  centroid per label, then scored with a temperature.
  [Sentiment](../../docs/sentiment.md) describes it under "Embedding
  classifier heads and label centroids".
- **Semantic chunking.** `CohesiveChunker` splits a document so that
  the sentences of a chunk stay close to their centroid. It adds a cost
  to each chunk. Before rounding, it is the weight you choose times
  the number of sentences with vectors times `1 - length`, where
  `length` is that of their average, as in the circle above. It is an
  option, and the default chunker doesn't use it. The sums are in
  [cohesion.rs](../../analysis/chunker/src/cohesion.rs).
- **Vector search.** An index of millions of vectors can be stored by
  cluster. A search then compares the query with the centroids first,
  and looks only in the few clusters nearest to it. That is how an
  **IVF index** works. `TrainVoronoiCentroids` trains such centroids,
  and the library's `route_top_probes` returns the clusters nearest to
  a query.

## Where to go next

- Add a fourth label, `animal`, with three or four example sentences of
  your own, and run the elephant again. Does it get a label now, and
  does any other sentence change?
- Replace the example sentences with ten of your own support tickets,
  reviews or headlines under two labels. Predict the label of a new one
  before you click **Run**.
- Paste 30 sentences of your own into the k-means example, compare 50
  seeds, and read the best run's clusters. Do they match the groups you
  would have made?
- [Embeddings: the core library and its backends](../../docs/embeddings.md).
- [Explore the inputs and outputs of ModelInfer](../../docs/kserve.md).
- [The potion models](../../docs/static.md#the-potion-models).
