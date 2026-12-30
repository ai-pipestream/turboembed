---
title: Quantization
summary: Search a whole book with vectors 4 and 32 times smaller, count what each search still finds, and get back most of what it lost.
time: 15 min
needs: task embed
---

# Quantization

The Cheshire Cat disappears until only the grin is left.
**Quantization** takes bytes away from a vector. With only a 32nd
of the bytes left, can you still find the cat in *Alice*?

You need a workbench with `potion-base-8M` loaded.
[Your first call](../start/first-call.md#start-a-local-workbench) shows
how to start one. Leave the menus as they are for now, and click **Run**.

```turbo run recall
sample: alice_in_wonderland.txt
model: potion-base-8M
calibrate: 100
candidates: 40
query: a cat that can disappear
query: falling down a deep hole
query: a very angry queen
query: a caterpillar smoking a pipe
query: who stole the tarts
caption: The vectors of a book drawn as the Cheshire Cat: a quarter of the bytes keeps its head, a 32nd keeps its grin, and 40 vectors read in full bring back its eyes.
image: figures/quantize-cat.webp
```

## A cat made of vectors

When you clicked **Run**, the server split Lewis Carroll's book and the
licence at its end into 1,393 sentences, and the model made a vector of
256 numbers for each of them. (The file comes from
[Project Gutenberg](https://www.gutenberg.org/ebooks/11), which adds that
licence.) Together the vectors are the **index**.
To search it, the model makes a vector of your query too, and the answer
is the sentences whose vectors are nearest to that one.
[Embeddings and similarity](embeddings-and-similarity.md) explains how
two vectors are compared.

Each number is a **float32**, which takes 32 bits, or 4 bytes. That makes
1,024 bytes for the vector of one sentence and 1,426,432 for the index.
The cat is that index, and each of its squares is 1,024 bytes.

As the index gets smaller, the cat disappears. Below the cat are the ten
sentences that each search answers with. The number in front of a
sentence is its place in the float32 search, in green when it was one of
the ten nearest there. The grid has the first 100 places of the search
you're looking at, so you can see how far down the missing ones are.

Use **Back** and **Step** to go through it at your own pace, or click one
of the four boxes above the cat. Point at a sentence to read its place in
every search. The other queries are in the **Query** menu.

## Make the vectors smaller

A search is fast when the whole index is in memory. For one book that's
easy. Ten million sentences, as many as in seven thousand books of this
length, take 10 GB.

Quantization gives up some of the precision of each number to save most
of its bytes. As **int8** a number takes one byte, and as **binary** a
single bit:

| | One number | One vector | This book | Ten million sentences |
|---|---|---|---|---|
| float32 | 4 bytes | 1,024 bytes | 1,426,432 bytes | 10.24 GB |
| int8 | 1 byte | 256 bytes | 356,608 bytes | 2.56 GB |
| binary | 1 bit | 32 bytes | 44,576 bytes | 320 MB |

No sentence is lost on the way. The square of the cat that held one
vector holds four of them as int8, and 32 as binary.

The model runs only once for all three. A call to `ModelInfer` can ask
for `vectors`, `vectors_int8` and `vectors_ubinary` together, and the
server makes the two small vectors from the large one. Your query gets
the same three, so each search here compares two vectors of one kind.
Expand **Show the call** to see that request.

## Count what is still found

To measure a search with smaller vectors, treat the ten sentences that
float32 finds as the right answer, and count how many of them the other
search finds too. That share is called **recall@10**. For
`a cat that can disappear`, int8 finds all ten, a recall@10 of 1.00.
Binary finds six, which is 0.60. Here are all five queries. The last
column belongs to the next section.

| Query | int8 | binary | rescored |
|---|---|---|---|
| a cat that can disappear | 1.00 | 0.60 | 1.00 |
| falling down a deep hole | 1.00 | 0.60 | 0.80 |
| a very angry queen | 0.90 | 0.50 | 1.00 |
| a caterpillar smoking a pipe | 1.00 | 0.70 | 1.00 |
| who stole the tarts | 1.00 | 0.50 | 0.60 |
| average | 0.98 | 0.58 | 0.88 |

Five queries with ten sentences each make fifty to find. int8 misses one
of them with a quarter of the bytes. Binary misses 21, but it has only
32 bytes for each sentence, and most sentences of the book are longer
than that as text.

Recall doesn't tell you whether the right answer was any good. The tenth
sentence for the cat is `(Dinah was the cat.)`. Dinah is Alice's cat at
home, and she never disappears. int8 finds her too, and that counts as a
success.

Recall here measures agreement with the full vectors. It says nothing
about whether a reader liked those ten answers or which came first.
We count positions in the book. The same sentence in two places counts
twice. When scores tie, the earlier position wins. Even a tie at the
edge of the candidate list can change what gets rescored.

## Get the rest back by rescoring

The four sentences that binary misses haven't gone far. The furthest is
`“All right,” said the Cat; and this time it vanished quite slowly…`. It
is fourth by float32 and in place 39 by binary, which is still near the
top of 1,393. The second table below the picture has the places of all
ten.

So let the search with binary vectors answer with 40 sentences, the
**candidates**, instead of ten. Then compare only those 40 with the query
again, this time by their float32 vectors, and keep the best ten. This is
called **rescoring**, and for the cat it finds all ten sentences again.

The float32 vectors don't have to be in memory for that. They can stay on
a disk, because a query reads only 40 of them. That's 40,960 bytes, or 40
squares of the cat: its eyes.

More candidates find more. Move the **Candidates** slider and watch the
column **rescored** in the first table below the picture. The average is
0.80 with 20 candidates, 0.88 with 40 and 0.94 with 70, and with 100 it's
still 0.94. The three sentences that are missing then all belong to
`who stole the tarts`. Binary has them in places 109, 312 and 367, but
none of them mentions a tart. The four that do are its first four.

## How a float becomes a byte

A float32 has billions of possible values, and a byte has 256. Click
**Run** to see how one becomes the other.

```turbo run quantize
sample: alice_in_wonderland.txt
model: potion-base-8M
calibrate: 100
text: a cat that can disappear
caption: A number of a vector becomes a byte: 100 sentences of the book give its dimension a range, the range is divided into 255 steps, and the number of the step is the int8 code.
image: figures/quantize-range.webp
```

First you need to know how large the numbers get. For every dimension
you take the lowest and the highest value that it has in a sample of your
vectors. Taking them is called **calibration**, and what lies between the
two is the **range** of the dimension. The dots in the picture are 100
sentences of the book. In dimension 1 they go from -0.5496 to 0.2234.

The range is divided into 255 steps, each 0.0030 wide, and the steps are
numbered from -128 to 126. The query has -0.1659 in dimension 1. That is in
step -2, so its int8 code is -2. To read a code back, take the middle of
its step: here -0.1661, which is off by 0.0002.

This is the function that does it in the server:

```rust source=core/src/quantize.rs item=int8_row
/// One row's int8 codes, as two's-complement bytes. `ranges` is `[2, dim]`
/// for `x`'s `dim` values, already checked.
pub fn int8_row(x: &[f32], ranges: &[f32], out: &mut [u8]) {
    let (min, max) = ranges.split_at(x.len());
    for (((o, &v), &lo), &hi) in out.iter_mut().zip(x).zip(min).zip(max) {
        let step = (hi - lo) / 255.0;
        let step = if step == 0.0 { 1.0 } else { step };
        // NaN clamps to NaN and casts to 0, the bottom bucket; vectors a
        // backend returns are finite.
        let q = ((v - lo) / step).floor().clamp(0.0, 255.0) as i32;
        *o = (q - 128) as i8 as u8;
    }
}
```

`lo` and `hi` are the two ends of the range. The distance of a value from
`lo`, divided by the width of a step and rounded down, is the number of
its step, counted from 0. `clamp` keeps that number between 0 and 255,
and subtracting 128 makes it fit into a signed byte.

The [embedding reference](../../docs/embeddings.md) names the
sentence-transformers revision used to check `quantize_embeddings`.
Check the ranges and rounding rule before mixing codes from two programs.

A value can also be outside its range. In dimension 105 the query has
0.1152, and none of the 100 sentences has more than 0.0861 there. Such a
value gets the code at the nearest end. Here that's 127, the one code
that no step has, and it's read back as 0.0861. That happens to 9 of the
256 values. Even so, the cosine between the vector and what you read back
is 0.9988.

Each dimension has a range of its own, so the same code stands for
different values: -2 is -0.1661 in dimension 1 and 0.0308 in dimension
2. Read the codes back before you compare two vectors, as this page does.
If you compare the codes as they are, the average recall of the five
queries falls from 0.98 to 0.78. Reading back, also called
**dequantizing**, doesn't need the memory you saved, because you can do
it for one sentence at a time.

## Calibrate on your own texts

Ask for the float32 `vectors` of some of your texts, and take the lowest
and the highest value of every dimension. Send these ranges with every
call for `vectors_int8`, as the input `int8_ranges` with the shape
`[2, 256]`: first all the lowest values, then all the highest.

How many sentences should they come from? In the first block, set
**Calibrate int8 on** to each of its values and click **Run**:

| Calibrated on | Average recall@10 of int8 |
|---|---|
| 2 sentences | 0.50 |
| 10 sentences | 0.84 |
| 100 sentences | 0.98 |
| 1,000 sentences | 1.00 |

Two sentences are far too few. For `a cat that can disappear`, 193 of the
256 values are then outside their range, the cosine between the vector
and what you read back falls from 0.9988 to 0.4995, and int8 finds less
than binary does.

Two more things matter:

- **Take the sentences from the texts you search.** The more other texts
  differ from yours, the more of your values fall outside their ranges.
- **Read each code with the ranges that made it.** Try making a second
  set of ranges from the five queries and using it to encode the
  queries alone. Read those query codes with the book's ranges by
  mistake and the average recall is 0.72. Read each side with its
  own ranges and it's 0.98 on these five queries. Keep the ranges
  with the codes. Changing a range changes what the old codes mean.

## How a float becomes a bit

Binary is simpler. A number above zero becomes 1 and any other becomes 0,
so there is nothing to calibrate. To compare two vectors, count the bits
in which they differ, which is their **Hamming distance**.
`“You’ll see me there,” said the Cat, and vanished.` differs from the
query in 71 of 256 bits. The median sentence of the book differs in 124,
about as many as if you had tossed a coin for each bit.

The two vectors have 32 bytes each. For each pair of bytes, `^`
marks the bits that differ and `count_ones` counts them. In the
[recall program](../examples/recall.rs) it is one line:

```rust source=manual/examples/recall.rs item=hamming
/// In how many dimensions two rows of bits differ.
pub fn hamming(a: &[u8], b: &[u8]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}
```

The signs alone say a lot. Write 1 for every bit that is 1 and -1 for
every 0, and that vector has a cosine of 0.797 with the query's float32
vector. The int8 codes had 0.9988. "I've often seen a cat without a
grin," Alice thinks, "but a grin without a cat!"

## Which one should you use?

| Your index | Use |
|---|---|
| fits in memory | float32. For one book there's no reason to use anything else. |
| is up to four times too large | int8, with ranges from your own texts. Measure what you lose on your queries. |
| is larger than that | binary in memory and float32 on a disk, with rescoring |

A longer vector gives binary more signs to compare. Only a test
on your model can tell you whether that helps. Watch for long inputs
too. A sentence or a query that exceeds the token limit can lose
its ending. The search compares only the parts that fit.

The sizes in this lesson are those of the vectors alone. A vector
database needs some more memory for each of them, to find the nearest
without comparing them all, and that part stays the same size.

Many vector databases do all of this for you. Look in their manuals for
**scalar quantization** (usually int8), **binary quantization** and
**rescoring**. The number of candidates is often given as a factor,
called **oversampling**: 4 means 40 candidates for ten results. Then
measure recall@10 with your own texts and queries, as this page does. The
numbers here are for one model and one book.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The [recall program](../examples/recall.rs) searches the
book with all three kinds of vectors:

```sh
cargo run -p turbo-manual-examples --example recall -- \
    --model potion-base-8M --sample alice_in_wonderland.txt \
    --calibrate 100 --candidates 40 \
    --query 'a cat that can disappear' \
    --query 'falling down a deep hole' \
    --query 'a very angry queen' \
    --query 'a caterpillar smoking a pipe' \
    --query 'who stole the tarts'
```

```text
alice_in_wonderland.txt: 1,393 sentences, vectors of 256 dimensions from potion-base-8M

         bytes a vector  bytes in all
float32           1,024     1,426,432
int8                256       356,608
binary               32        44,576

recall@10, with int8 calibrated on 100 sentences and 40 candidates for rescoring

int8  binary  rescored  query
1.00    0.60      1.00  a cat that can disappear
1.00    0.60      0.80  falling down a deep hole
0.90    0.50      1.00  a very angry queen
1.00    0.70      1.00  a caterpillar smoking a pipe
1.00    0.50      0.60  who stole the tarts
0.98    0.58      0.88  average
```

The [quantize program](../examples/quantize.rs) prints the first eight
dimensions of one vector, and those with a value outside the range:

```sh
cargo run -p turbo-manual-examples --example quantize -- \
    --model potion-base-8M --sample alice_in_wonderland.txt \
    --calibrate 100 --text 'a cat that can disappear'
```

```text
"a cat that can disappear": 256 dimensions from potion-base-8M
int8 calibrated on 100 sentences of alice_in_wonderland.txt

dimension  float32   lowest  highest  int8  reads back  bit
        1  -0.1659  -0.5496   0.2234    -2     -0.1661    0
        2  -0.0860  -0.3068   0.3737   -46     -0.0867    0
        3   0.0208  -0.2968   0.1756    43      0.0209    1
        4   0.0278  -0.2917   0.2767    15      0.0282    1
        5  -0.1208  -0.2862   0.2213   -45     -0.1201    0
        6  -0.1022  -0.1669   0.3444   -96     -0.1017    0
        7  -0.0287  -0.2386   0.2502   -19     -0.0287    0
        8   0.0097  -0.2825   0.2427    13      0.0089    1

9 of the 256 values are outside their range

dimension  float32   lowest  highest  int8  reads back  bit
       43   0.1359  -0.1621   0.1256   127      0.1256    1
       59  -0.1365  -0.1232   0.2022  -128     -0.1226    0
       80  -0.1221  -0.1214   0.1652  -128     -0.1208    0
       83  -0.0988  -0.0971   0.1437  -128     -0.0967    0
       95  -0.1522  -0.1306   0.0989  -128     -0.1302    0
      105   0.1152  -0.2146   0.0861   127      0.0861    1
      119  -0.1140  -0.0875   0.1799  -128     -0.0870    0
      178  -0.1064  -0.0931   0.1208  -128     -0.0926    0
      206   0.0884  -0.1176   0.0843   127      0.0843    1

cosine with the int8 codes read back: 0.9988
```

The first eight bits, 00110001, are the first byte of the binary vector.

Both programs share [book.rs](../../examples/manual/src/book.rs). There
`Model::forms` makes the call to `ModelInfer`, and `Ranges::value` reads
a code back.

## Where to go next

- In the first block, choose *Pride and Prejudice* and search for
  `a rich man who needs a wife`. The famous first sentence of the novel
  is third by float32, but binary has it in place 41, one too far for 40
  candidates. Move the slider one step to get it back.
- Write a few queries of your own. Which ones does binary answer badly?
  Try `money` too: *Alice* has hardly any, so all ten answers come from
  the licence.
- To search a text of your own, copy it into
  `demo/static/samples/texts` as a `.txt` file. Then give its name to
  the recall program as `--sample`, with queries that suit it.

The reference pages say more:

- [Embeddings](../../docs/embeddings.md#narrower-vectors-matryoshka-widths-and-int8-or-ubinary-codes)
  has the exact layout of the small vectors.
- [Explore the inputs and outputs of ModelInfer](../../docs/kserve.md#several-outputs-from-one-run)
  describes the call that returns all three.
- [TurboQuant](../../docs/turboquant.md) has the recall and the speed of
  TurboEmbed's own vector index, which can store 2, 3 or 4 bits for each
  number.
