---
title: Precision tiers and GPU acceleration
summary: How much speed do you gain, and how far off is the answer?
time: 20 min
needs: task embed
---

# Precision tiers and GPU acceleration

A model can be a quarter of its size and give you nearly the same answer.
How nearly? Click **Run** and read it off a watch.

One copy of `potion-base-8M` has its numbers in **float32**, the other in
**int8**. A server started with `--learn` has both
already. If yours doesn't, [serve one model twice](#serve-one-model-twice).

```turbo run tiers
models: potion-base-8M, potion-base-8M-fast
text: Passepartout drew an enormous silver watch from his pocket.
other: Passepartout drew an enormous silver coin from his pocket.
caption: Three watches: the vector of the int8 copy is 0.49° from 12 o'clock, and the one of the sentence with the coin is 24.16° away.
image: figures/tiers-int8.webp
```

Phileas Fogg's new servant, Passepartout, has an enormous silver watch.
Fogg tells him: "You are four minutes too slow. No matter; it's enough to
mention the error."

A model can be a little off too. With fewer bits for each number that it
computes with, or on a GPU, it can answer sooner, but the answer comes
out slightly different. How far off is it, and how much time do you save?

(Fogg says that in chapter 1 of Jules Verne's
[*Around the World in Eighty Days*](https://www.gutenberg.org/ebooks/103),
translated by George Makepeace Towle. The two sentences in the boxes are
ours.)

## Read the watches

The first copy computes in **float32**, with 4 bytes for each
number, and the second in **int8**, with 1 byte.

An embedding model turns a text into a **vector**, a list of numbers that
points in some direction. The closer two directions are, the more alike
the model finds the texts.
[Embeddings and similarity](../vectors/embeddings-and-similarity.md) is
the lesson about that.

The watches show the angle between two vectors. The first vector, the one
from `potion-base-8M`, is 12 o'clock. On every other watch, the minute
hand is as far from 12 as the vector is from the first one.

- **The two copies are 0.49° apart.** Both got the first sentence, so only
  the type of the numbers is different. You can hardly see 0.49° on the
  large dial, so look at the small one, the one for the seconds. Its hand
  turns 60 times as far.
- **The two sentences are 24.16° apart**, 49 times as far. The second one
  has a *coin* in place of the *watch*. That one word moves the minute
  hand by four minutes, as much as Passepartout's watch was slow.

So the int8 copy has an error, and it's small beside what one word
changes.

The table under the picture also has the cosine of each angle, which is
the score that a search compares. The two sentences score 0.912425 with
the float32 copy and 0.912282 with the int8 copy. That's a difference of
0.000143 for this pair. A close race can change order. Try the
queries and documents you search to see how often that happens.

Now change the second sentence and click **Run** again. `The cat sat on
the mat.` is 85.26° away. At 90° the cosine is 0, so the model finds next
to nothing that the two sentences have in common.

## Serve one model twice

You choose the type of the numbers when you load a model, and a request
can't change it. To offer two types, load the model under two names. If
your server is running, stop it with **Ctrl+C**, and start this one from
the repository root. It uses the bundle, the folder with the model, that
the second way in
[Your first call](../start/first-call.md#start-a-local-workbench) makes.
A server started with `--learn` doesn't put it there, so make it first if
you want to use one of the commands on this page.

```sh
cargo run --release -p turbo-kserve -- --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2 \
    --model name=potion-base-8M-fast,bundle=bundles/potion-base-8M,device=cpu,sessions=2,precision=PRECISION_FASTEST \
    --workbench-listen 127.0.0.1:8080
```

Wait for `turbo-kserve: ready`, reload this page and click **Run** at the
top.

The second `--model` has two more settings than the first. `name` is what
a request calls the model. Without it, that is the name of the folder.
`precision` is one of three **precision tiers**:

| `precision` | The model computes in | `potion-base-8M` on a CPU |
|---|---|---|
| `PRECISION_MODEL` | the type its weights are stored in | float32 |
| `PRECISION_FASTEST` | the fastest type that the device has for this model | int8 |
| `PRECISION_EXACT` | at least float32, even if its weights have fewer bits | float32 |

If you leave `precision` out, you get `PRECISION_MODEL`. The line under
each name in the picture says which type the server chose. A program gets
it from the method `ModelMetadata`, as `session_info.compute_dtype`.

### Where the error comes from

`potion-base-8M` is a **static model**: a table with a row of 256 numbers
for each word, or piece of a word, that it knows. The vector of a
sentence is the average of the rows of its words. For
`PRECISION_FASTEST` the server makes a second table and adds up the rows
of that one:

```rust source=core/src/cpu/table/mod.rs item=struct:Quantized
/// The table for TURBO_PRECISION_FASTEST: each row as I8 values over the
/// row's own F32 scale (its largest magnitude over 127, the values
/// rounded to the nearest step), a quarter of an F32 table's bytes. The
/// model makes it once, for its first FASTEST session; the token weights
/// and the mapping stay the table's.
pub(super) struct Quantized {
    values: I8s,
    scales: Box<[f32]>,
}
```

The largest number of a row becomes 127 or -127, and the others are
rounded to the whole numbers in between. That rounding is the error. The
vector itself is float32 again, with 256 numbers like the other copy's.

How far off may a faster copy be? TurboEmbed's own tests ask for a cosine
of at least 0.999 between its vectors and those of the original model.
That's an angle of 2.56°.

[Quantization](../vectors/quantization.md) uses int8 as well, but at the
end: there the model computes in float32, and the finished vectors are
made smaller, to save memory in an index. This tier saves no memory,
since the server keeps both tables.

## Is the int8 copy faster?

With one byte in place of four, the server has less to read from memory.
Can you notice that? Send both copies the same sentence twenty times, and
see which one is back first. Click **Run**.

```turbo run trips
models: potion-base-8M, potion-base-8M-fast
text: Passepartout drew an enormous silver watch from his pocket.
rounds: 20
caption: A train and a row of dots for each copy, the median of its round trips, and the rounds in which the int8 copy was back before the float32 one.
image: figures/trips-int8.webp
```

A train stands for one call. The page measures when a call leaves and
when its answer is back. Where the train is in between is drawn, not
measured. The page also makes one call at a time, so that no copy has to
wait for the other, and every round starts with another copy.

The page first sends one warmup call to each copy. That's 42 calls
in all, 2 to warm up and 40 to measure. If the server is busy the
page waits and tries again. One retry means 43 attempts for those
42 answers. The wall time includes the wait and every attempt.
The dots show only the successful trips in the measured rounds.

The same trip can take a different time each round. To find the
**median**, put a copy's twenty times in order and average the two
in the middle. Your times will differ from the ones pictured here.

So which copy is faster? In the picture each is back first in about
half the rounds, as if you had tossed a coin. The page uses the
**sign test**. It counts the rounds with a winner and asks how often
a fair coin would come out at least that far to either side. With
20 rounds and no ties the page calls it a difference when one copy
wins at least 15. A coin comes out that one-sided about once in 24
tries. Run it again before you believe it.

The browser's clock often can't separate two such short trips. The page
marks those rounds as ties and leaves them out.

Remember what you timed. The model may need only microseconds for
the sentence. The round trip also includes passing the messages
between the browser and the server.

### Measure the model alone

`turbo-bench` runs a model without a browser or a server around it. First
write a few sentences into a file:

```sh
cat > /tmp/texts.json <<'END'
["Passepartout drew an enormous silver watch from his pocket.",
 "Mr. Fogg told him that it was four minutes too slow.",
 "That evening they took the train to Dover."]
END
```

Then measure both tiers, one after the other:

```sh
for tier in model fastest; do
    cargo run --release -p turbo-bench -- static \
        --bundle bundles/potion-base-8M --texts watch=/tmp/texts.json \
        --batches 1 --precision $tier --no-peers --out "$(mktemp -d)"
done
```

The first build can take a few minutes, and each measurement takes a few
seconds. Look for the two lines that start with `turbo watch batch 1:`.
They have the number of texts per second, with one text in a call. Close
other programs while you measure, or you time those too.

`turbo-bench` keeps each result in a file, together with your processor
and the version of TurboEmbed. So it refuses to run in a checkout in
which you have changed something, and it never replaces a file. That's
why `--out` names a new folder each time. `--no-peers` leaves out the
other programs that it can compare with.

Here are two results from the
[speed records](../../docs/static.md#speed) in the repository, with texts
of 45 words, one text a call, on an AMD Ryzen 9 9950X:

| Model | `PRECISION_MODEL` | `PRECISION_FASTEST` |
|---|---|---|
| `potion-base-8M` | 374,000 texts a second | 362,000 texts a second |
| `potion-code-16M` | 262,000 texts a second | 333,000 texts a second |

For `potion-code-16M`, int8 is 27% faster. Some of its weights are
float64, and without int8 it adds in float64 too. For `potion-base-8M` the
fastest tier gains nothing on this processor: a text takes 2.7
microseconds with float32 and 2.8 with int8. So measure with your model
and your machine before you give up any precision.

## Move a model to a GPU

`potion-base-8M` has little to compute: it looks up a few rows and adds
them. It doesn't run on a GPU. A **transformer** multiplies large
matrices all the time, and that's what a GPU is good at. The model for
this part is `turbo-en-masc-pos-modernbert-base-2`, the one that tags
parts of speech in [Loading models](../start/loading-models.md). There is
a transformer inside it, ModernBERT, and it can answer with a vector too.

The next two blocks need a GPU from this table. Without one, read on: the
pictures and the numbers come from an NVIDIA RTX 4080 SUPER.

| Your GPU | What to install first | Name in the command |
|---|---|---|
| NVIDIA | [CUDA](../../docs/setup/cuda.md) | `cuda` |
| Apple M1 or later | [Metal](../../docs/setup/apple-metal.md) | `metal` |
| Intel Xe2, such as the Arc Pro B70 | [Level Zero](../../docs/setup/intel-gpu.md) | `levelzero` |

Each guide also says what to set before you build, such as
`TURBO_CUDA_ARCH` for an NVIDIA card older than the RTX 40 series. Set it
in the terminal in which you start the server.

Now stop the server and start this one, which serves the model once on
the CPU and twice on the GPU. The command is for NVIDIA. For another GPU,
replace `cuda` with its name from the table, in all three places.

```sh
cargo run --release -p turbo-kserve --features cuda -- --listen 127.0.0.1:8081 \
    --catalog-dir zoo \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2 \
    --model name=potion-base-8M-fast,bundle=bundles/potion-base-8M,device=cpu,sessions=2,precision=PRECISION_FASTEST \
    --model name=tagger-cpu,id=turbo-en-masc-pos-modernbert-base-2,device=cpu,sessions=1 \
    --model name=tagger-gpu,id=turbo-en-masc-pos-modernbert-base-2,device=cuda,sessions=1,max_seq=512 \
    --model name=tagger-gpu-fast,id=turbo-en-masc-pos-modernbert-base-2,device=cuda,sessions=1,max_seq=512,precision=PRECISION_FASTEST \
    --workbench-listen 127.0.0.1:8080
```

If the folder `zoo` doesn't have the model yet, the server downloads it
first, 586.2 MiB. The two copies on the GPU take about 1.8 GiB of its
memory. `max_seq=512` keeps it that low, by limiting a text to 512
tokens. The model could take 8,192, but the server reserves the memory
for the longest text when it starts, and that would be 4.2 GiB.

When the server is ready, reload this page. The line under the title now
lists your GPU too. Click **Run**. Check the line above the watches.
The first copy should run on the CPU and the other two on the GPU.
A server can have a GPU and still run a model on the CPU.

```turbo run tiers
models: tagger-cpu, tagger-gpu, tagger-gpu-fast
text: Passepartout drew an enormous silver watch from his pocket.
other: Passepartout drew an enormous silver coin from his pocket.
device: gpu
caption: Four watches: on an RTX 4080 SUPER the float32 copy is 0.000061° from the CPU's vector and the float16 copy 0.10°, and the sentence with the coin is 7.01° away.
image: figures/tiers-gpu.webp
```

Here is what we saw on the RTX 4080 SUPER. The CPU's vector is
12 o'clock this time. `tagger-gpu` computes in
float32 as well, and its vector is 0.000061° away: no hand moves for
that. `tagger-gpu-fast` has `PRECISION_FASTEST`, and on this card that's
**float16**, with 2 bytes for each number. It is 0.10° away. The sentence
with the coin is 7.01° away, 70 times as far. (On a CPU, a transformer
computes in float32 at every tier.)

That's less than the 24.16° you saw before, although the sentences are
the same. ModernBERT learned to fill in words that are missing from a
text, and not to say how alike two texts are. It puts these sentences
fairly close together: even `The cat sat on the mat.` is only 23.25° away.
So judge a copy by the angles that its own model gives, here 0.10°
against 7.01°.

### Why float32 differs on two devices

Both devices read the same weights and compute in the same type, and
still their vectors aren't equal. A computer rounds after every addition,
so the order of the additions changes the last digits. Try it in the
console of your browser:

```js
(0.1 + 0.2) + 0.3   // 0.6000000000000001
0.1 + (0.2 + 0.3)   // 0.6
```

A CPU and a GPU add up long sums in different orders, and so may two
versions of TurboEmbed. When you compare vectors in a test, ask for a
cosine near 1, never for equal numbers. For float32, TurboEmbed's own
tests want at least 0.9999, an angle of 0.81°.

## How much sooner is the answer?

Now let the three copies race:

```turbo run trips
models: tagger-cpu, tagger-gpu, tagger-gpu-fast
text: Passepartout drew an enormous silver watch from his pocket.
rounds: 20
device: gpu
caption: A train and a row of dots for the copy on the CPU and for the two on the GPU, and the rounds in which each of those two was back before the CPU's.
image: figures/trips-gpu.webp
```

This time the model is a large part of the trip, and the trains tell the
copies apart: in our run, both copies on the GPU were back before the one
on the CPU in every round.

These times still have the trip in them. The
[speed records](../../docs/benchmarks.md) in the repository time a model
alone. Here are three for another transformer, `all-MiniLM-L6-v2`, with
32 texts of 256 tokens in one call. Each is the median of 200 runs:

| Device | Computes in | Time for 32 texts |
|---|---|---|
| AMD Ryzen 9 9950X, 8 of its 16 cores | float32 | 116.7 ms |
| NVIDIA RTX 4080 SUPER | float32 | 9.8 ms |
| NVIDIA RTX 4080 SUPER | float16 | 1.6 ms |

The GPU is 12 times as fast as the 8 cores, and with float16 it's 6 times
as fast again. Half the bits explain twice the speed at most. The rest
comes from the card's **tensor cores**, units that multiply small
matrices in one step. TurboEmbed uses them for float16, and not for
float32. The lowest cosine between the float16 vectors and those of the
original model is 0.999997, an angle of 0.14°.

To measure your own card, stop the server, so that nothing else uses the
GPU, and run:

```sh
cargo run --release -p turbo-bench --features cuda -- record \
    --bundle zoo/artifacts/turbo-en-masc-pos-modernbert-base-2 \
    --device cuda --precision fastest --no-tei --no-tensorrt --out "$(mktemp -d)"
```

`p50` in the line it prints is the median of 200 runs, each with the same
eight short texts. Run it again with `--precision model` to see what
float32 takes. `--no-tei` and `--no-tensorrt` leave out other programs
again. For another GPU, replace `cuda` here too, and write `--no-mlx` for
Metal or `--no-openvino` for Level Zero in place of `--no-tensorrt`.

## Which tier should you use?

Back to the two questions at the top. The faster copies in this lesson
are at most 0.49° off, and one changed word makes a difference of 7° or
more. How much time they save depends on the model and the device:
nothing for `potion-base-8M` on our CPU, and five sixths of the time for
`all-MiniLM-L6-v2` on our GPU.

| You want | Use |
|---|---|
| nothing special | `PRECISION_MODEL`, which you get when you leave `precision` out |
| as many texts a second as a GPU can give you | `PRECISION_FASTEST` |
| more texts a second from a static model on a CPU | `PRECISION_FASTEST`, if `turbo-bench` says that it's faster |
| to compare your vectors with those of another program | `PRECISION_EXACT` |

You can mix the copies of one model. If a GPU makes the vectors of your
index in float16, a CPU can make those of the queries in float32. We
scored the first sentence of this lesson against four others that way.
No score changed by more than 0.0002, and with float32 and int8 none by
more than 0.001. Never mix two different models, though: their vectors
have nothing to do with each other.

Not every device runs every model at every tier. A transformer whose
weights are stored in float16, for example, doesn't run at
`PRECISION_MODEL`, so choose one of the other two for it. If a model can't
run at the tier you ask for, the server says so when it starts. The
guides in the table above, and [the one for the CPU](../../docs/setup/cpu.md),
list those cases under *Tiers*.

## Optional: run it from a terminal

Each example on this page is also a Rust program. If you have Rust and
Cargo, leave the local server running and open another terminal at the
repository root. The [tiers program](../examples/tiers.rs) compares the
copies:

```sh
cargo run -p turbo-manual-examples --example tiers -- \
    --models 'potion-base-8M, potion-base-8M-fast' \
    --text 'Passepartout drew an enormous silver watch from his pocket.' \
    --other 'Passepartout drew an enormous silver coin from his pocket.'
```

```text
potion-base-8M: CPU, float32
potion-base-8M-fast: CPU, int8

The first sentence, each copy against potion-base-8M
copy                   cosine  angle
potion-base-8M       1.000000     0°
potion-base-8M-fast  0.999964  0.49°

The second sentence against the first, both from the same copy
copy                   cosine   angle
potion-base-8M       0.912425  24.16°
potion-base-8M-fast  0.912282  24.18°
```

The [trips program](../examples/trips.rs) times them. It calls the
server directly. Compare its round trips with the page's:

```sh
cargo run -p turbo-manual-examples --example trips -- \
    --models 'potion-base-8M, potion-base-8M-fast' \
    --text 'Passepartout drew an enormous silver watch from his pocket.' \
    --rounds 20
```

```text
potion-base-8M: CPU, float32
potion-base-8M-fast: CPU, int8

20 rounds, one call to each copy in a round
copy                  median  shortest  longest  back before potion-base-8M
potion-base-8M       0.22 ms   0.16 ms  0.33 ms
potion-base-8M-fast  0.21 ms   0.17 ms  0.40 ms                    10 of 20

potion-base-8M-fast was back before potion-base-8M in 10 of 20 rounds. A tossed coin can do that too, so these round trips don't tell the two copies apart.
```

## Where to go next

- In the first block, make the second sentence `He pulled a huge silver
  watch out of his pocket.` It says the same as the first, but it's
  further away than the coin: 52.69°. This model averages the rows of the
  words, and most of the words are different.
- Open [Embeddings and similarity](../vectors/embeddings-and-similarity.md)
  and choose `potion-base-8M-fast` in the **Model** menu. Three of the
  seven scores in its first block change, each by 0.001, and the order
  stays the same.
- Keep the two Potion copies running and serve another embedding
  model under two names, one with `PRECISION_FASTEST`. Choose that
  pair in the **Models** menu of the first block. How many degrees is it off?

The reference pages say more:

- [Every setting of `--model`](../../docs/grpc.md) is in the page about the
  gRPC server.
- [CUDA](../../docs/cuda.md), [Metal](../../docs/metal.md),
  [Level Zero](../../docs/levelzero.md) and [CPU](../../docs/cpu.md) have
  what each device computes, and in which type.
- [Intel NPUs](../../docs/npu.md) and the
  [Hailo accelerators](../../docs/hailo.md) need a bundle that was made
  for them.
- [Bundle format](../../docs/bundle.md) says how the type of the weights
  is recorded.
