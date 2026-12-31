---
title: Training a static model
summary: Train a model on your own CPU in a few seconds, then find out what it can never learn.
time: 15 min
needs: write TrainStaticModel, write DeleteStaticModel
---

# Training a static model

Training a model sounds like a week in a cold room full of fans. This one
took three seconds on the CPU under my desk. Click **Run** on a
[separate local server](#setting-up): it trains a model, tries it on four
sentences and removes it again.

```turbo run distill
teacher: minilm
dims: 16
text: Dogs chase cats.
text: Cats chase dogs.
text: Dogs chase trains.
text: The train left at noon.
caption: The table gives the dogs and the cats the same average, whoever does the chasing.
image: figures/training-stages.webp
```

Who chases whom? Keep that question in mind. The model you just made
can't answer it, and no bigger one of its kind can either.

## What just happened?

We started with a model called a **teacher**. Ours is MiniLM. It reads a
whole sentence before it gives a word its vector, so *bank* can mean one
thing near *river* and another near *loan*. That's good, and it's work,
for every word of every text.

Now ask the teacher about each word once, all by itself, and write down
the answers. You get a big table: a word on the left, its numbers on the
right. From then on nobody needs to think. To embed a sentence, look up
its words and take the average.

The table is a **static** model, because a word has the same vector
wherever it stands. Making a small model out of what a large one says is
called **distillation**. [Potion](../start/first-call.md), from your first
call, was made this way.

## Follow the stages

The rows above the figure came in while the server worked.

1. **Admitted.** The server trains one model at a time, and it's our
   turn.
2. **Kept.** The teacher's vocabulary has 30,522 entries. 29,525 are
   worth asking about. The four sentences aren't involved yet. We didn't
   train on them at all.
3. **Embedding.** The teacher goes through the entries. This is where the
   time goes.
4. **Reduced.** The teacher uses 384 numbers per vector. **Principal
   component analysis** looks for the directions in which the vectors
   differ most and keeps 16 of them. They hold 22.8% of the variance, so
   most of it is thrown away.
5. **Measured.** Did it matter? The server has 120 short texts in groups
   that belong together. For each one it looks up the nearest other text.
   With the teacher that's always one of the same group. With our table
   it's 72.5%.
6. **Sealed** and **Loaded.** The files are checked and the model answers
   calls like any other.

The teacher's weights take 90,868,376 bytes. The table takes 1,953,496.

## Lose the order

Now the figure. In its first frame the words stand in a row, and the
teacher reads them that way. It gives *Cats chase dogs* 0.987. That's
already close for two opposite stories, but it isn't 1.

In the second frame the words fall into bags. *Dogs*, *chase*, *cats*:
the same three words, the same three rows of the table, the same average.
The cosine is 1.000. It has to be. An average doesn't know who came first.

*Dogs chase trains* went up too, from 0.664 to 0.855. It shares two words
of three with our dogs, and for a bag that's most of what there is.

## Buy more numbers

Can we fix it with a bigger table? Set **Numbers per vector** to 64 and
run it again, then to 256. Before you do, guess two things: what happens
to the 72.5%, and what happens to the 1.000?

| numbers | right group | *Cats chase dogs* | bytes |
| --- | --- | --- | --- |
| 16 | 72.5% | 1.000 | 1,953,496 |
| 64 | 95.0% | 1.000 | 7,813,720 |
| 256 | 99.2% | 1.000 | 31,254,616 |
| the teacher, 384 | 100.0% | 0.987 | 90,868,376 |

The quality comes back quickly. The order never does. The table isn't too
small for it. It has nowhere to put it.

So when is a static model good enough? When the words say what a text is
about, which is most of the time in a search. The 120 texts are the
server's and not yours, though. Try your own questions, with passages you
know should come first.

## Show the call

`TrainStaticModel` answers with a stream, one message per stage. Each run
gives it a new name. This is the request in the terminal program.

```rust source=manual/examples/distill.rs item=training
pub fn training(teacher: &str, name: &str, dims: u32) -> TrainStaticModelRequest {
    TrainStaticModelRequest {
        name: name.into(),
        teacher: teacher.into(),
        pca_dims: dims,
        sessions: 1,
        ..Default::default()
    }
}
```

`ListTeachers` gives the names we can train from. We check the finished
bundle with `ListStaticModels`. The two calls to `ModelInfer` use the
teacher and the new model in that order, and `turbo:subwords` cuts the
sentences into the pieces you see in the bags. `DeleteStaticModel` removes
the model.

After **Stop**, a training step can still be finishing. If
the connection breaks or you stop just as the server publishes
the model, check **Models** for the name shown on the page.

## Setting up

Use the [same MiniLM files](../chunking/single-pass-vectors.md)
as in the chunking lesson. The first command makes the bundle.
Skip it if you have the bundle already. The static model keeps
the teacher's lineage. Read [the rules for static models](../../docs/static.md)
before sharing one.

Use a fresh training directory on a local server. These
permissions allow other people who can reach the workbench
to train and delete models there.

```sh
bash scripts/lesson-pooled.sh minilm all-minilm-l6-v2
cargo run --release -p turbo-kserve --bin turbo-kserve -- \
  --listen 127.0.0.1:8081 --workbench-listen 127.0.0.1:8080 \
  --admin --training-dir my-training \
  --model name=minilm,bundle=all-minilm-l6-v2,device=cpu,sessions=1 \
  --workbench-allow /turbo.training.v1.TurboTrainingService/TrainStaticModel \
  --workbench-allow /turbo.training.v1.TurboTrainingService/DeleteStaticModel
```

When you see `turbo-kserve: ready`, open
`http://127.0.0.1:8080/learn/models/train-static`
and click **Run** to train the model and compare it with its teacher.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example distill -- \
  --teacher minilm --dims 16 --text 'Dogs chase cats.' \
  --text 'Cats chase dogs.' --text 'Dogs chase trains.' \
  --text 'The train left at noon.'
```

## Where to go next

1. Write a pair of sentences with the same words and opposite meanings.
   How close does the teacher put them? Can you get it under 0.9?
2. Put *We left the bank of the river.* first, then *The bank approved a
   loan.* and *We left the shore of the lake.* The teacher puts the lake
   closer. The table with 16 numbers goes to the bank. At which width does
   it change its mind?

See [training over gRPC](../../docs/grpc-training.md) and
[the bundle lesson](bundles-zoo-licences.md).
