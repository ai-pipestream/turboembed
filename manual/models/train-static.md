---
title: Training a static model
summary: Teach a lookup table to embed words, then see what it loses when the words change places.
time: 15 min
needs: write TrainStaticModel, write DeleteStaticModel
---

# Training a static model

Who chases whom? **Run** trains a model, tries it and removes
it. Use a [separate local server](#setting-up).

```turbo run distill
teacher: minilm
text: Dogs chase cats.
text: Cats chase dogs.
text: The train left at noon.
caption: Follow the rows through the teacher, then compare the two models on the same sentences.
image: figures/training-stages.webp
```

## What are we training on?

Look at **Kept**. How can we have 29,525 entries from three
short sentences? We didn't train on those sentences at all.
The teacher reads your lines before training and the table reads them afterwards.

We start with a model called a **teacher**. Ours is MiniLM.
It can give a word a different vector according to what comes
before and after it. We'd like to do some of that work once,
and just look up a vector for each token when we need it.

Making a smaller model from what a larger one tells us is
called **distillation**. Here we make a **static** model.
Once we have its table, each token gets the same vector
wherever it turns up.

## Follow the stream

Open **Show the call**. Each run gives `TrainStaticModel` a
new name and asks for 16 numbers per vector.

```rust source=manual/examples/distill.rs item=training
pub fn training(teacher: &str, name: &str) -> TrainStaticModelRequest {
    TrainStaticModelRequest {
        name: name.into(),
        teacher: teacher.into(),
        pca_dims: 16,
        sessions: 1,
        ..Default::default()
    }
}
```

1. **Admitted** means the server has given this run the
   training slot. One job at a time can use it.
2. **Kept** counts the entries we take from the teacher's
   vocabulary. We kept 29,525 out of 30,522.
3. **Embedding** updates the same row as more entries go
   through the teacher.
4. **Reduced** takes the vectors down from 384 numbers to 16
   by principal component analysis. Here the 16 directions
   keep about 23% of the variance. That tells us how much of
   the spread they keep. It doesn't tell us how well the new
   model will do on a search.
5. **Measured** compares the two models on a set of quality
   texts. **Sealed** means the server has checked the new
   bundle. **Loaded** means it can answer a call.

## Change the order

Look at the cosines for lines 1 and 2. The teacher put the
sentences close together, at 0.987. The table gave 1.000 to
three decimal places.

The static model combines the same token vectors with the
same weights in both sentences. Changing the order swaps the
dog and the cat as the ones doing the chasing. The table
loses that distinction. Even the teacher's high score here
would be a poor way to decide whether the sentences say the
same thing.

Line 3 gives us a check. We got 0.074 for lines 1 and 3
from the teacher and 0.051 from the table. Both put the
train further away. Those are three sentences. For a
search application, try your own questions with passages
you know should come up first.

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

`ListTeachers` gives the names we can train from. We check
the finished bundle with `ListStaticModels`. The two calls
to `ModelInfer` use the teacher and the new model in that
order. `DeleteStaticModel` removes the new one.

After **Stop**, a training step can still be finishing. If
the connection breaks or you stop just as the server publishes
the model, check **Models** for the name shown on the page.

## Optional: run it from a terminal

```sh
cargo run -p turbo-manual-examples --example distill -- \
  --teacher minilm --text 'Dogs chase cats.' \
  --text 'Cats chase dogs.' --text 'The train left at noon.'
```

## Where to go next

1. Change *Cats chase dogs* to *Dogs chase trains*. Do both
   scores move in the same direction?
2. Pick the same three words and arrange them three ways.
   Do the two teacher scores differ while both table scores read 1.000?

See [training over gRPC](../../docs/grpc-training.md) and
[the bundle lesson](bundles-zoo-licences.md).
