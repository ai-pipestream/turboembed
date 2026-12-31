---
title: Your first call
summary: Compare two sentences in the workbench, then change one and see what happens to the score.
time: 10 min
needs: task embed
---

# Your first call

Would a search for a cat on a mat also find a kitten on a rug?

In the workbench, choose `potion-base-8M` if it's on the **Model** menu,
or use the model you have. Click **Run**. If you need a workbench,
[start one here](#start-a-local-workbench).

```turbo run embed
text: The cat sat on the mat.
text: A kitten rested on the rug.
image: figures/first-call.png
caption: With potion-base-8M, the original pair scores 0.400 and each sentence scores 1.000 against itself.
```

If you see a picture of the scores instead of a **Run** button, open
the lesson in the workbench with JavaScript on. You can also
paste the sentences into the **Embed** tab, one per line, and click
**Embed**.

## Read the scores

An **embedding** is a list of numbers that represents a piece of text.
That list is also called a **vector**. TurboEmbed gives you one vector
per sentence in this example. The workbench, TurboEmbed's page in your
browser, compares the vectors for you.

With `potion-base-8M`, you should see a table like this. Other models
can give different scores.

| Sentence | 1. Cat | 2. Kitten |
|---|---|---|
| 1. Cat | 1.000 | 0.400 |
| 2. Kitten | 0.400 | 1.000 |

Each cell shows **cosine similarity**, a measure of how closely two
vectors point in the same direction. Scores range from -1 to 1. At 1
the vectors point the same way, at 0 they point at right angles, and
at -1 they point in opposite directions.

Read across the first row. The first score is 1 because you're comparing
the cat sentence with itself. That's why you see 1 down the diagonal.
The next score compares the cat with the kitten. You see 0.400 twice
because switching the order of the sentences gives the same score.

Is 0.400 a good match? It's easier to tell if you have something to
compare it with. Keep the first sentence and replace the second with
`Interest rates rose again in March.` Click **Run** again. Your first pair
stays on the page, with the new one under it.

With the same model, the score drops to about -0.03. So 0.400 was a lot,
for two sentences that share no word but *the* and *on*. A cat and a
kitten, a mat and a rug: the model has seen them in the same kind of
places. Interest rates turn up somewhere else.

Now swap two words. Compare `The cat sat on the mat.` with
`The mat sat on the cat.` What do you expect?

With `potion-base-8M` it's 1.000, the same as a sentence compared with
itself. Poor cat. This model has a vector for each word and takes their
average, and an average doesn't care about the order. Put the same words
in and you get the same vector out.

A model that reads the whole sentence sees the difference. With
`all-minilm-l6-v2` the pair scores 0.972, and that's still high. So don't
take a high score for proof that two sentences say the same.

To compare models, choose **Open in the Embed tab** below the example.
This replaces the text in that tab with your
sentences. Put the cat, kitten and interest rate sentences on separate
lines. If you have two models, select both and click **Embed**. Do they
agree on which sentences are closest?

## Start a local workbench

Skip this section if you already have a workbench. To run yours locally,
you'll need a checkout of the TurboEmbed repository, Rust with Cargo,
and an internet connection for the initial downloads. This example
runs on the CPU. The first build can take several minutes.

For a first try, run this from the repository root.

```sh
cargo run --release -p turbo-kserve -- --learn
```

When the server says it is ready, open [Your first call](http://127.0.0.1:8080/learn/start/first-call).
Choose `potion-base-8M` and click **Run**. You can skip the longer
setup below. The [lesson preset](../../docs/demo.md#the-learn-area)
enables local writes for later lessons. It puts the model and your
work in a new temporary folder and prints its name. Stop the server
with Ctrl-C.

If you want to keep a bundle for later runs or just serve the model,
use these two commands instead.

From the repository root, download the [example model](../../docs/licences.md)
and package it into a **bundle**, a folder containing the model weights,
tokenizer and instructions for loading them. You only need to do this once.

```sh
cargo run --release -p turbo-bundle -- make \
    minishlab/potion-base-8M upstream/potion-base-8M bundles/potion-base-8M
```

Start the server with the bundle and enable the workbench.

```sh
cargo run --release -p turbo-kserve -- --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2 \
    --workbench-listen 127.0.0.1:8080
```

Wait for `turbo-kserve: ready` and leave the server running. Open
`http://127.0.0.1:8080` in your browser and choose **Learn**, then
**Your first call**. Click **Run** to compare the two sentences.
Port 8080 serves the workbench. Port 8081 accepts gRPC calls from
programs.

## Optional: make the same call with gRPC

Expand **Show the call** under the example to see the request the
workbench sends. You can change the sentences and watch the request
change too.

To see the vectors behind the scores, install `grpcurl` and open a
second terminal. These commands use the local server above.

The workbench calls the same gRPC method you can use in your own
program. For embeddings, that method is `ModelInfer`.

```proto source=server/proto/open_inference_grpc.proto item=GRPCInferenceService.ModelInfer
rpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}
```

The request names the model and puts both sentences in an array called
`texts`. The protocol calls this array a **tensor**. Its shape is `[2]`
because you're sending two sentences. The two long strings are the
original sentences, written in base64 so that the JSON you pass to
`grpcurl` can carry bytes.

```sh
grpcurl -plaintext -d '{"model_name": "potion-base-8M",
     "inputs": [{"name": "texts", "datatype": "BYTES", "shape": [2],
                 "contents": {"bytes_contents": [
                     "VGhlIGNhdCBzYXQgb24gdGhlIG1hdC4=",
                     "QSBraXR0ZW4gcmVzdGVkIG9uIHRoZSBydWcu"]}}]}' \
    127.0.0.1:8081 inference.GRPCInferenceService/ModelInfer
```

Look for `vectors` in the response. Its shape is `[2, 256]`. Each of
the two rows holds 256 numbers, one row per sentence in the order you
sent them. `FP32` means each number is a 32-bit floating-point value.
The workbench uses these rows to calculate the similarity scores you saw
earlier.

To explore the available services, run
`grpcurl -plaintext 127.0.0.1:8081 list`.

## Optional: try the Rust client

If you have Rust and Cargo, you can get the same scores without
installing `grpcurl`. Leave the local server running and open another
terminal at the repository root.

```sh
cargo run -p turbo-manual-examples --example embed -- \
    --model potion-base-8M \
    --text 'The cat sat on the mat.' --text 'A kitten rested on the rug.'
```

The [Rust example](../examples/embed.rs) sends both sentences in one
request. It reads the two vectors and calculates the cosine similarity
for each pair, just as the workbench does.

```text
potion-base-8M: 2 vectors of 256 numbers
1.000  0.400
0.400  1.000
```

Try changing the second `--text` argument. You can also edit the
sentences in the workbench and expand **Show the call**. Under
**The same call in Rust**, you'll find a command with your edits.

## Where to go next

- [Explore the inputs and outputs of ModelInfer](../../docs/kserve.md).
- [Analyze a document with gRPC](../../docs/grpc-quickstart.md).
- [Look inside a model bundle](../../docs/bundle.md).
