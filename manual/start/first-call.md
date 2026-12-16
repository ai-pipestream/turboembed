---
title: Your first call
summary: Start the server, embed two sentences, and read what comes back.
time: 10 min
needs: task embed
---

# Your first call

TurboEmbed is a server you talk to over gRPC. You send it text, and it
sends back numbers that stand for what the text means. This lesson
makes that round trip once, with two sentences, so that every later
lesson has something to build on.

By the end you will have:

1. started `turbo-kserve` with one small model,
2. sent it two sentences in a single call, and
3. read the two vectors it returned.

## The pieces

| Piece | What it is | Where it comes from |
|---|---|---|
| A bundle | One model in the form the server loads: weights, tokenizer and a manifest | You build it once with `turbo-bundle` |
| `turbo-kserve` | The gRPC server | `cargo build --release -p turbo-kserve` |
| `ModelInfer` | The call that turns text into vectors | The KServe v2 Open Inference Protocol |
| A client | Anything that speaks gRPC | Here `grpcurl`, later your own code |

The server does not download models while it runs. A bundle is a folder
on disk, and the server serves the bundles it is started with.

## Start the server

Build a small static embedding model and serve it on the CPU. Run these
from the root of the repository:

```sh
cargo run --release -p turbo-bundle -- make \
    minishlab/potion-base-8M upstream/potion-base-8M bundles/potion-base-8M
cargo build --release -p turbo-kserve
target/release/turbo-kserve --listen 127.0.0.1:8081 \
    --model bundle=bundles/potion-base-8M,device=cpu,sessions=2
```

The first command fetches the model and writes the bundle. The last one
starts the server and keeps running. Leave it open and use a second
terminal for the rest of the lesson.

> [!NOTE]
> `potion-base-8M` is a static model: it has no transformer layers, so
> it is small and runs on any CPU. That makes it a good model to learn
> with. Its licence and where it comes from are described in
> [docs/licences.md](../../docs/licences.md).

## Make the call

The server answers one method for embeddings. This is its whole
declaration:

```proto source=server/proto/open_inference_grpc.proto item=GRPCInferenceService.ModelInfer
rpc ModelInfer(ModelInferRequest) returns (ModelInferResponse) {}
```

A request names a model and carries one input tensor, `texts`, with one
entry per text. Send two sentences:

```sh
grpcurl -plaintext -d '{"model_name": "potion-base-8M",
     "inputs": [{"name": "texts", "datatype": "BYTES", "shape": [2],
                 "contents": {"bytes_contents": [
                     "VGhlIGNhdCBzYXQgb24gdGhlIG1hdC4=",
                     "QSBraXR0ZW4gcmVzdGVkIG9uIHRoZSBydWcu"]}}]}' \
    127.0.0.1:8081 inference.GRPCInferenceService/ModelInfer
```

The two long strings are the sentences "The cat sat on the mat." and
"A kitten rested on the rug." in base64. That is only how `grpcurl`
writes bytes on a command line. On the wire the request is binary
protobuf, and a client library sends the text as it is.

The same call, written as a live block, is two lines:

```turbo run embed
text: The cat sat on the mat.
text: A kitten rested on the rug.
caption: On potion-base-8M the two sentences, which share only two small words, score a cosine of 0.40, where an unrelated pair scores near 0.
```

## Read the answer

The response holds one output tensor named `vectors`:

| Field | Value here | What it tells you |
|---|---|---|
| `name` | `vectors` | The output you asked for by default |
| `datatype` | `FP32` | Each number is a 32-bit float |
| `shape` | `[2, 256]` | Two rows, one per sentence, each 256 numbers wide |

Each row is the vector for one sentence, in the order you sent them.
The numbers mean nothing one by one. What matters is the angle between
two rows: sentences that mean similar things get vectors that point in
similar directions, even when they share no words. Measuring that angle
is the subject of the lesson on embeddings and similarity.

## Things to try

- Change the second sentence to something unrelated, such as "Interest
  rates rose again in March.", and send the call again. The second row
  changes and the first does not: each text is embedded on its own. In
  the workbench, replace the second line of the block above and press
  Run: the cosine between the two falls from 0.40 to about -0.03.
- Send three texts. Set `shape` to `[3]` and add a third entry. The
  answer has three rows.
- Ask the server what it serves:
  `grpcurl -plaintext 127.0.0.1:8081 list` prints every service, and
  `inference.GRPCInferenceService/ModelMetadata` describes one model.
- Make the call from Rust.
  [manual/examples/embed.rs](../examples/embed.rs) is the live block
  above as a program: it builds the same request with the generated
  client and prints the cosine between every pair of vectors. Give it
  your own sentences:

  ```sh
  cargo run -p turbo-manual-examples --example embed -- \
      --text 'The cat sat on the mat.' --text 'A kitten rested on the rug.'
  ```

  ```text
  potion-base-8M: 2 vectors of 256 numbers
  1.000  0.400
  0.400  1.000
  ```

## Where to go next

- [docs/kserve.md](../../docs/kserve.md) describes every input, output
  and parameter of `ModelInfer`.
- [docs/grpc-quickstart.md](../../docs/grpc-quickstart.md) makes the
  first document analysis calls against the same server.
- [docs/bundle.md](../../docs/bundle.md) explains what is inside a
  bundle.
