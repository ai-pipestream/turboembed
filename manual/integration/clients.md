---
title: Clients and integration
summary: Make the same call in Rust, Python and Java, then follow a vector into a search index.
time: 15 min
needs: task embed
---

# Clients and integration

How would you tell whether your program got the same answer as this
page? Choose `potion-base-8M` if you have it and click **Run**.

```turbo run clients
text: A red kite flew over the hill.
```

Here's what I got on the CPU.

```text
potion-base-8M [1, 256] first -0.081742
```

One sentence went in. One row of 256 numbers came back. The last
number on the line is the first of those 256. Add a second sentence
on a new line and run it again. Which of the two numbers in brackets
changed?

The shape is a good first check on a client. If you get one row of
512 numbers, did you read the whole reply as one long vector? If the
first number looks wild, check the byte order. These are four-byte
floats, least significant byte first. One matching number doesn't
tell you that all 256 agree.

## One request

Open **Show the call**. Look for `texts`, `BYTES` and the shape of
the input. The shape counts texts. Each text is one string of UTF-8
bytes, however many bytes it takes to spell it.

Try the three programs from the root of the repository. Use a local
[workbench](../start/first-call.md#start-a-local-workbench) with its
gRPC server on port 8081. Use the same model name in all three.
The programs below use a local connection without TLS.

```sh
addr=127.0.0.1:8081
model=potion-base-8M
text='A red kite flew over the hill.'
```

### Rust

The [Rust client](../../clients/rust/src/remote.rs) builds the tensor
and calls `ModelInfer` for you. It returns the numbers in row order
and the width of one row.

```rust source=manual/examples/clients.rs item=infer
pub async fn infer(client: &RemoteClient, model: &str, texts: &[&str]) -> Answer {
    let (values, width) = client.embed_texts(model, texts, None, None, None).await?;
    if width == 0 || values.is_empty() || width.checked_mul(texts.len()) != Some(values.len()) {
        return Err("Expected one FP32 vector per text.".into());
    }
    Ok(format!("{model} [{}, {width}] first {:.6}\n", texts.len(), values[0]))
}
```

```sh
cargo run -p turbo-manual-examples --example clients -- \
  --server "http://$addr" --model "$model" --text "$text"
```

### Python

Build the stubs for both languages once. You need a JDK (17 or newer,
I used 21), Bash, `sha256sum`, `unzip` and `uv`. The Python wheel needs
Python 3.10 or newer. Here we use 3.10, as the packaging test does.
The version on the first line is for this local build.

```sh
bash scripts/package-proto-stubs.sh v0.1.0
uv venv --python 3.10 target/lesson-env
py=target/lesson-env/bin/python
uv pip install --python "$py" target/proto-stubs-dist/turboembed_proto-0.1.0-py3-none-any.whl
```

Here the [Python program](../../clients/python/embedding_smoke.py)
builds the tensor itself. Find the line that turns the strings into
bytes.

```python
def infer(stub, model, texts):
    tensor = api.ModelInferRequest.InferInputTensor(
        name="texts", datatype="BYTES", shape=[len(texts)],
        contents=api.InferTensorContents(bytes_contents=[s.encode("utf-8") for s in texts]),
    )
    request = api.ModelInferRequest(model_name=model, inputs=[tensor])
    return stub.ModelInfer(request, timeout=30)
```

```sh
"$py" -I clients/python/embedding_smoke.py "$addr" "$model" "$text"
```

### Java

In the [Java program](../../clients/java/src/test/java/ai/pipestream/turboembed/EmbeddingSmoke.java)
it's `copyFromUtf8`. Look for the shape again.

```java
static ModelInferResponse infer(GRPCInferenceServiceBlockingStub stub,
                                String model, List<String> texts) {
    var contents = InferTensorContents.newBuilder();
    for (String text : texts) {
        contents.addBytesContents(ByteString.copyFromUtf8(text));
    }
    var tensor = ModelInferRequest.InferInputTensor.newBuilder()
            .setName("texts").setDatatype("BYTES").addShape(texts.size())
            .setContents(contents);
    var request = ModelInferRequest.newBuilder()
            .setModelName(model).addInputs(tensor).build();
    return stub.withDeadlineAfter(30, TimeUnit.SECONDS).modelInfer(request);
}
```

Compile against the jar you just made. These commands use the Linux
and macOS class path separator.

```sh
cp="target/proto-stubs-dist/turboembed-grpc-0.1.0.jar:$(cat clients/java/build/proto-stubs/smoke.classpath)"
javac --release 17 -encoding UTF-8 -cp "$cp" -d target/lesson-classes \
  clients/java/src/test/java/ai/pipestream/turboembed/EmbeddingSmoke.java
java -cp "target/lesson-classes:$cp" ai.pipestream.turboembed.EmbeddingSmoke \
  "$addr" "$model" "$text"
```

## Where does the row go?

Suppose you have a million passages. Save each row with the passage
it came from. A query needs one new vector. Use the same model and
width you used for the index and follow the model's instructions for
query and passage prompts. A different model can give you 256 numbers
that mean something quite different.

Try the local checks for these three recipes. They use small test
models and need no running database.

```sh
cargo test -p turbo-example-pgvector
cargo test -p turbo-example-qdrant
cargo test -p turbo-example-opensearch
```

- [pgvector](../../examples/pgvector/README.md) puts the row in a
  `vector` column. Find the other two searches in the SQL.
- [Qdrant](../../examples/qdrant/README.md) gives the dense and sparse
  vectors names. Which one uses eight-bit weights?
- [OpenSearch](../../examples/opensearch/README.md) uses a
  `knn_vector` field. Follow the candidates through the second call
  that reranks them and finds the words to highlight.

## Where to go next

1. Add `Un café à Zürich.` as a second argument after `"$text"`
   in Python and Java. In Rust add a second `--text` with that
   sentence. Now swap the sentences. Does the first number follow
   the first sentence?
2. Pick one recipe. If you changed the width of your vectors, where
   would you change the index definition? What would you need to
   embed again?

See [integration](../../docs/integration.md), the
[gRPC quickstart](../../docs/grpc-quickstart.md) and the
[HTTP/JSON reference](../../docs/http-json.md).
