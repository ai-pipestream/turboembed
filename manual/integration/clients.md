---
title: Clients and integration
summary: Your client got 1,024 bytes back. Read them right, read them wrong on purpose, then make the call in Rust, Python and Java.
time: 15 min
needs: task embed
---

# Clients and integration

You've written a client. It sends a sentence, and numbers come back. How do
you know they're the right numbers? Click **Run**, with `potion-base-8M` if
you have it.

```turbo run clients
text: A red kite flew over the hill.
caption: One text gives one row. Its first four bytes, read from the last to the first, are -0.081742.
image: figures/client-bytes.webp
```

## Bytes and a shape

A vector travels as bytes. There are no commas and no brackets, only 1,024
bytes in a row and a **shape** that says how to read them: `[1, 256]`, one
row of 256 numbers. Each number is a **float** of four bytes.

Two things go wrong here again and again, so let's do both on purpose.

**The wrong order.** The four bytes come with the smallest part first,
which is called **little-endian**. Most computers store numbers that way,
and a program that expects the opposite gets nonsense without any error.
The last frame shows you what kind of nonsense: the `e+31` means a 7 with
31 more digits behind it. In a vector from this model you'd expect
something between -1 and 1.

Now point at the four bytes. Make the first one higher by one and you
don't see it, not even in the sixth place. Do that to the last one and
-0.081742 becomes -0.326969, four times as much. So that's what "smallest
part first" means.

**The wrong cut.** Add a second sentence on a line of its own. Before you
run it: how many bytes will come back, and what will the shape be?

It's `[2, 256]` and 2,048 bytes. They still arrive in one piece, and it's
your program that has to cut after 1,024. If you read all of it as one
vector, you get 512 numbers that belong to nobody. No error there either.

The line under the picture is what the programs below print. Compare it
with your own client. One matching number doesn't prove that the other 255
are right, so check the last one as well. It's in the table.

## The same request three times

Open **Show the call**. Look for `texts`, `BYTES` and the shape of the
input. That one counts texts. Each text is one string of UTF-8 bytes,
however many bytes it takes to spell it.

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

If you ask for a model the server doesn't have, the call ends with the
status `NOT_FOUND` and the name you gave, in all three languages. Try it
once, so that you know the message when you meet it at two in the morning.

## Where does the row go?

Into an index, most of the time. Say you have a million passages. You make
a row for each and save it next to its passage. When somebody searches,
you make one more row, for the question, and look for the rows closest to
it.

Use the same model for both. Another model may give you 256 numbers too,
and the index will take them without complaint. They mean something else,
and every answer will be wrong in a believable way. The same goes for the
[prompts](../vectors/prompts-pooling-widths.md) that some models want in
front of a question.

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

1. Run two sentences, then swap them. Does the first number follow its
   sentence? In Rust the second sentence is another `--text`. In Python and
   Java it's another argument after `"$text"`.
2. Send a sentence with letters like é or 語. The bytes of the request grow.
   Does the reply?
3. Pick one of the three recipes. If you cut your vectors from 256 numbers
   to 64, what would you have to change, and what would you have to embed
   again?

See [integration](../../docs/integration.md), the
[gRPC quickstart](../../docs/grpc-quickstart.md) and the
[HTTP/JSON reference](../../docs/http-json.md).
