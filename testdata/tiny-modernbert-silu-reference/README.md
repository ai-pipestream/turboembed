# tiny-modernbert-silu-reference

`tiny-modernbert-reference` with a SiLU gate in place of GELU: the
same small ModernBERT, the same weights, and the reference vectors the
upstream pipeline gives for it with `hidden_activation` `silu`, as
Granite Embedding R2 multilingual's ModernBERT gates. It is not a
bundle: `turbo-bundle` writes the manifest, from these files, on the
Rust side.

- `model/`: what `bundle/reference/tiny_modernbert.py` wrote with `silu`
  as its third argument. Every file but `config.json` is the GELU
  model's, byte for byte (the weights do not depend on the activation);
  `config.json` differs in `hidden_activation` alone.
- `recipe.json`: the recipe `turbo-bundle seal` made
  `testdata/tiny-modernbert-silu-bundle` from (`testdata/README.md`):
  the GELU recipe with the model id `turboembed/tiny-modernbert-silu`,
  `ACTIVATION_SILU`, the commit that added `silu` to the script, this
  `config.json`'s hash and the image below.
- `cases.json`: the GELU fixture's, unchanged.
- `reference.safetensors`, `produced_by.json`: what `reference.py` wrote
  for those cases, in the GELU fixture's layout: `ids` [9, 64] I32
  (padded with the pad id), `lengths` [9] I32, `embeddings` [9, 32] F32,
  mean pooled over every token of the row, not normalized; one text at
  a time, and checked against batches of 8.

## Geometry

The GELU fixture's (its README), but for the gate: `Wo(silu(Wi[0..48] x)
* Wi[48..96] x)`, with `silu(x) = x * sigmoid(x)`. The tensors and their
names and shapes are the GELU fixture's.

`model.safetensors` is 270120 bytes, SHA-256
`93492f80652a76ed18e2c1fc7c4cf82c8afe6f0812c757aaeb1dd8d9fdbd9f5e`
(the GELU fixture's); `config.json` has SHA-256
`8ce1de3715d5287ebaad6ae3933533844304a786d79364f358fe3e206c372a9d`;
`reference.safetensors` is 3700 bytes, SHA-256
`b704b13928715c1c4aef3b4cc34652497a6493cde46d7f16da8470e8f1994989`.

## Making it again

From the repository root, with `W` an empty directory and the image built
from `bundle/reference` (`docker build -t turbo-reference bundle/reference`):

```
cp testdata/tiny-bpe/tokenizer.json testdata/tiny-modernbert-silu-reference/cases.json $W/
docker run --rm --network none --user $(id -u):$(id -g) -e HOME=/tmp \
    -v $PWD/bundle/reference:/scripts:ro -v $W:/w --entrypoint python \
    turbo-reference@sha256:6490118573a3ac00aec6d905e36c10db3b9311876ec31b40b97d53d73e8f5350 \
    /scripts/tiny_modernbert.py /w/tokenizer.json /w/model silu
docker run --rm --network none --user $(id -u):$(id -g) \
    --mount type=bind,src=$W/model,dst=/model,readonly --mount type=bind,src=$W,dst=/work \
    turbo-reference@sha256:6490118573a3ac00aec6d905e36c10db3b9311876ec31b40b97d53d73e8f5350 \
    /model /work/cases.json /work/reference.safetensors /work/produced_by.json
```

The image is a later build of `bundle/reference` (transformers 5.17.0,
sentence-transformers 6.1.0, torch 2.14.0, CPU); the digest above is
its id under Docker's containerd image store. The same two steps
without `silu` in this image give the GELU fixture's `model/` and
`reference.safetensors` byte for byte.
Made for this repository, under its licence (the tokenizer was trained
here too, `testdata/README.md`).
