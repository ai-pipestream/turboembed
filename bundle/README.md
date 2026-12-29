# turbo-bundle

Makes a model bundle (`docs/bundle.md`) from a recipe, and checks a
bundle the way a machine loading it does.

A recipe is the manifest without `files`, plus the upstream files to
fetch at `model.source.commit`, and `local`: files that come with the
recipe, beside it in `recipes/`, each pinned by SHA-256. `recipes/`
holds one per model.

```
docker build -t turbo-reference bundle/reference
docker image inspect --format '{{.Id}}' turbo-reference
# put turbo-reference@<that id> in the recipe's reference.produced_by.container
cargo run -p turbo-bundle -- make bundle/recipes/all-minilm-l6-v2.json upstream/ all-minilm-l6-v2/
```

`make` runs, in order:

1. **fetch**: every upstream file at the commit (or at its own
   `repository` and `commit`, when the file comes from a base model's
   repository), checked against its pinned SHA-256 where the recipe gives
   one. Each file's hash is printed.
2. **stage**: the files the bundle carries are copied to their bundle
   paths: the fetched ones, and the recipe's `local` files, each checked
   against its pinned hash.
3. **reference**: the upstream pipeline runs in the pinned container,
   with no network, on the fetched files: fp32 on CPU, one text at a time.
   It writes the reference ids and vectors, and reports what ran. It
   first loads the encoder again with transformers' loading report and
   stops on any missing, misshapen or unused tensor (an unused task head
   beside the encoder, such as a masked-LM head, is allowed), so a
   tensor the model renamed is never left at its random start. Python
   runs here and in the next step, in the pinned containers. `seal`
   (below) does not run Python. It copies files a container already
   wrote, and the report that names that image.
4. **convert**: each artifact whose `produced_by` the recipe gives is
   made from the artifact it names, with no network, twice:
   - an F16 ONNX file (`produced_by` names only `from`), in the reference
     container, by `onnx_f16.py`, run with `--entrypoint python`. An image
     built before `onnx_f16.py` was added to it cannot; build it again and
     pin the new id.
   - raw weights as safetensors (`produced_by` names `upstream`, a
     PyTorch checkpoint or a sharded checkpoint's index among the upstream
     files, fetched and not carried, its shards among them too, and may
     name `dtype`, `container` and `tied_left_out`), in
     `container` or the reference container, by `bin_to_safetensors.py`:
     every tensor as stored, for a model whose repository ships no
     safetensors file. Tied keys are each written with their own bytes;
     a key `tied_left_out` lists, an alias the tensor names never read,
     is left out once the script finds it tied to a key it writes. An
     image whose script predates this refuses a tied checkpoint and an
     index; build it again and pin the new id. `test_bin_to_safetensors.py`
     runs in the reference image, and in CI under its pinned torch,
     safetensors and numpy whenever the bundle tool's tests run, with
     `test_import_round_trip.py`, which makes the weights of a tied
     checkpoint's import again from the recipe it derives.
   - a static-shape OpenVINO IR for the npu backend (`produced_by` names
     `from`), two files, the xml then its weights, in the reference
     container, by `onnx_to_openvino_ir.py`: the export's inputs reshaped
     to the artifact's `fixed_batch` and `fixed_seq`, weights compressed
     to FP16, the hidden-state Result converted to FP16 (that port is
     what `--outputs_precisions` copies), and ScaledDotProductAttention
     lowered so the highest layer opset is at most 11 (the cap the Arrow
     Lake driver reports). An `INPUT_EMBEDDINGS` IR is the same
     conversion after the Hailo cut: `word_rows` and `attn_bias`,
     checked against the export on CPU before it is saved. If the recipe
     stages several local JSONL files, set `produced_by.calibration`
     to the staged path of the one used for this check. The texts are
     staged for the check only: the sealed bundle carries them when a
     HEF names them as its `inputs`, and not otherwise. An image
     built before that script was added to it cannot; build it again and
     pin the new id (docs/npu.md).
   - a HEF for a Hailo device (`produced_by` names `from`, `container` and
     `inputs`, and may name `compiler_optimization`, `a16` and `outliers`), in
     the Dataflow Compiler container that `container` pins, by
     `bundle/hailo/hef_compile.py`: the export is cut at the
     word-embedding gather and the attention mask, quantized to 8 bits on
     the calibration texts `inputs` names, and compiled for `target` at a
     frame of `fixed_seq` tokens. Layer kinds in `a16` use 16-bit activations
     and weights. The MiniLM Hailo-10H recipe names `ew_add` and
     `normalization`. `outliers` `"split"` is for an encoder with a few
     neurons so loud that an 8-bit range which holds them rounds the
     others away: it gives them small layers of their own at 16 bits
     (`bundle/hailo/outliers.py`), and has the residual adds and the
     normalizations at 16 bits too, so `a16` need not name them. The
     compile checks that the graph still computes the export's states.
     `compiler_optimization` `"max"` has the
     compiler search for the fastest allocation of the graph on the
     device instead of the first that fits: the same weights and
     quantization, a HEF that runs faster, and a compile many times
     longer. The compiler cannot be redistributed, so its image is built
     locally; `bundle/hailo/Dockerfile` (Hailo-10H) and
     `bundle/hailo/Dockerfile.hailo8` (Hailo-8, Hailo-8L) say how.
     Both image builds run real ONNX Runtime comparison regressions.
     The comparison requires a nonempty calibration set, exact
     `[1, fixed_seq, hidden]` outputs, and finite hidden states on every
     kept position. A classifier's logits are not encoder hidden states.
     Rebuild and pin the image to use an updated comparison script;
     existing recipe image digests retain their original script.
5. **seal**: `files` is filled with each named file's size and SHA-256,
   the reference's and each converted artifact's `produced_by` with what
   its container reported and the image it ran in (and for a conversion,
   whether the two runs gave the same bytes), and the manifest goes through the core's parser before
   it is written. For staged sealing, save the compiler diagnostic beside the HEF
   as `<file>.report.json`. Keep its reported calibration SHA-256, target,
   sequence length, head count, compiler optimization, `a16` and `outliers`
   settings.
   Add `container` with the image name and digest actually used, which must
   match the recipe.
   Add `reproducible` from two builds with the same image, inputs and settings:
   use `true` if their HEF bytes match and `false` if they differ. If either
   the image identity or the comparison is unavailable, obtain that evidence
   before sealing.
6. **verify**: the core opens the bundle (loader rules 1 to 5, so its
   tokenizer must give the reference's ids exactly), every listed file is
   checked by size and hash, nothing unlisted is in the directory, and
   every reference vector is finite, non-zero and, when the bundle says
   `NORMALIZE_L2`, of unit length.

`turbo-bundle verify <dir>` runs step 6 alone.

`turbo-bundle distill <recipe.json> <base-bundle-dir> <bundle-dir>`
makes a static model (docs/static.md) from a sealed bundle of its base
model instead: the base encoder, run by the library on the CPU, embeds
every vocabulary entry, the rows are reduced by PCA and weighted by
Zipf's law, the tool writes the reference from the table, and the
bundle is sealed with the quality it measured against the base model.
`recipes/all-minilm-l6-v2-static.json` and
`recipes/bge-base-en-v1.5-static.json` are the two recipes. A static
bundle, distilled or made from a potion model, is made with no
container: the tool writes its reference itself.

`turbo-bundle seal <recipe.json> <upstream-dir> <bundle-dir>` does
steps 2 and 5 without starting a container. The reference file and a
report that names the image that wrote it must already be in the
bundle, copied from a bundle this pin already sealed. An OpenVINO IR
the recipe converts must already be there too, with the report the
container wrote (docs/npu.md). That report's `container` is the image.
`container` `host` is refused, and so is a report that does not say
whether the conversion is reproducible. A conversion whose files are
absent is left out of the manifest. This tree does not carry a sealed
reference output to copy. The model's weights are not in the
repository.
