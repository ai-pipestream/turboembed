# Bundles

A bundle is a directory: a manifest, the model's weights and artifacts,
its tokenizer, and the reference vectors every backend is checked
against, each file pinned by size and SHA-256 ([../bundle.md](../bundle.md)).
The library loads a bundle and never fetches or converts anything.
Bundles go under `models/` in a checkout, which git ignores.

## Prebuilt bundles

The repository's GitHub releases page carries sealed bundles as
prereleases, each split into parts under 90 MiB:

| Release tag | Bundles | Artifacts |
|---|---|---|
| `minilm-npu-token-ids-f16-febfed530b66` | all-MiniLM-L6-v2 | `weights-f32`, `onnx-f32`, `onnx-f16`, `openvino-f16`, `openvino-embeddings-f16`; no HEF |
| `bge-npu-token-ids-f16-ab1d3d9` | bge-small-en-v1.5, bge-base-en-v1.5, bge-large-en-v1.5 | `weights-f32`, `onnx-f32`, `onnx-f16`, `openvino-f16` |

`weights-f32` runs on the CPU, CUDA, Intel GPU and Metal backends;
`openvino-f16` on the Intel NPU. Each release's notes list every part's
SHA-256 and the rejoined archive's. For the MiniLM bundle:

```
mkdir -p models/download models/bundles/all-minilm-l6-v2
cd models/download
tag=minilm-npu-token-ids-f16-febfed530b66
for part in z01 z02 zip; do
    curl -fLO "https://github.com/ai-pipestream/turboembed/releases/download/$tag/$tag.$part"
done
sha256sum $tag.*                       # compare with the release notes
zip -s 0 $tag.zip --out minilm-full.zip
unzip -q minilm-full.zip -d ../bundles/all-minilm-l6-v2
cd ../..
cargo run --release -p turbo-bundle -- verify models/bundles/all-minilm-l6-v2
```

Keep every part in one directory before `zip -s 0`. The BGE archives
are named `<model>-npu-sealed.z01` and so on, and unzip into a directory
of that name (`bge-small-en-v1.5-npu-sealed/`), which is the bundle
directory. `verify` opens the
bundle as the library does, checks each file's size and hash, refuses
any file the manifest does not list, and checks the reference vectors.
Then run conformance on the machine's device (each setup's page).

## Making a bundle

`turbo-bundle` makes a bundle from a recipe in `bundle/recipes/`: it
fetches the model's files from Hugging Face at the commit the recipe
pins, runs the upstream pipeline in a pinned container to write the
reference vectors, converts the artifacts the recipe asks for in the
same container, and seals and verifies the result. Python runs only
inside the containers; `turbo-bundle` itself is Rust.

### Prerequisites

- Docker, with the user able to reach the daemon. The tool calls the
  `docker` command (Docker Desktop on macOS and Windows works).
- Network access to huggingface.co for the fetch.
- For a HEF: an x86_64 machine and Hailo's Dataflow Compiler wheel
  ([hailo-10h.md](hailo-10h.md)).

```
scripts/setup/bundle-tool.sh                   # check
scripts/setup/bundle-tool.sh --install         # build the reference image and print the pin
scripts/setup/bundle-tool.sh --hailo           # check for the Dataflow Compiler too
```

### The reference image

The recipes pin the reference image by id, as
`turbo-reference@sha256:<id>` in `manifest.reference.produced_by.container`,
so a bundle records exactly which image wrote its reference. An image
built on another machine has another id, so build it and pin your own:

```
docker build -t turbo-reference bundle/reference
docker image inspect --format '{{.Id}}' turbo-reference
```

`bundle/reference/Dockerfile` installs Python 3.12 and the packages in
`bundle/reference/requirements.txt` (sentence-transformers,
transformers, CPU torch, onnx, OpenVINO and the rest, each at a fixed
version). Put the printed id into a copy of the recipe:

```
mkdir -p models/recipes
cp bundle/recipes/bge-small-en-v1.5.json models/recipes/
# edit models/recipes/bge-small-en-v1.5.json:
#   "container": "turbo-reference@sha256:<the id printed above>"
```

The builder reads each file of the recipe's `local` list beside the recipe.
Copy those files from `bundle/recipes/` into the same directory. The three
BGE v1.5 recipes (`bge-small-en-v1.5.json`, `bge-base-en-v1.5.json` and
`bge-large-en-v1.5.json`) list the first of these, the two MiniLM recipes
all three:

- `all-minilm-l6-v2.calibration.jsonl` for the OpenVINO cut
- `all-minilm-l6-v2.hailo8-calibration.jsonl` for Hailo-8 and Hailo-8L
- `bge-base-en-v1.5.hailo10h-calibration.jsonl` for Hailo-10H

### Make

```
cargo run --release -p turbo-bundle -- make --accept-terms \
    models/recipes/bge-small-en-v1.5.json models/upstream/bge-small-en-v1.5 models/bundles/bge-small-en-v1.5
```

BGE v1.5 was fine-tuned on data that includes MS MARCO, whose terms
allow non-commercial use only, so its recipe carries that notice and
`make` asks for `--accept-terms` unless the zoo's acceptance file
already holds MS MARCO's terms for `$USER` (docs/zoo.md).

`make` refuses a bundle directory that already holds a manifest. Every
container runs with no network. Each conversion runs twice, and the
manifest records whether the two runs gave the same bytes.

The MiniLM recipe, and the `-hailo` builds of bge-small and bge-base,
also list the Hailo HEFs, whose containers are
built from the Dataflow Compiler. Without that image `make` stops when
it reaches the HEF, after the other conversions. To make the MiniLM
bundle without a HEF, delete the `hef-*` artifacts from your copy of
the recipe. Its `local` list can stay as it is, with every file it names
still beside the recipe: a file that no artifact reads is left out of the
bundle.

### Other commands

| Command | What it does |
|---|---|
| `turbo-bundle fetch <recipe> <upstream-dir>` | Fetch only. A file already there is kept when its hash matches the pin. Writes `turbo-fetch.json`, where the files came from and their hashes. A model with terms beyond its licence needs `--accept-terms`, here and in `make`; a licence the user (`$USER`) already accepted in the zoo's acceptance file (`$TURBO_ZOO_HOME`, docs/zoo.md) needs no flag, and the flag records it there. |
| `turbo-bundle catalogue` | The models `make` and `fetch` take by name instead of a recipe path, with their licences. |
| `turbo-bundle reference <recipe> <upstream-dir> <bundle-dir>` | Everything `make` does after the fetch: the offline path, for an upstream directory filled another way. |
| `turbo-bundle seal <recipe> <upstream-dir> <bundle-dir>` | Stage and seal with no container, from a reference and conversion reports a container already wrote into the bundle directory (see [../../bundle/README.md](../../bundle/README.md)). |
| `turbo-bundle verify <bundle-dir>` | Check a bundle as the library loads it. |
| `turbo-bundle import <checkpoint-dir> <bundle-dir>` | Make a bundle from a fine-tuned checkpoint directory with no recipe and no container (below). |

`fetch` and `make` are the only commands that use the network. A file
the host answers with 429 Too Many Requests or 503 Service Unavailable,
as Hugging Face does while a client is over its request rate, is asked
for again, up to four tries in all, after the wait the answer's
`Retry-After` gives (at most two minutes) or else after 5, 10 and 20
seconds. Any other error stops the fetch at once.

### Importing a checkpoint

`turbo-bundle import` makes a bundle from a checkpoint directory as
transformers' `save_pretrained` or sentence-transformers' `save` writes
one, such as a model fine-tuned in-house, with no hand-written recipe:

```
cargo run --release -p turbo-bundle -- import --license Apache-2.0 \
    models/checkpoints/my-encoder models/bundles/my-encoder
```

The families are the ones the core runs: BERT, RoBERTa and XLM-RoBERTa,
ModernBERT, nomic-bert and DeBERTa-v2 (DeBERTa-v3's shared-key
profile). Every manifest field comes from a file, and a value no file
states and no flag gives is an error naming it:

- `architecture` from `config.json`, read as the seal reads a recipe's:
  a key whose value no kernel computes (another activation, a relative
  position scheme, a bias ModernBERT does not have) is refused by name.
  Task heads (`...ForSequenceClassification` and the like) and decoders
  are refused. DeBERTa-v2 is read by the reader the seal checks a
  DeBERTa recipe with, which refuses by name each switch the DeBERTa
  kernels do not compute (`share_att_key`, `position_biased_input`,
  `norm_rel_ebd`, `pos_att_type`, `conv_kernel_size` and the like).
  `turbo-bundle deberta-convert` still makes the separate encoder
  package GLiNER2 loads ([../deberta.md](../deberta.md)).
- `tokenizer` from `tokenizer.json` (the fast tokenizer's file; a
  checkpoint without one is refused), the role tokens from
  `tokenizer_config.json`, `special_tokens_map.json` and `config.json`'s
  `pad_token_id`, each under the id and flags `tokenizer.json` gives it.
  `--mask-token` names a mask token no file names (xlm-roberta-base).
- for DeBERTa-v2, `tokenizer` from `spm.model` whenever the checkpoint
  has one, carried unchanged and run as SentencePiece runs it: the block
  `turbo-bundle deberta-convert` writes. Published DeBERTa-v3
  checkpoints ship only `spm.model`, and `save_pretrained` writes it
  beside `tokenizer.json`, which is then never read: the `tokenizer.json`
  transformers converts for DeBERTa-v3 strips the text before the
  character map, an order SentencePiece does not run, and without
  `spm.model` it is refused. What DeBERTa's tokenizer does besides
  SentencePiece is refused by name: `do_lower_case` or `split_by_punct`
  true, a role token that is not the model's piece, and an added token
  that is not one of its pieces, except the mask token, which an
  embedding never writes. As in SentencePiece, a special token written
  in the text is its characters, not the token.
- `embed` from the sentence-transformers files: `modules.json` must be
  Transformer, Pooling and optionally Normalize (a Dense or other module
  is refused), one pooling mode of `cls`, `mean` or `lasttoken`,
  `max_seq_length`, and the `query` and `document` prompts of
  `config_sentence_transformers.json`. Without `modules.json`,
  `--pooling` and `--normalize` are required. A flag that contradicts a
  file is refused, a prefix flag included (a flag fills a prompt the
  files leave out). `max_seq` falls back to the tokenizer's
  `model_max_length` and then the position table; `max_batch` is
  `65536 / max_seq`, at most 64, unless `--max-batch` gives it.
- the weights from `model.safetensors`, a sharded
  `model.safetensors.index.json`, `pytorch_model.bin` or a sharded
  `pytorch_model.bin.index.json`, read as data (pickles run no code).
  A single F32 safetensors file with a padded header is carried
  unchanged; anything else is written again as one F32 file, F16 and
  BF16 widened exactly, and its `produced_by` names the source. The
  tensor names are found from the word embedding table, under any
  prefix a task class adds (`bert.`, `roberta.`, `model.`,
  `deberta.`). Tied weights, two keys of a `pytorch_model.bin` over one
  storage (a masked-LM decoder tied to the word embeddings), are
  written once: an alias no tensor name reads is left out, and
  `produced_by` names it and the key kept. The derived recipe's
  `produced_by.tied_left_out` lists the same aliases, so `make` leaves
  them out too, from a sharded checkpoint's index as from one file. An
  index's `metadata.total_size` must count each storage once (as
  `huggingface_hub` writes it) or every tensor's own bytes (as older
  writers did). A tie none of whose keys is
  read keeps every key, each with its own bytes, as safetensors cannot
  share them. `turbo-bundle torch-convert` and the sharded merge keep
  every key, since they cannot know which one a bundle reads.
- the licence from `--license`, or the model card's (`README.md` front
  matter) when the zoo knows it. A refused licence is refused. An
  unknown or unstated one makes the bundle `LicenseRef-RestrictedPublic`:
  local-only, never redistributed, and the import says so.

The reference is this library's own answer on its CPU device at F32,
for the standard cases and one longer than `max_seq`, and its
`produced_by` says so (`tool` `turbo-bundle import`, `reproducible`
false): it guards the bundle against drift on other devices, but it is
not the upstream framework's answer, which only `make` writes. The
bundle is staged beside `<bundle-dir>` and moved there once it seals
and verifies, so a refused import writes nothing; `<bundle-dir>` must
be absent or empty, and `<bundle-dir>.recipe.json` absent. The derived
recipe, with the SHA-256 of every file read, is written to
`<bundle-dir>.recipe.json` before the bundle moves into place.

On the small BERT, ModernBERT, nomic-bert and DeBERTa checkpoints in
testdata the import gives the hand-sealed bundles' manifests, with
vectors within 1e-5 of the upstream pipeline's, and the registered
encoders' checkpoint files give their recipes' manifests field by field
(`bundle/tests/import.rs`). The small DeBERTa's hand-sealed tokenizer is
WordPiece; with a SentencePiece model in DeBERTa-v3's piece layout in
its place, it imports with `deberta-convert`'s tokenizer block
(`bundle/tests/import/spm.rs`).

## Recipes

| Recipe | Model | `max_seq` | Artifacts besides `weights-f32` and `onnx-f32` |
|---|---|---|---|
| `all-minilm-l6-v2.json` | sentence-transformers/all-MiniLM-L6-v2 | 256 | `onnx-f16`, `openvino-f16`, `openvino-embeddings-f16` (NPU), `hef-hailo10h-s128`, `hef-hailo8-s128` and `hef-hailo8l-s128` (Hailo-10H, Hailo-8 and Hailo-8L) |
| `bge-small-en-v1.5.json` | BAAI/bge-small-en-v1.5 | 512 | `onnx-f16`, `openvino-f16`, `openvino-embeddings-f16` (NPU) |
| `bge-base-en-v1.5.json` | BAAI/bge-base-en-v1.5 | 512 | `onnx-f16`, `openvino-f16`, `openvino-embeddings-f16` (NPU) |
| `bge-large-en-v1.5.json` | BAAI/bge-large-en-v1.5 | 512 | `onnx-f16`, `openvino-f16`, `openvino-embeddings-f16` (NPU) |
| `bge-small-en-v1.5-hailo.json` | BAAI/bge-small-en-v1.5 | 512 | `onnx-f16`, `openvino-f16` (NPU), `hef-hailo10h-s128`, `hef-hailo8-s128` and `hef-hailo8l-s128` |
| `bge-small-en-v1.5-hailo-s256.json` | BAAI/bge-small-en-v1.5 | 512 | `onnx-f16`, `openvino-f16` (NPU), `hef-hailo10h-s256` |
| `bge-base-en-v1.5-hailo.json` | BAAI/bge-base-en-v1.5 | 512 | `onnx-f16`, `openvino-f16` (NPU), `hef-hailo10h-s128`, `hef-hailo8-s128` and `hef-hailo8l-s128` |
| `dslim-bert-base-ner-hailo.json` | dslim/bert-base-NER | 512 | `hef-hailo10h-s128` |
| `bge-m3.json` | BAAI/bge-m3 | 512 | `onnx-f16`; the weights are converted from the PyTorch checkpoint |
| `bge-m3-8192.json` | BAAI/bge-m3 | 8192 | the same, at `max_batch` 8 |
| `modernbert-base.json` | answerdotai/ModernBERT-base | 8192 | none (`weights-f32` only, the upstream F32 safetensors); the masked-language-model checkpoint, served as mean pooling of `final_norm`'s output: a conformance target and a base for heads, not a trained embedding |
| `nomic-embed-text-v1.5.json` | nomic-ai/nomic-embed-text-v1.5 | 8192 | none (`weights-f32` only); trained to 2048 tokens and served to 8192 with the unscaled rotary table, as upstream's `n_positions` gives and text-embeddings-inference serves it (the model card's long-context example instead loads it with `rotary_scaling_factor=2`, an NTK-scaled table this bundle does not build, so vectors past 2048 tokens follow the unscaled model); prefixes `search_query: ` and `search_document: `; not normalized, as its `modules.json` has no Normalize module (ask for L2 at run time) |

A HEF takes the frame its name gives: `s128` is 128 tokens and `s256` 256,
whatever the recipe's `max_seq` ([../hailo.md](../hailo.md)).

The two rotary recipes are made by path. The CPU, CUDA, Level
Zero and Metal backends run both families (docs/cpu.md, docs/cuda.md,
docs/levelzero.md, docs/metal.md), and the bundles' reference vectors are their conformance
target: on CUDA both pass at MODEL and FASTEST (docs/receipts/cuda-1461/).
Their references carry cases of 6827 and 7051 tokens and one cut at
8192, and a case that meets ModernBERT's added tokens. nomic's recipe
carries a notice for its fine-tuning data (MS MARCO), so `fetch` and
`make` need `--accept-terms` (docs/licences.md).

The ONNX files are for the reference programs and the converters; the
library never executes them.

### The potion static models

`bundle/recipes/potion/` pins the nine potion models, and
`make` and `fetch` take each by name:

```
cargo run --release -p turbo-bundle -- catalogue
cargo run --release -p turbo-bundle -- make \
    minishlab/potion-base-8M models/upstream/potion-base-8M models/bundles/potion-base-8M
```

Each is fetched from its Hugging Face repository at a pinned commit, each
file checked against its SHA-256, only when a command names it. No
container runs: the tool writes the reference itself (docs/static.md).
`potion-retrieval-32M` was fine-tuned on MS MARCO, whose terms allow
non-commercial use only, so it is fetched only with `--accept-terms`.
