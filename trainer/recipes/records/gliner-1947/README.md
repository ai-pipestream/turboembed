# GLiNER Mixed-Corpus Evaluation Receipts (#1947)

Committed receipts for mixed-corpus (`wnut17,multiconer2-en`, 39 labels)
zero-shot evaluation with held-out schema
`location,VisualWork,Scientist,Clothing`:

- `small-v2.5-dev.json`, `small-v2.5-dev-thresholds.json`, `small-v2.5-test.json`:
  `gliner-community/gliner_small-v2.5` via `eval-gliner` at `e7b0ad4cf`
- `medium-v2.5-dev.json`, `medium-v2.5-dev-thresholds.json`, `medium-v2.5-test.json`:
  `gliner-community/gliner_medium-v2.5` via `eval-gliner` at `e7b0ad4cf`
- `gliner2-base-v1-dev.json`, `gliner2-base-v1-dev-thresholds.json`, `gliner2-base-v1-test.json`:
  `fastino/gliner2-base-v1` via `eval-gliner2`

Provenance note: the GLiNER2 receipts (`gliner2-base-v1-dev.json` and
`gliner2-base-v1-test.json`) record `"commit": "e7b0ad4cf"`; they were made
with `eval-gliner2` as this change adds it, on the tree of `e7b0ad4cf`.

## Using the v1 thresholds

Both evaluators now require a model-bound v2 file for `--thresholds`. From the
repository root, these offline commands write `thresholds.json` to fresh
directories. The converter checks the original file's full SHA-256 and uses
the model identity from its published dev receipt. In this directory, only the exact
bytes of these two files qualify, including line endings.

```sh
records=trainer/recipes/records/gliner-1947
cargo run --locked --offline -p turbo-trainer-recipes --example migrate_gliner_calibration -- \
  "$records/small-v2.5-dev-thresholds.json" runs/small-v2.5-cpu-v2
cargo run --locked --offline -p turbo-trainer-recipes --example migrate_gliner_calibration -- \
  "$records/gliner2-base-v1-dev-thresholds.json" runs/gliner2-base-v1-v2
```

The small dev run used the CPU package alone. Its test run consumed those
thresholds with an external CUDA bundle. The converted file belongs to the
CPU package. To evaluate small with an external bundle, fit a fresh calibration
on dev with that same bundle. GLiNER2 base used the native CPU package for
both runs.

The medium dev run used an external CUDA bundle. Its receipt identifies the
GLiNER package and the bundle path, but omits the bundle manifest digest that
v2 includes in the model identity. Historical migration would require the
original manifest bytes or digest authenticated against that dev run. To make
a new calibration for the intended sealed bundle, use the original recorded
publisher dev splits, hold-out labels and fitting settings with a v2 CUDA build:

```sh
turbo-train-head eval-gliner --corpus wnut17,multiconer2-en \
  --dir corpora/emerging_entities_17,corpora/multiconer2023 \
  --package gliner/medium-v2.5 --encoder-bundle bundles/medium-v2.5-encoder \
  --device cuda --hold-out location,VisualWork,Scientist,Clothing \
  --split dev --calibrate --threshold 0.8 --threads 4 --out runs/medium-v2.5-dev-v2
```

Run from the source revision used to build the evaluator, or supply that SHA
with `--commit`. Keep the new receipt, calibration and bundle manifest digest
together. Use the same package and bundle for subsequent evaluation.
