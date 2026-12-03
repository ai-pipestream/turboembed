# Migrating the open-span dev thresholds

The three raw hold-out groups for each of small-v2.5 and medium-v2.5 used
the native CPU package. The converter recognizes each v1 file by its full
byte SHA-256 and binds its v2 copy to the producer identified in the paired
dev receipt. From the repository root, run once per file into a fresh directory:

```sh
records=trainer/recipes/records/open-span-2053
for model in small-v2.5 medium-v2.5; do
  for group in g1-location g2-vis-sci g3-clothing; do
    name="$model-$group-dev"
    cargo run --locked --offline -p turbo-trainer-recipes --example migrate_gliner_calibration -- \
      "$records/$name-thresholds.json" "runs/$name-v2" || exit 1
  done
done
```

Six dev fits used an external CUDA encoder. Each receipt's `command` records
the original package, bundle path, publisher dev split, hold-out labels,
guidelines when used, and fitting settings:

| Package and prompts | Original dev commands |
| --- | --- |
| NuNER, raw labels | [location](nuner-g1-location-dev.json), [VisualWork and Scientist](nuner-g2-vis-sci-dev.json), [Clothing](nuner-g3-clothing-dev.json) |
| NuNER, aliases | [VisualWork and Scientist](nuner-aliases-g2-vis-sci-dev.json) |
| Small v2.5, aliases | [VisualWork and Scientist](small-v2.5-aliases-g2-vis-sci-dev.json) |
| Small v2.5, held-out guidelines | [VisualWork and Scientist](small-v2.5-held-guidelines-g2-vis-sci-dev.json) |

Those receipts omit the external bundle manifest digest required by v2.
To bind historical thresholds, recover the original manifest bytes or digest
authenticated against that dev run. Otherwise, use the corresponding command
with a v2 evaluator, the intended sealed bundle, the evaluator build commit for
`--commit`, and a fresh `--out` directory. Preserve the recorded corpus files,
`--split dev --calibrate`, and prompt settings. Keep the new calibration,
receipt and bundle manifest digest together. Evaluation with an external
bundle requires calibration with that same bundle, including when a historical
test consumed thresholds fitted on CPU.
