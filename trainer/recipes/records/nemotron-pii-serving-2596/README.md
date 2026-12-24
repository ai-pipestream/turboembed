# Nemotron PII serving comparison (#2596)

At each head's own calibration, the unreleased refit retains more city
subjects but loses one standalone person reading and misses a city on
memo 3. The paired CPU test uses the production `PiiTagger` and analyzer,
once head-only and once with the Places pack, at the same 0.50 threshold.

| Artifact | Manifest SHA-256 | Temperature |
| --- | --- | ---: |
| Catalog v1 | `19d3fb87daac08f0361390809b747af638bc2dbb93e447695c3f5609fc735b6d` | 1.093758 |
| Refit v2 | `dd73330bc8bef5bc0f1b9c7b6c004cfbf6713fa1dadcc03a6238a159b6ddc3b7` | 1.0807142 |

Set `TURBO_NEMOTRON_PII_BUNDLE` to the catalog bundle and
`TURBO_NEMOTRON_PII_REFIT_BUNDLE` to the refit bundle. The test checks
both manifest digests and supplies v2's dev-fitted temperature explicitly.
See the [catalog record](../nemotron-pii-1888) and [refit record](../nemotron-pii-names-2398).

```sh
cargo test --locked -p turbo-tagger --test pii_shared_name_sentences single_sentences -- --ignored --nocapture
```

## Exact-span readings

| Cases | Catalog head | Refit head | Catalog + Places | Refit + Places |
| --- | ---: | ---: | ---: | ---: |
| Eight originally reported city subjects | 0/8 | 6/8 | 0/8 | 7/8 |
| All 22 city sentences | 4/22 | 19/22 | 7/22 | 20/22 |
| 20 standalone person sentences | 10/20 | 9/20 | 10/20 | 9/20 |

The v2 training mix added 6,000 generated shared-name documents to the
publisher data used for v1. The generator's 48 shared names include the
target of 11/22 city probes (3/8 reported subjects) and 13/20 person
probes, counting both person sentences targeting Austin. The Santiago
probe and a training template also share the clause “flight to [name]
was delayed” with a different opening determiner. The generator excludes
the names of the three memos. See the [generator] and [probe definitions].

With Places, catalog to refit city hits increased from 2 to 10 on the
11 probes whose target is in the shared pool, and from 5 to 10 on the
other 11. Person hits on the corresponding groups changed from 8 to 7
of 13 and stayed at 2 of 7. These are descriptive slices of the same
42 cases, counted by joining the test output to the generator list by
target name. Pool membership only measures exposure to this generator.

| Person memo (true / false / missed cities) | Catalog head | Refit head | Catalog + Places | Refit + Places |
| --- | ---: | ---: | ---: | ---: |
| 1 | 12 / 12 / 1 | 12 / 12 / 1 | 13 / 4 / 0 | 13 / 4 / 0 |
| 2 | 5 / 2 / 3 | 6 / 3 / 2 | 8 / 5 / 0 | 8 / 3 / 0 |
| 3 | 4 / 2 / 4 | 4 / 3 / 4 | 8 / 5 / 0 | 7 / 4 / 1 |

The #2410 gate checks the with-Places bounds and retained city readings
on memos 1 and 2. The paired run also reports the head-only memo results
and memo 3. The missed city on memo 3 and the standalone person result
leave #2596 open.

## Frozen corpus scores

Historical training receipts report exact-span precision, recall and F1
on the same pinned Nemotron-PII test split using the decoded labels.
The paired serving run above evaluates different inputs and settings.

| Type | Gold spans | v1 P / R / F1 | v2 P / R / F1 |
| --- | ---: | ---: | ---: |
| All | 848,257 | 0.5299 / 0.7176 / 0.6096 | 0.5432 / 0.7180 / 0.6185 |
| city | 18,328 | 0.7012 / 0.7794 / 0.7382 | 0.6918 / 0.7699 / 0.7287 |
| company_name | 54,826 | 0.4792 / 0.6250 / 0.5425 | 0.4582 / 0.5777 / 0.5111 |
| last_name | 59,565 | 0.8907 / 0.8904 / 0.8905 | 0.8787 / 0.8958 / 0.8872 |

## Rejected dev-only pilots

| Candidate | Deciding evidence |
| --- | --- |
| Width 64 vs 128 | Full-dev city F1 fell from 0.7541 to 0.7507 and paired first-name F1 from 0.8594 to 0.8563. |
| 3,000 vs 6,000 synthetic rows | Full-dev surname F1 fell from 0.8270 to 0.8253. Paired city and first-name F1 fell by 0.0293 and 0.0321. |
| Four-role replacement | Four-role macro F1 rose by 0.0207, city F1 fell, and surname exact matches stayed at zero. |
| Matched overlay | Multiword surname matches fell from 108 to 103 of 198. Neutral particle false positives rose from 1 to 4 of 12. |
| City/person chooser | Neither direction met the calibration minimum of ten correct flips at 90% precision. The dev replay changed zero spans. |
| Catalog warm-start replay | Micro F1 was 0.6346 targeted vs 0.6344 matched control. Targeted replay lost city and company recall and first- and last-name precision against the catalog. |

Two separate city F1 values round to 0.7541. Width 128 on full dev had
2,604 true positives, 843 false positives and 855 false negatives
(F1 0.7541268462). The union of catalog and refit native spans on
publisher dev had 1,670, 754 and 335 respectively (F1 0.7541205690).

The following SHA-256 digests identify the original run receipts and
summaries consulted for these aggregates. They can verify a separately
obtained copy. The pilot inputs, original receipts and modified first
two pilot runners are outside this checkout. Rerunning either fit requires its external runner.
Both used the training name and template pools for paired dev. The [archived experiment record] preserves the later
commands and source revisions for the [pilot runners]. Reruns require matching
data, feature caches and weights. All pilot decisions preceded holdout
scoring. None supplied a serving candidate.

| Original file | SHA-256 |
| --- | --- |
| `width-128/receipt.json` | `9ff280f2e8c05337508e23e466be61ff8329421e7d34eda356445597d91b1726` |
| `comparison-dev.txt` | `63de31760426502dae60485c6ef70890c5f7361c868bce89b7e56f11f58f8251` |
| `comparison-moderate.json` | `5eb7648c287f55816b78cac303adef30e403653b38a2e9d02be78bc39e8719f2` |
| `dev-gate.json` | `0c4bb5a42307497581eb68f5ac94975196480bf06d9f68732bd8809b7483f9e3` |
| `overlay-dev-gate.json` | `36588ef1d9557d0b002cb07478edbe8d66ee7a08d74a807f219e4d89b03676f2` |
| `role-oracle-scoped.json` | `0243c5e7c9437fce608ba704ac5875162b67b8b9ec0bef69195cdae8d592e44f` |
| `role-probe.json` | `f0e380adcbe1ded70043a134ea859062c36c654b0f0ff63718b6990dedc8be72` |
| `warm-replay/dev.json` | `a87954748ed6dea9aa038e85652602dcaa64f5d8f05bf8e5dc91f7450890121c` |

For a future fit, reserve independent personas, ambiguous name surfaces
and template families before selecting examples. Audit their split
intersections and count positive and negative examples for each protected
class. Select the checkpoint and fit its temperature on dev only. A
candidate must recover at least 10/20 standalone person readings and
retain at least 7/8 reported city subjects and 20/22 city readings with
Places. Compare false and missed cities independently on every memo and
evaluate city, company and surname regressions on the frozen holdout.

[generator]: https://github.com/ai-pipestream/turboembed/blob/5f49144a3d77029bc43b14d53aa60fcdb83d1979/trainer/recipes/src/nemotron_pii/shared_names.rs#L32-L82
[probe definitions]: https://github.com/ai-pipestream/turboembed/blob/5f49144a3d77029bc43b14d53aa60fcdb83d1979/analysis/tagger/tests/pii_shared_name_sentences.rs#L21-L73
[pilot runners]: https://github.com/ai-pipestream/turboembed/tree/5f49144a3d77029bc43b14d53aa60fcdb83d1979/trainer/recipes/examples
[archived experiment record]: https://github.com/ai-pipestream/turboembed/blob/5f49144a3d77029bc43b14d53aa60fcdb83d1979/trainer/recipes/records/nemotron-pii-serving-2596/README.md#L67-L714
