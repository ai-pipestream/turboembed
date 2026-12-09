# Multilingual GLiNER rescoring on Hailo-8

Two Hailo-8 boards ran *Pride and Prejudice*, Chapter I, from the browser.
Each checkpoint cast one vote. The three encoders were GLiNER small v2.1
at 64 positions, small v2.5 at 32 and multilingual v2.1 at 32. GLiNER's
recurrent layer and span heads, the vote and GLiNER2 base v1 relation
extraction (128 positions) ran on the Pi CPU. The graph records each
encoder's placement. No encoder fell back to the CPU.

The workbench used `person, location`, a two-of-three quorum and a 0.50
NER cutoff. Relation labels were `sibling of, spouse of, lives in` with a
0.50 cutoff. Comparisons use the complete UTF-16 span and type of each
mention and the ordered subject, predicate and object of each edge.
The CPU output is a model prediction. It is not a human annotation.

## Chapter I

Both boards recovered `man → lives in → neighbourhood`. The first mention
of “man” is at 171–174 and the first “neighbourhood” at 206–219. Small
v2.5 voted 0.507 and 0.885. Multilingual voted 0.680 and 0.535. Small
v2.1 abstained on both. GLiNER2 scored the relationship at 0.998.
The [Relationships table](receipts/gliner-multi-v21-hailo8/confirmed-relations.png)
shows the six predictions. The [run data](receipts/gliner-multi-v21-hailo8/chapter-i.json)
include every measured click, the individual votes and the graph differences. Download the [Pi 5 graph](receipts/gliner-multi-v21-hailo8/pi5-confirmed-chapter-i.graph)
or [Compute Module 5 graph](receipts/gliner-multi-v21-hailo8/cm5-confirmed-chapter-i.graph)
and open it in the workbench's graph inspector.

| Run | Mentions | Directed edges | Warm click to graph |
| --- | ---: | ---: | ---: |
| CPU, original 32/32/32 windows, Pi 5 rerun | 54 | 6 | 17.12 s |
| CPU, matched 64/32/32 windows, Pi 5 / Compute Module 5 | 49 | 7 | 16.68 / 16.61 s |
| Hailo-10H, matched windows | 42 | 6 | 22.51 s |
| Hailo-8, confirmed ties and centered small v2.5, Pi 5 / Compute Module 5 | 36 | 6 | 40.74 / 41.00 s |

Each timing is the median of three browser clicks after one warm-up.
The final workbench runs reproduced each board’s saved graph byte for byte.
The first runs took 40.92 and 40.98 s. The earlier original-window CPU
run took 17.64 s, and the 10H timing is from its saved run.
The boards agreed on all 36 mentions and all six directed edges. Eleven
mentions had two votes and 25 had three. Each graph was saved, opened and
round-tripped byte for byte in the workbench. Predictions were stable
across clicks. The files can differ in device and execution metadata.

All six edges match the original CPU graph and the 10H graph. The
matched-window CPU also found `Mr. Bennet → spouse of → wife`.
Against the original CPU there were 33 exact mentions and three extra
typed spans. “Michaelmas” (1214–1224) was labeled as a location. The CPU
labeled it as a person. Two additional mentions were “I” at 2480–2481
and 2494–2495. Against the matched CPU there were 32 exact mentions,
with “woman” (4355–4360) also additional.
Both small Hailo-8 models already voted for the location reading of
“Michaelmas”, even without the multilingual vote. The second
“neighbourhood” is a separate mention. Matching the CPU graph measures
agreement with another model. For example, both predict that Jane and
Lizzy are spouses, which is incorrect in the novel.

## What changed the vote

The accelerator runs all 12 multilingual transformer blocks in two
ordered HEF files. Blocks 1 through 6 return their hidden states to host
memory and blocks 7 through 12 take those states on the same board. The
pair and the original GLiNER heads are bound to the fitted projection
by SHA-256. The model zoo's automatic selection is unchanged.

The ordinary centered policy chooses the earliest window when two
contain the same number of whole words on the shorter side of a span.
For “man” the two tied windows scored 0.404 and 0.682. The original
window scored 0.680. The experimental `--confirm-ties` policy allows
the later window to confirm the original prediction for exactly the
same span and label. The confirming window must differ from the
original. It uses the lower of their two scores and applies the normal
decoding threshold. There is still only one multilingual voter. An
H8 package must opt in. Existing centered Hailo-10H packages retain
their scoring and configuration identity.

With both small checkpoints held fixed, the [earliest-window
control](receipts/gliner-multi-v21-hailo8/matched-centered-chapter-i.graph)
scored the same chapter without the new confirmation rule. It produced 35
mentions and five of the six original CPU edges on the Pi 5 in 38.00 s.
It missed the relationship at offsets 171 and 206. The confirmed run took
40.92 s and reduced the number of additional typed spans from four to
three compared with the original CPU run.

The chapter informed the comparison of window policies. No chapter
tokens were used to fit the projection. On book-disjoint LitBank
training, validation and test splits of 1,024, 128 and 128 packed
frames, the multilingual projection matched 54 of 109 CPU spans and
produced 88 spans on the held-out books (F1 0.548). Keep the variant
experimental. The restored production MiniLM service was checked with
repeated single requests and batches of 32 on each board.

## Wider feed-forward layers

Both versions keep all 12 transformer blocks on the Hailo-8. On the
same held-out calibration test of 51 CPU mentions, the ordinary pair
matched 12 with 34 predictions (F1 0.282). Using 16-bit weights and
activations for the feed-forward projections in blocks 1 through 6
matched 22 with 33 predictions (F1 0.524). Widening these projections
in all 12 blocks matched 37 with 48 predictions (F1 0.747). This is
a different test set from the book-disjoint LitBank test above.

The wider model's earliest centered window gave “man” a vote but
missed “neighbourhood” at 206–219 on Chapter I. The Pi 5 took 46.71 s
and the Compute Module 5 took 47.10 s. Both returned 42 mentions and
matched 5 of the 6 original CPU edges. Each had 4 additional typed spans
against the original CPU. The wider model also predicted
`spouse of` in both directions between “he” at 1767–1769 and 1851–1853.
The workbench used to hide these edges because the display groups both
mentions into one node. The graph now draws a loop. Open **As tables**
to [inspect both directed mention pairs and their scores](receipts/gliner-multi-v21-hailo8/grouped-mentions.png)
in the [saved wider-model graph](receipts/gliner-multi-v21-hailo8/wider-centered-chapter-i.graph).
Keep the ordinary pair with confirmed ties for the six-edge comparison.

## Reproduce the encoder

The standard FP32 export gate still fails for multilingual v2.1. The
experimental recipe checks the lowered model against the checkpoint
in double precision and records ordinary FP32 component failures. On
128 calibration frames the split graph's worst relative row error was
0.000088. The suffix still had 942 components outside the standard
FP32 tolerance. Both DFC-native floating stages passed the existing
0.001 component comparison against their respective references.

Use the trained checkpoint's sealed encoder bundle and a JSONL file of
packed token IDs. Keep a separate directory for each command's output.

```sh
python export_multilingual_trial.py ENCODER_BUNDLE calibration.jsonl trial
python split_deberta_h8.py trial/encoder.onnx trial/precise.npz split
python compile_deberta.py split/prefix/encoder.onnx split/prefix/frames.npz hailo8 prefix-build --experimental-hailo8-segment prefix
python compile_deberta.py split/suffix/encoder.onnx split/suffix/frames.npz hailo8 suffix-build --experimental-hailo8-segment suffix
python package_deberta_segments.py SOURCE_GLINER_PACKAGE prefix-build/model.hef suffix-build/model.hef device
```

Use DFC 3.34 for Hailo-8 compilation. The final attention softmax
subtraction in the suffix needs 16-bit precision. On a board with
HailoRT 4.23, capture the two stages using the same rows and masks as
the CPU teacher. Each hardware frame must repeat exactly in both stages.

```sh
python capture_deberta.py prefix.hef rows.npy mask.npy chip.npy --suffix suffix.hef
```

Fit the projection with `calibrate_gliner_projection.py` and
`refine_gliner_projection.py`, keeping calibration, validation and test
examples separate. Package the selected projection for the verified pair.

```sh
python package_gliner_projection.py device hef-hailo8-s32-pair selected.safetensors confirmed --confirm-ties
```

Load this package explicitly with `device=hailo,sessions=1,max_batch=1,max_seq=32`.
Load the other two NER checkpoints with `device=hailo` and GLiNER2 with
`device=cpu`. Choose the chapter, enable long-sentence token windows and
set the quorum and thresholds above. To compare saved graphs locally, run
`cargo run -p turbo-kserve --example compare_ner_graphs -- REFERENCE.graph CANDIDATE.graph`.
