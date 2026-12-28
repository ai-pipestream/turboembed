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
of “man” is at 171-174 and the first “neighbourhood” at 206-219. Small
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
Each board's two saved graphs for confirmed ties have the same SHA-256.
The run data record the digest for each attempt.
The first runs took 40.92 and 40.98 s. The earlier original-window CPU
run took 17.64 s, and the 10H timing is from its saved run.

At these windows every device placement in the table is slower than the
same three voters on the Pi CPU: 22.51 s on the Hailo-10H and 40.74 s on
the Hailo-8, against 16.68 s for the matched CPU run. These runs measure
agreement and reproducibility on the device, not a speedup. Keep
multilingual v2.1 on the CPU. On a Hailo-10H, place only the two small
encoders on the device, as in the
[10H configuration](hailo.md#multilingual-v21-as-the-third-10h-voter-experimental).
The boards agreed on all 36 mentions and all six directed edges. Eleven
mentions had two votes and 25 had three. The workbench opened both saved
graphs. The files can differ in device and execution metadata.

All six edges match the [original CPU graph](receipts/gliner-multi-v21-hailo10h/cpu-chapter-i.graph)
and the [centered 10H graph](receipts/gliner-multi-v21-hailo10h/centered-s64-chapter-i.graph).
The [earlier 10H run](receipts/gliner-multi-v21-hailo10h/hailo-chapter-i.graph)
found five edges. The [matched-window CPU](receipts/gliner-multi-v21-hailo10h/cpu-s64-chapter-i.graph)
also found `Mr. Bennet → spouse of → wife`.
Against the original CPU there were 33 exact mentions and three extra
typed spans. “Michaelmas” (1214-1224) was labeled as a location. The CPU
labeled it as a person. Two additional mentions were “I” at 2480-2481
and 2494-2495. Against the matched CPU there were 32 exact mentions,
with “woman” (4355-4360) also additional.
The [individual votes](receipts/gliner-multi-v21-hailo8/english-mention-checks.json)
under `originalVotes` show that the two small Hailo-8 models alone met the
quorum for “Michaelmas” as a location (0.594 and 0.877). The second
“neighbourhood” is a separate mention. Matching the CPU graph measures
agreement with another model. For example, both predict that Jane and
Lizzy are spouses, which is incorrect in the novel.

## Why the Hailo-8 voters chose Michaelmas and the two pronouns

In “take possession before Michaelmas”, Michaelmas names a holiday. With
only `person, location` requested, the appropriate result here is no
entity. The CPU ensemble called it a person. All three Hailo-8 encoders
called it a location. To isolate the causes we held token IDs, position,
mask and span heads fixed, then compared the CPU encoder, the Hailo-8
encoder with the checkpoint projection, and the same Hailo-8 output with
the fitted projection. These are scores before span decoding.

| Checkpoint and span | Window | CPU | Hailo-8, checkpoint projection | Hailo-8, fitted projection |
| --- | --- | ---: | ---: | ---: |
| Small v2.1, Michaelmas as location | original | 0.107 | 0.263 | 0.594 |
| Small v2.5, Michaelmas as location | original | 0.362 | 0.773 | 0.730 |
| Small v2.5, Michaelmas as location | centered | 0.720 | 0.832 | 0.877 |
| Small v2.5, first “I” as person | original and centered | 0.075 | 0.108 | 0.516 |
| Small v2.5, second “I” as person | centered | 0.664 | 0.322 | 0.523 |

For small v2.1 the fitted projection pushed Michaelmas above 0.50.
For small v2.5 the encoder already crossed 0.50 in the original
window. Shifting the surrounding words also changed the CPU reading.
In a separate run with a holiday label, both small checkpoints identified
Michaelmas as a holiday.

At 2480-2481 both small v2.5 (0.516) and multilingual v2.1 (0.687)
selected the first “I”. At 2494-2495 small v2.5 selected “I” (0.523),
while multilingual selected “I assure you” at 2494-2506 (0.509).
The ensemble allows overlapping spans with the same label, so these
predictions supported one consensus mention. Small v2.1 abstained on
both pronouns.

In **Analyze**, enable **Verify ambiguous English person and location
mentions** with token windows and the two plain labels. A model checks
a person mention starting with a personal pronoun by reversing the two
label prompts. For a person or location immediately after “before”,
“after”, “since”, “during” or “until”, it adds `date` to the prompts.
The same model must predict the original span and label again at the
requested cutoff. If it does, it retains its original score and one
vote. The check cannot introduce a date, a second voter or a longer
span. It only scores the source windows needed for these checks.

On both boards the checked graph has 33 consensus mentions. The only
changes from the 36-mention run were the removal of Michaelmas and the
two “I” mentions. Small v2.5 still cast one vote at 2494. All six directed
edges and their scores were unchanged. The median warm time to display
the graph rose from 40.74 to 57.08 s on the Pi 5 and from 41.00 to
57.40 s on the Compute Module 5 (three clicks after one warm-up).

All 33 mentions occur in the original CPU graph. Against the CPU graph
using the same window sizes, 32 of 33 match and the CPU has one more
edge. Against the [centered 10H graph](receipts/gliner-multi-v21-hailo10h/centered-s64-chapter-i.graph),
32 of 33 mentions and all six edges match.

Open the [Pi 5 graph](receipts/gliner-multi-v21-hailo8/pi5-verified-chapter-i.graph)
or the [Compute Module 5 graph](receipts/gliner-multi-v21-hailo8/cm5-verified-chapter-i.graph)
in the workbench. The [Relationships screenshot](receipts/gliner-multi-v21-hailo8/verified-relations.png)
shows the six edges, and the [measurements](receipts/gliner-multi-v21-hailo8/english-mention-checks.json)
include the votes, alternate-window scores, artifact hashes and browser times.

The option is off by default. These English cues can also precede a
real person or place, and changing a prompt can make a good prediction
disappear. The chapter was used to select these checks. Agreement on
this chapter does not establish accuracy on other books or languages.

A separate passage tests “before Queen Victoria”, “before Christmas” and
“after Easter”. With the checks on and off, the ensemble kept the same
11 mentions, including Queen Victoria as a person. It did not label
either holiday as a person or location.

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
original. Its score is capped at the original score. The earliest
balanced window still supplies its own candidate. For the same span and
label, decoding keeps the higher of that candidate and the capped
confirmation, subject to the normal threshold and overlap rules. If the
earliest balanced window is the original, confirmation cannot lower its
score. There is still only one multilingual voter. A Hailo-8 package
must opt in.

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
missed “neighbourhood” at 206-219 on Chapter I. The Pi 5 took 46.71 s
and the Compute Module 5 took 47.10 s. Both returned 42 mentions and
matched 5 of the 6 original CPU edges. Each had 4 additional typed spans
against the original CPU. The wider model also predicted
`spouse of` in both directions between “he” at 1767-1769 and 1851-1853.
The workbench used to hide these edges because the display groups both
mentions into one node. The graph now draws a loop. Open **As tables**
to [inspect both directed mention pairs and their scores](receipts/gliner-multi-v21-hailo8/grouped-mentions.png)
in the [saved wider-model graph](receipts/gliner-multi-v21-hailo8/wider-centered-chapter-i.graph).
Keep the ordinary pair with confirmed ties for the six-edge comparison.

## Chapter I launch settings

These commands reproduce the measured 36-mention runs. They are not a
recommended configuration: with all three encoders on the Hailo-8 the
chapter takes 2.4 times as long as on the Pi CPU (see the table above).
For the 36-mention runs, set the four bundle paths to the small v2.1,
centered small v2.5, confirmed multilingual and CPU GLiNER2 bundles.
Run the following processes separately. The browser used local port
39767 forwarded to workbench port 18886.

```sh
turbo-kserve --listen 127.0.0.1:38772 \
  --model "name=small21,bundle=$SMALL21,device=hailo,sessions=1,max_batch=1,max_seq=64" \
  --model "name=small25,bundle=$SMALL25,device=hailo,sessions=1,max_batch=1,max_seq=32" \
  --model "name=multi,bundle=$MULTI,device=hailo,sessions=1,max_batch=1,max_seq=32" \
  --model "name=gliner2-cpu,bundle=$GLINER2,device=cpu,sessions=1,max_batch=1,max_seq=128"

turbo-kserve-demo --listen 127.0.0.1:18886 --server http://127.0.0.1:38772

VOTER_BACKENDS=hailo,hailo,hailo VOTE=small25,multi RELATION_MODEL=gliner2-cpu \
  node chapter.cjs http://127.0.0.1:39767 small21 hailo result 4
```

The final command records the invocation of the archived browser driver.
The driver is outside this repository. The [run data](receipts/gliner-multi-v21-hailo8/chapter-i.json)
identify the archived binaries, driver and board revisions under `execution`.
The archive lacks firmware versions, exact source commits and hashes taken
on the boards. The MiniLM checks cover two calls per model and batch size
after restoring the service.

## Reproduce the encoder

The standard FP32 export gate still fails for multilingual v2.1. The
experimental recipe checks the lowered model against the checkpoint
in double precision and records ordinary FP32 component failures. On
128 calibration frames the split graph's worst relative row error was
0.000088. The suffix still had 942 components outside the standard
FP32 tolerance. Both DFC-native floating stages passed the existing
component comparison against their respective references with absolute and
relative tolerances of 0.001. The [split measurements](receipts/gliner-multi-v21-hailo8/chapter-i.json)
under `split_validation` distinguish FP32 export drift from the two
DFC-native comparisons.

Use the trained checkpoint's sealed encoder bundle and a JSONL file of
packed token IDs. Keep a separate directory for each command's output.

```sh
python export_multilingual_trial.py ENCODER_BUNDLE calibration.jsonl trial
python split_deberta_h8.py trial/encoder.onnx trial/precise.npz split
python compile_deberta.py split/prefix/encoder.onnx split/prefix/frames.npz hailo8 prefix-build --experimental-hailo8-segment prefix
python compile_deberta.py split/suffix/encoder.onnx split/suffix/frames.npz hailo8 suffix-build --experimental-hailo8-segment suffix
python package_deberta_segments.py SOURCE_GLINER_PACKAGE prefix-build/model.hef suffix-build/model.hef device
```

Keep each generated `encoder.onnx.json` and `model.hef.json` beside its
artifact. The exporter binds the encoder weights and checkpoint to the
graph and calibration frames. Splitting assigns one identifier to both
stages. The compiler records the validated block range, target and HEF
digest. Packaging requires blocks 1-6 followed by 7-12 from the same
split, with the source package's weights and checkpoint. Diagnostic
graphs without export records can be compiled for measurement only.

Use DFC 3.34 for Hailo-8 compilation. The final attention softmax
subtraction in the suffix needs 16-bit precision. On a board with
HailoRT 4.23, capture the two stages using the same rows and masks as
the CPU teacher. Each hardware frame must repeat exactly in both stages.

```sh
cargo build --locked --release -p turbo-hailo-capture --features hailo
target/release/turbo-hailo-capture prefix.hef rows.npy mask.npy chip.npy --suffix suffix.hef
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

## Fixed-shift attention trial

The multilingual S32 checkpoint still fails FP32 qualification. Keep
multilingual inference on CPU. This trial measures encoder states before
projection, voting or rescoring. The Chapter I results above belong to
the earlier experiment.

The optional export computes the two positional dot products from the
projected query and key. Five fixed shifts select the relative position
within each head. A masked identity product forces the compiler to keep
the position-to-content transpose. The default export still uses Fourier
projections.

```sh
python export_deberta.py ENCODER_BUNDLE calibration.jsonl shifted.onnx --seq 32 --fixed-shifts --frames shifted.npz
python compile_deberta.py shifted.onnx shifted.npz hailo10h trial-10h --feed-forward-16
```

The second command stops at the original ONNX comparison. In PyTorch,
all 12 block outputs matched Transformers bit for bit on 640 packed
frames. The export also passed the three boundary masks. The simplified
ONNX graph was checked on the first 128 frames. Exposing the intermediate
outputs left the final output bitwise unchanged. With absolute and relative
tolerances of 0.0001, blocks 1 through 6 passed. Blocks 7 through 10 each
missed one component in one frame. Block 11 passed. Block 12 missed 2,126
components across 127 frames, with a peak absolute error of 0.000838.
Giving ONNX block 12 the exact PyTorch input still failed on all 128
frames. Giving PyTorch block 12 the ONNX input failed on 117.

For the Hailo-8 diagnostic, use the existing split experiment. The row
comparison is separate from the component test above.

```sh
python split_deberta_h8.py shifted.onnx shifted.npz shifted-split
for stage in prefix suffix
do
  python compile_deberta.py "shifted-split/$stage/encoder.onnx" "shifted-split/$stage/frames.npz" hailo8 "shifted-$stage" --experimental-hailo8-segment "$stage" --feed-forward-16
done
```

In DFC 3.34, applying zero-point correction to every matrix product made
the positional operand unsigned in all 12 blocks. The block 1 zero point
was 201 and the codes clipped at 127. Restricting correction to the
query/key products kept the operand signed and raised block 1 positional
cosine from -0.40103 to 0.99929. The compiler now checks the sign before
building the HEF. DFC 5.4 already produced signed operands on Hailo-10H.

The table reports median cosine over live tokens after each block on 16
fixed probes. These measurements use the quantized SDK simulator with
dequantized layer outputs. The Hailo-8 suffix consumes the simulated
prefix output. The Hailo-10H diagnostic uses the same simplified graph
that failed ONNX validation. Neither diagnostic qualifies a model.

| Block | 10H Fourier | 10H shifts | 8 Fourier | 8 shifts, wildcard | 8 shifts, corrected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9924 | 0.9921 | 0.9922 | 0.9688 | 0.9919 |
| 2 | 0.9865 | 0.9865 | 0.9859 | 0.9365 | 0.9859 |
| 3 | 0.9846 | 0.9843 | 0.9832 | 0.8838 | 0.9829 |
| 4 | 0.9824 | 0.9826 | 0.9801 | 0.8044 | 0.9800 |
| 5 | 0.9802 | 0.9805 | 0.9768 | 0.7573 | 0.9770 |
| 6 | 0.9786 | 0.9790 | 0.9738 | 0.6525 | 0.9737 |
| 7 | 0.9821 | 0.9824 | 0.9756 | 0.6182 | 0.9762 |
| 8 | 0.9808 | 0.9827 | 0.9741 | 0.5863 | 0.9759 |
| 9 | 0.9834 | 0.9844 | 0.9771 | 0.6593 | 0.9786 |
| 10 | 0.9082 | 0.9100 | 0.9007 | 0.6141 | 0.9038 |
| 11 | 0.9538 | 0.9571 | 0.9477 | 0.7424 | 0.9522 |
| 12 | 0.8595 | 0.8631 | 0.8409 | 0.5965 | 0.8480 |

Two losses remain. On the 10H, handing the remaining computation to
PyTorch after block 10 attention gave 0.9904 final cosine. Moving that
boundary past the feed-forward step gave 0.9554. Both dense layers use
16 bits, but the residual addition receives two 8-bit inputs. Replaying
just the dense branch's measured quantization on exact inputs dropped
block 10 cosine to 0.9314. Quantizing the skip input alone gave 0.9998.

At block 12, the attention scores span roughly -10,045 to 8,678. One
global 8-bit step is 73.4, versus a median gap of 0.80 between the two
highest scores. The shifted 10H simulator gave 0.3044 median softmax
cosine. DFC rejected a 16-bit query/key product. Widening only the last
softmax subtraction cannot restore information already lost.

### Isolating the final block on hardware

For this test only, PyTorch supplied the input to block 12. Centering
subtracts a fixed calibration mean from the content keys and each head's
content-to-position table. Position-to-content still uses the original
keys. The modified PyTorch graph already failed the original component
test on 113 of 128 calibration inputs, so the centering experiment stays
out of the exporter.

Each cell gives the median cosine across all 18,850 live tokens in 640
frames, followed by the median on the 512 frames outside calibration.
Every frame was run twice. Both Hailo-8 boards returned identical bytes
in each condition.

| Block 12 only | Control | Centered |
| --- | ---: | ---: |
| Hailo-10H, signed | 0.9188 / 0.9191 | 0.9528 / 0.9526 |
| Hailo-8, unsigned | 0.9285 / 0.9287 | 0.8887 / 0.8886 |
| Hailo-8, signed | 0.9155 / 0.9159 | 0.9496 / 0.9494 |

The signed operand improved centered attention on Hailo-8 and lowered
the uncentered control. All six conditions still failed the component
comparison on all 640 frames. Repeatability alone cannot establish parity.

### Testing the residual addition in block 10

To reproduce the precision setting, add `--block10-residual-16` alongside
`--feed-forward-16` for the full shifted 10H graph or for the shifted
Hailo-8 suffix alone. The addition must keep both inputs and its output
at 16 bits. The ONNX gate still applies.

On the 16 probes in the 10H simulator this raised block 10 output cosine
from 0.9100 to 0.9816. Final cosine rose from 0.8631 to 0.8986. Block 12
softmax cosine changed only from 0.3044 to 0.3046.

On hardware, the isolated block took the same exact PyTorch block 9
states in both arms. Changing the residual addition raised median cosine
from 0.9220 to 0.9943 on the 10H and from 0.9202 to 0.9919 on both 8s.
The improvements held on the 512 frames outside calibration. All 640
frames still failed the component comparison in each arm.

### Full encoder on hardware

These runs used the original residual precision, without centering.
The 10H instrument used the same simplified ONNX bytes as the rejected
export, compiled separately for diagnosis. The two 8s ran both six-block
stages. Their intermediate and final digests matched on each trial.
The Fourier controls reproduced their previous state digests. Restricting
correction to the query/key product on the 10H produced the same output
bytes as the wildcard on all 640 frames. The compiler changes the
correction list only on the split Hailo-8 graphs.

| Device and export | Median cosine | 5th percentile | Worst token | Peak absolute error |
| --- | ---: | ---: | ---: | ---: |
| 10H Fourier | 0.8690 | 0.6746 | 0.1238 | 12.8584 |
| 10H shifts | 0.8733 | 0.6993 | 0.2949 | 13.2649 |
| 8 Fourier | 0.8560 | 0.6462 | 0.1828 | 13.8502 |
| 8 shifts with unsigned operand | 0.3172 | 0.0033 | -0.4315 | 17.9768 |
| 8 shifts with signed operand | 0.8599 | 0.6718 | 0.2797 | 12.9762 |

All 640 frames failed the original component criterion on every device.
The 10H peak error increased despite the median improvement. The Hailo-8
compiler warned about unexpected value-product input shapes and a list
index. Both HEFs loaded. On the same 16 probes, the unsigned graph scored
0.2856 on hardware and 0.5965 in simulation. The corrected graph scored
0.8465 on hardware and 0.8480 in simulation.

The capture jobs included initialization, verification and two runs per
frame. They took 50.6 seconds for Fourier and 56.8 seconds for shifts on
the 10H, and 257 to 259 seconds for Fourier and 325 to 331 seconds for
corrected shifts on the 8s. These are whole-job times. No workbench
latency or voting result follows from them.

The [attention measurements](receipts/gliner-multi-v21-hailo8/attention.json)
include firmware, input and artifact hashes, simulator outputs by block,
and the counts outside tolerance. The full encoder remains unqualified.

### Conditioning the last block

Block 11 ends in LayerNorm. Each output row has the form
`x = beta + gamma * z`, with `sum(z) = 0` in real arithmetic.
Its projection onto `1 / gamma` is constant. Rounding the row breaks
that equality. On the calibration frames, the median absolute cosine
between that direction and the effective key weight for a query was
0.9980 to 0.9996 across the twelve heads. Block 12 amplifies small errors
along that direction.

The experimental exporter removes the component of the key weights
along this direction and puts its constant contribution in the bias.
It then subtracts a shared key center. This changes the content scores
by a constant per query, which softmax discards. The position-to-content
term needs the subtracted contribution back at each relative offset.
The content-to-position table is centered separately within each head,
excluding the unused padding lane.

`--condition-block12 center` uses the key at the LayerNorm bias as
the center. `--condition-block12 balance` uses the mean projected key
from the calibration rows. It also changes the basis of each head.
The query and key use inverse transpose transforms so their dot product
is preserved. A factorization of their second moments balances the two
operands, and an orthogonal Hadamard transform distributes high-amplitude
directions across the lanes. Both relative tables absorb the corresponding
inverse transforms. This adds no matrix products at inference.

Both options require `--fixed-shifts`. For the balanced trial the compiler
settings are `--feed-forward-16 --block10-residual-16 --block12-residual-16`
on the full 10H graph or the Hailo-8 suffix. The Hailo-8 prefix keeps
`--feed-forward-16` alone. Each requested residual must actually use
16-bit inputs and output after optimization.

**Neither trial qualifies for serving.** These identities hold in real
arithmetic. They do not reproduce every rounding operation of the FP32
checkpoint. The normal exporter rejects the balanced graph on the first
calibration frame, with three components outside tolerance. The separate
measurement graphs were built for diagnosis only. No reference states,
tolerances or deployment defaults changed.

### Combined block 10 and block 12 measurements

These measurements use the same 640 packed frames and 18,850 live tokens
as the previous attention comparison. Only the first 128 frames fit the
basis and the quantization ranges. Each hardware capture runs each frame
twice and checks exact agreement. All cosines below compare individual
live tokens with the original FP32 checkpoint. **Every hardware arm still
fails the component check on all 640 frames** at absolute and relative
tolerances of 0.0001.

With FP32 block 11 states, the balanced block alone reached median cosine
0.9928 on the 10H and 0.9896 on both 8s. The original block scored 0.9188
and 0.9155 respectively. Even before quantization the balanced PyTorch
block exceeded tolerance in 3,112 components across 574 frames. The
maximum error was 0.00085545. The integrated ONNX measurements exceeded
tolerance in 614 components across 116 of 128 calibration frames.

To isolate the last block on hardware, the first six blocks ran in one
file and blocks 7 through 11 in another, with the wide block 10 residual.
All three final blocks on each architecture received identical saved
device states. The balanced arm also widened the block 12 residual, so the
hardware comparison measures those changes together.

| Hardware and last block | Median | Median outside calibration | 5th percentile | Minimum | Peak absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10H original | 0.9053 | 0.9054 | 0.7550 | 0.3358 | 11.5031 |
| 10H centered | 0.9537 | 0.9538 | 0.8781 | 0.4275 | 9.8769 |
| 10H balanced | 0.9781 | 0.9781 | 0.9509 | 0.6730 | 9.9886 |
| 8 original | 0.8948 | 0.8949 | 0.7367 | 0.2732 | 11.6935 |
| 8 centered | 0.9455 | 0.9455 | 0.8696 | 0.3968 | 10.3383 |
| 8 balanced | 0.9699 | 0.9698 | 0.9352 | 0.6366 | 9.7962 |

Compared with the original last block, 27 token cosines decreased on
the 10H and 60 decreased on each 8. The two 8s produced identical state
digests at every stage. On the same 16 simulator probes, isolated final
attention probabilities improved from 0.6124 to 0.9684 on the 10H and
from 0.6116 to 0.9684 on the 8 when moving from centering to balancing.
The wide final residual comes after those probabilities.

#### Integrated encoder

The 10H used a single compiled file. The 8s used the original signed
six-block prefix and the new six-block suffix. Both retain the wide
residual additions in blocks 10 and 12.

| Hardware | Median | Median outside calibration | 5th percentile | Minimum | Peak absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10H | 0.9804 | 0.9803 | 0.9521 | 0.6088 | 10.0924 |
| 8 | 0.9720 | 0.9719 | 0.9367 | 0.5588 | 11.0159 |

Compared with the three-stage balanced run, both integrated medians rose
slightly, but both minimum cosines fell and both peak errors increased.
The largest absolute errors occurred on token ID 260 at component 546
on both architectures. The minimum cosine occurred on ID 260 on the
10H and ID 272 on the 8. The integrated runs had 183 and 242 live tokens
below 0.90 respectively, including 97 and 124 instances of ID 260.

The two 8s returned byte-identical prefix and final tensors. The 640-frame
capture took 54.2 seconds on the 10H and 324.4 and 338.8 seconds on the
8s, summing the two stage times. These times include model setup, two
inferences per frame and capture checks. They do not measure browser
request latency.

#### Remaining errors

The token with lowest cosine in the staged 10H run scored 0.7277
after block 6 and 0.7452 after block 11. Its final score was 0.6730.
Feeding the same final block FP32 states from block 11 raised that token
to 0.9890. The corresponding 8 scores were 0.5264, 0.4727, 0.6366 and
0.9783. Replacing just the last block with its balanced CPU computation
on the hardware inputs gave medians of 0.9833 and 0.9781. Earlier errors
therefore still matter. The simulator did not reliably reproduce individual
hardware outliers at block 6.

The standalone word boundary piece (`▁`, ID 260) appears 2,807 times.
It accounts for 102 of the 146 staged 10H tokens below 0.90 and 127 of
225 on each 8. This cutoff describes the distribution. No token was
excluded or reweighted. The prefix measurements below trace the input
and output of blocks 5 and 6.

On the 10H the driver disconnected while releasing the embedding service
before the first capture. Device resets failed and a reboot restored access.
One isolated centering capture timed out in inference and an isolated
balanced replay timed out during deactivation. Both completed on retry.
The latter reproduced the initial output digest. The 8 compiler again
warned about value product input shapes. Both cards loaded the files.

The [measurement record](receipts/gliner-multi-v21-hailo8/conditioning.json)
contains input and state digests, target revisions, compiler precision,
counts including padding, and zero-based frame and token positions.
These are encoder measurements. No entity or relationship parity claim
follows from them.

### Precision in the first six blocks

**All hardware configurations failed the original component check on
all 640 frames.** These trials leave production export, verification and
model selection unchanged. The [measurements](receipts/gliner-multi-v21-hailo8/prefix-precision.json)
include the 512 frames outside calibration, exact state digests, worst
positions and counts of regressions.

#### Where the divergence starts

On frame 569, token 11 (zero-based), the 10H simulator gave cosine 0.9945
after block 5 attention, 0.8906 after its feed-forward step and 0.3495
after block 6. The original six-block HEF on the 10H gave 0.3445.
Replaying the simulated block 5 output through the original FP32 block 6
gave 0.3479. Replaying the simulated first block through FP32 blocks 2
through 6 still gave only 0.3921. Starting that replay just before the
first feed-forward step gave 0.9273. Earlier errors can therefore grow
sharply in blocks 5 and 6. The SDK and hardware differ on individual
tokens. The replay traces a particular simulated failure.

In the original prefix the compiler narrowed both 16-bit feed-forward
branches before their addition. It also narrowed the normalized state
before applying the learned LayerNorm scale and bias. The two trials
isolate the effect of keeping these paths wide.

* `residual` requests 16-bit feed-forward additions in blocks 1 through 6.
* `path` also widens the embedding mask operation, the six attention
  additions and all thirteen normalization operations. The 10H also
  widens the word input. The attention products still use low precision.

The compiler checks the source operations and their optimized precision
before emitting a HEF. The trials used local diagnostic scripts with
the same graph and calibration frames. The checked-in options reproduced
the model scripts line for line against both parsed archives.

```sh
for mode in residual path
do
  python compile_deberta.py split/prefix/encoder.onnx split/prefix/frames.npz hailo10h "10h-$mode" --experimental-hailo10h-prefix --feed-forward-16 --prefix-precision "$mode"
  python compile_deberta.py split/prefix/encoder.onnx split/prefix/frames.npz hailo8 "8-$mode" --experimental-hailo8-segment prefix --feed-forward-16 --prefix-precision "$mode"
done
```

DFC 3.34 accepted a 16-bit input during simulation and rejected it
during mapping at the input layout conversion before embedding LayerNorm.
The 8s therefore use eight-bit word inputs. The compiler logged
`list index out of range` after building the Hailo-8 files. Both boards
loaded the files and repeated each frame exactly.

#### Matched hardware results

The 10H used the previous 6 + 5 + 1 split. The 8s used the previous
6 + 6 split. In each comparison the suffix HEFs are byte-identical to
the baseline and retain the wide block 10 and 12 additions. The 10H
single-file result of 0.9804 above used a different graph partition.
The FP32 control supplies the checkpoint's exact block 6 states to the
same suffix HEFs. It measures the errors that remain downstream.

All cosines use the same 18,850 live tokens. The last column counts
tokens below 0.90 at the final output. This is a diagnostic count.
The qualification test still uses absolute and relative tolerances of
0.0001 against the original checkpoint.

| Hardware and prefix | Block 6 median | Final median | Final 5th percentile | Final minimum | Peak absolute error | Below 0.90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10H baseline | 0.9784 | 0.9781 | 0.9509 | 0.6730 | 9.9886 | 146 |
| 10H residual | 0.9862 | 0.9795 | 0.9531 | 0.5378 | 9.9162 | 157 |
| 10H path | 0.9956 | 0.9817 | 0.9606 | 0.5522 | 10.5153 | 109 |
| 10H FP32 control | 1.0000 | 0.9832 | 0.9647 | 0.7423 | 5.6136 | 22 |
| 8 baseline | 0.9740 | 0.9720 | 0.9367 | 0.5588 | 11.0159 | 242 |
| 8 residual | 0.9815 | 0.9735 | 0.9411 | 0.5593 | 9.9886 | 229 |
| 8 path | 0.9907 | 0.9754 | 0.9459 | 0.6223 | 10.4674 | 169 |
| 8 path with eight-bit output | 0.9888 | 0.9745 | 0.9445 | 0.5763 | 9.4988 | 189 |
| 8 FP32 control | 1.0000 | 0.9778 | 0.9549 | 0.7478 | 5.3919 | 60 |

The extra 8 comparison omitted the precision request for the last
normalization in block 6, leaving the output at eight bits. This
reduced the peak absolute error but increased the number below 0.90
by 20 compared with the wide output. Both 8s returned byte-identical
states in each comparison. The 16-bit path took 63.7 seconds on the
10H and 324.5 and 323.4 seconds on the 8s, including setup, two runs
per frame and capture checks. These are offline captures.

The 10H path recovered 118 final tokens to at least 0.90 and pushed
81 below it. Both the minimum and peak absolute error regressed.
Each 8 recovered 202 tokens and lost 129. On the path trial every
block 6 token below 0.90 was the standalone word boundary piece
(`▁`, ID 260), 206 on the 10H and 188 on each 8. All are included.
Only one such token on the 10H and two on each 8 remained below 0.90
at the final output in the FP32 control. Other tokens also failed.
These results do not establish entity or relationship parity.
