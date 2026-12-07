# MiniLM S128 on two Hailo-8 boards (#3236)

The 384-dimensional I8 encoder ran on Hailo-8 with HailoRT 4.23.0 on a
Raspberry Pi 5 and a Compute Module 5. Each browser submitted the four
Chapter I passages in `testdata/hailo8-minilm/chapter-i.txt` to both
Hailo MODEL and CPU Exact (F32), with max tokens set to 128. The cosine
floor for an I8 embedding is 0.93.

| Window | Tokens | Old token cosine (mean) | New token cosine (mean) | Old pooled (both) | New pooled (Pi 5) | New pooled (CM5) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 104 | 0.871927 | 0.934419 | 0.879161 | 0.956624 | 0.956624 |
| 6 | 110 | 0.881253 | 0.936154 | 0.915093 | 0.972257 | 0.972257 |
| 8 | 126 | 0.865368 | 0.927621 | 0.913796 | 0.955447 | 0.955447 |
| 9 | 128 | 0.848054 | 0.918021 | 0.898414 | 0.947068 | 0.947068 |

## Where the error entered

We passed the same token IDs and attention mask to CPU Exact and Hailo
on the Pi 5. A single-token range for each unmasked position, with
normalization disabled, returned each encoder state. Mean pooling those
states in float64 and L2-normalizing reproduced the original Workbench
vectors on both boards to within 8e-9 per coordinate. On the original
HEF, the float ONNX cut with quantization applied just at the word-row
input and output still gave at least 0.99975 pooled cosine. The observed
loss occurred inside the quantized encoder. These comparisons do not
identify a particular encoder layer.

## Calibration and independent checks

DFC 3.34.0 calibrated the Hailo-8 artifact with the original 180 short
examples and 23 longer concatenations drawn from those same examples.
None contained the chapter or either reserved document. We selected
the mix against short inputs (including a blank), chapter windows and
unrelated long inputs, before testing the two reserved documents. A
trial with 180 longer examples improved the chapter but the blank input
fell below the floor. We kept the S128 shape, mask value, original
weights, pooling, verification and the max compiler optimization.

- On the Pi 5, all 11 chapter windows, 40 short inputs and 24 unrelated
  long inputs cleared the floor. Minimum cosines were 0.947068,
  0.934793 and 0.948950.
- Both workbenches also passed all 11 grouped chapter windows and all
  37 individual paragraphs, with minimum cosine 0.947068 and 0.946353
  respectively. Each input gave identical results across three runs on both boards.
- Both browsers tested the first 12 consecutive windows of *Alice in
  Wonderland* starting at “Alice was beginning to get very tired” and
  the US Constitution starting at “We the People” (12 more). Each
  window uses as many whitespace-separated words as fit in 128 tokens
  including special tokens. On this reserved set, the original missed
  the floor on 11 of 24, with a minimum of 0.832226. The new minimum
  was 0.941699. All 24 passed on both boards.
- The four browser outputs were bit-identical across both boards and
  three runs. Median Hailo round trip for the four texts across those
  runs was 39.7 ms before and 39.5 ms after on the Pi 5,
  and 46.3 ms before and 46.8 ms after on the CM5.
  These include browser and network overhead.
- On each board, `hailortcli run <hef> --batch-size 32 -t 5` gave
  about 417 frames/s for the old and new HEFs in 3 alternating trials.
  The default allocation gave 329 frames/s on the same calibration.
- Both boards passed bundle-reference conformance and the four-passage
  hardware regression. Eight reference inputs fit; the ninth exceeded
  the HEF's token limit and was refused.

## Repeat compilation

A second DFC 3.34.0 build used the same compiler image, upstream ONNX
export, tokenizer, 203 calibration rows, seed 0 and max optimization.
The two compiler reports matched. The repeat HEF had SHA-256
`f9c748e1a6eea709c2ba6a477a205bca5aed8895d2713c46e5c4e3d1431b0ea6`. The HEF tested on both boards had SHA-256
`b734c3b4e3d05cdebcdabc99295567455e9c003ceb4a3eee2a6507f0018e5c29`.
The different bytes establish `reproducible: false`. Sealing the
board-tested HEF with that comparison result reproduced the pinned
manifest in the table below. Both MiniLM recipes accept that HEF.

## Reproduction

The compiler script, calibration and bundle recipe are from
`16700cc70e960749e953ce4534f40d4d51481bd8`. The bundle tool sealed
and verified a Hailo-8 bundle using the new compiler report and the
pinned upstream weights, ONNX export, tokenizer and reference.
The servers used the runtime at `461fa0873a9a38709ed8de2251061a53140ba9a2`.
The hardware tests linked that release build and the updated bundle pin.

Set `TURBO_TEST_BUNDLE` to the recalibrated bundle directory. From the
workspace root, resolve that directory once and check its sealed manifest
before running either test:

```sh
(
    set -e
    TURBO_TEST_BUNDLE=$(realpath -e -- "${TURBO_TEST_BUNDLE:?set the bundle directory}")
    export TURBO_TEST_BUNDLE
    manifest_sha=4f56e01e6b5e60859a7391cd907a6f50eef3bad0cc64aaf4b12e0737c9a5dba9
    (cd "$TURBO_TEST_BUNDLE" && printf '%s  manifest.json\n' "$manifest_sha" | sha256sum -c -)

    export TURBO_TEST_DEVICE=hailo TURBO_TEST_PRECISION=model TURBO_TEST_REQUIRE_HAILO=1
    cargo test --release -p turbo --features hailo --test hailo8_minilm -- --ignored --nocapture
    cargo test --release -p turbo --features hailo --test conformance a_real_bundle_matches_its_reference -- --ignored --nocapture
)
```

| SHA-256 | Original | Recalibrated |
| --- | --- | --- |
| Bundle manifest | `e57c4f36615d3e5f3fdbf0439103247cb0e4a28cfd09c2fb5b1464e9e2a93305` | `4f56e01e6b5e60859a7391cd907a6f50eef3bad0cc64aaf4b12e0737c9a5dba9` |
| Hailo-8 HEF | `952e592a90848c6b568b93636c63752c7fbd94b0b2dcfecaf94f1707b0bccee3` | `b734c3b4e3d05cdebcdabc99295567455e9c003ceb4a3eee2a6507f0018e5c29` |
