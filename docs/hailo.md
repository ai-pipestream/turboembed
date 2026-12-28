# The Hailo backend

The `hailo` backend runs embed sessions on Hailo accelerators through
HailoRT: its C API to list devices and its C++ InferModel API to run a
compiled graph (a HEF). It is C++ in `core/hailo/`, compiled by `core/build.rs` into a static
library that libturbo links against HailoRT's shared library, and the
core reaches it only through its `turbo_backend` table
(`include/turbo/turbo_backend.h`). It is off by default: the `hailo`
feature of the `turbo` crate links it, and `turbo_version()` then names
`hailo`.

It loads a single `FORMAT_HEF` or an ordered `FORMAT_HEF_PAIR` compiled
for the device's architecture. A bundle with only raw weights has no
artifact for it (`TURBO_E_BUNDLE_NO_ARTIFACT`).

## Requirements

- Linux, with a Hailo PCIe driver loaded: `hailo1x_pci` for a Hailo-10H,
  `hailo_pci` for a Hailo-8 or Hailo-8L.
- HailoRT's headers (`include/hailo/hailort.h`) and `libhailort.so`, of
  the same version as the driver. On Raspberry Pi OS these come with
  `hailo-h10-all` (HailoRT 5.1.1) or `hailo-all` (HailoRT 4.23.0). A
  Hailo-10H also runs on HailoRT 5.5.0 built from Hailo's sources
  ([setup/hailo-10h.md](setup/hailo-10h.md#hailort-550-from-hailos-sources)).
- A host C++17 compiler.

## Building

```
cargo build -p turbo --release --features hailo
```

| Variable | Meaning |
|---|---|
| `TURBO_HAILORT_ROOT` | The prefix HailoRT is installed under, with `include/hailo/hailort.h` and `libhailort.so` in `lib/`, `lib/<arch>-linux-gnu/` or `lib64/`. Unset: `/usr`. |
| `CXX` | The C++ compiler. Unset: `c++`. |

The library links `libhailort.so` with its directory as a run path. A
machine that runs it needs HailoRT; a build without the feature does
not. Without a driver HailoRT scans nothing, and the backend lists no
device.

## What it does

- **Devices.** One per device `hailo_scan_devices` returns, in its
  order, each opened once per process and identified with
  `hailo_identify`. `arch`, the label benchmark records are filed under,
  is the architecture identify reports: `hailo10h`, `hailo8`, `hailo8l`.
  `name` is the product name identify gives, else the board name, else
  the architecture's (`Hailo-10H`, which names no board). `kind` is
  `TURBO_DEVICE_NPU`. `memory_total` and `memory_free` are 0: HailoRT
  reports neither. `runtime_version` is HailoRT's library version, and
  `driver_version` the kernel module's and the firmware's
  (`hailo1x_pci 5.1.1, firmware 5.1.1`). A device HailoRT scans but that
  does not answer identify is left out, and the runtime's log says why.
  The list is made the first time a runtime asks for devices and kept
  for the life of the process: load the driver before the process
  starts, and restart it after a device that failed to answer is
  brought back.
- **Capability.** Embed is EXPERIMENTAL at `MODEL` and `FASTEST`,
  computing in I8, honoring every field of `turbo_embed_options` but
  `layers` (field 9), which it takes as 0 or 1 alone (its bit is clear). `EXACT`
  is UNSUPPORTED: a HEF computes in the dtype it was compiled in, never
  F32.
- **Contexts.** A context is the device's HailoRT vdevice. HailoRT opens a
  device for one vdevice at a time in a process, so every context on a
  device shares one, made by the first and released with the last.
- **Buffers.** `HOST` only: memory aligned to 64 bytes, exported as a
  `TURBO_HANDLE_HOST_PTR`. `PINNED`, `DEVICE` and `SHARED` are
  `TURBO_E_UNSUPPORTED`: the device's memory is HailoRT's, reached only
  through the frames it sends.
- **Paired models.** The experimental `FORMAT_HEF_PAIR` runs a 12-layer
  DeBERTa encoder at sequence length 32, batch size 1, hidden width 768
  and 12 heads. The first HEF supplies intermediate states to the second
  on the same device. See [multilingual GLiNER rescoring](gliner-hailo8-rescoring.md).
- **Single models.** A `FORMAT_HEF` artifact from `INPUT_EMBEDDINGS` to
  `OUTPUT_HIDDEN_STATES`, `compute_dtype` `DTYPE_I8`, `fixed_seq` and
  `fixed_batch` given, `fixed_batch` 1, with an F32 `word_embeddings`
  table in its `host_weights`. Anything else is refused, naming what.
  `VDevice::create_infer_model` reads the HEF from the bytes the core
  hashed, and the model is configured when it loads, and again after a
  run that failed (Sessions, below). Its two inputs, the word
  rows `[fixed_seq, hidden]` and the attention bias
  `[fixed_seq, heads * fixed_seq]` or, when the HEF takes one row for
  every query, `[heads * fixed_seq]`, and its output, the hidden states
  `[fixed_seq, hidden]`, are read from the HEF by size, each with its
  quantization; a HEF whose streams are not these is
  `TURBO_E_BUNDLE_INVALID`, naming the stream. A HEF compiled for
  another architecture fails in HailoRT, as `TURBO_E_RUNTIME` with its
  status. A GLiNER package's DeBERTa encoder also takes
  `input_layer3`. Each token's live flag fills
  `max(hidden, heads * fixed_seq)` lanes. Padding and interior masked
  tokens have flag zero. The NPU returns the final encoder states for the
  prompt and word positions. The host runs GLiNER's projection, recurrent
  layer, span scoring and decoding.
- **Sessions.** Frame slots, their bindings, and the session's copy of
  the rows are allocated when the session is made. For each frame,
  the embedding of each token is gathered from the table on the host and
  quantized as it is written into the frame, and the bias is 0 for a
  key the mask keeps and -100 for one it drops, the same for every head
  and query. Past the text's last kept token the frame repeats the row of
  its first one. An 8-bit softmax can leave a dropped key a small share, so
  a text's vector is the same whatever it is batched with only because the
  rest of its frame is. The frames go through `run_async` in a ring, so one
  fills on the host while the other runs, and each frame's hidden states
  are dequantized, pooled (mean over the mask, the first token, or the
  last live one), cut to `output_dim`, and normalized on the host as the
  frame comes back. Model configuration and release, session creation and
  release, and runs on every configured model of one vdevice take turns
  on the shared lock.

  Every pass through a HEF's contexts loads their weights, and HailoRT's
  scheduler starts one as soon as a frame is queued. A run therefore has it
  wait for the frames of a pass, up to 32
  (`ConfiguredInferModel::set_scheduler_threshold`), and before its last
  frame asks for one again, because nothing else starts a pass that is not
  full. [Rows a run](#rows-a-run) has the times. While another model made
  from the same HEF is loaded on the device, the runs of both start on
  their first frame instead: beside a second configured model HailoRT does
  not cancel the frames queued before a submission it refuses, and it would
  wait for them for minutes. HailoRT 4 starts an idle device on one frame
  whatever it was asked, unless `HAILO_DISABLE_IDLE_OPT=1` is in the
  environment. When the backend finds a device there it sets that, unless
  the caller has set the variable: with `0`, a run of a few rows on a
  Hailo-8 takes two passes or more. HailoRT 5.1.1 and 5.5.0 need no such
  setting.

  Hailo-10H defaults to verified round-robin scheduling with a burst of 32.
  Before opening the device, set `TURBO_HAILO10H_SCHEDULER_BURST` to `32`
  for the default, `1` for single frames or `direct` for activation and
  deactivation per run. Other values fail context creation.
  All contexts sharing a device must use the same setting. Release them
  and their models before switching modes. Other architectures ignore
  this setting. All three Hailo-10H modes keep the device lock and verify outputs.
  To check mode changes on a 10H with TURBO_TEST_BUNDLE set, run
  `cargo test --release -p turbo --features hailo --test hailo_scheduler -- --ignored`.
  Hailo-10H encodes each row twice. The two copies are to go in separate
  passes: a pass loads the weights once for all its frames, so weights that
  are loaded wrong can change both copies of a row alike. A run sends the
  first copies of up to 32 rows and then their second ones. With 32 rows or
  more no pass is long enough for both copies of one. With fewer the chip
  waits for each half and starts on the first while the host fills the next
  frame, which [Rows a run](#rows-a-run) has measured. It does not wait while
  another model made from the same HEF is loaded, and both copies of a row can
  then share a pass. Both callbacks must succeed.
  Before pooling, the runtime compares all hidden-state bytes and rejects
  mismatched or entirely zero frames with `TURBO_E_RUNTIME`. That fails
  the run, as any failed frame does (below). A session keeps space on the
  host for the first outputs of 32 rows, or of `max_batch` rows if that is
  less. Transfer counters include both copies.
  This costs an additional inference and cannot detect identical errors
  in both copies. Accuracy relative to CPU depends on quantization.
  On Raspberry Pi 5 with HailoRT 5.1.1, direct MiniLM S128 batches
  of 32 took 236 ms with verification versus 120 ms without it.
  Verification is required because successful callbacks have returned
  inconsistent frames.

  A frame that fails on the device, that is not back after 10 s or that
  HailoRT refuses fails its run with `TURBO_E_RUNTIME` and HailoRT's
  status. It does not fail the runs after it: the session can be written
  and run again at once, and so can every other session on the device.
  HailoRT itself takes no more frames on a configured model once it has
  refused one. So a run that fails releases the configured model, which
  cancels the frames it still had in flight and those that waited for
  the rest of their pass, and the next run or session configures the
  model again. With up to 64 MiniLM frames in flight the release took at
  most 132 ms on a Hailo-8 and 74 ms on a Hailo-10H, and configuring
  again took 1 ms and 57 ms.

  Each device has a thread for these releases, made when the device is
  opened. A run that fails therefore needs no new one, and in a process
  that can have no more threads a device does not open. No run starts on
  a device before its last failed one is over. A run waits for that two
  seconds at most and then fails and says so.

  Models loaded from the same HEF share its streams in HailoRT, which
  cancels frames only when the last of them is released. Before that a
  release waits for its frames. So a failed run first releases the other
  models of its HEF on the device. None of them has a frame in flight,
  because runs take turns, and each is configured again when it is next
  used. With `TURBO_HAILO10H_SCHEDULER_BURST=direct` models share
  nothing, and the others stay configured. In that mode a Hailo-10H
  gives back the room of a configured model only when the device is
  closed, which is when its last context is released. It configured
  MiniLM 26 times, BGE-small 15 times and BGE-base 5 times and then
  refused, and each load and each failed run takes one of them.

  A Hailo-8 can fall silent. HailoRT 4.23.0 asks it only once to stop a
  model, and takes the model for stopped whether or not there is an
  answer. Without one HailoRT waits for the frames that are out, 10 s for
  each place in its queue and eleven minutes in all, and the chip keeps
  the state of the failed run, for which the driver refuses the next
  frames once the chip answers again. So after a failed run the backend
  first asks the processor that stops models who it is
  (`Device::core_identify`, 0.12 ms on a chip that answers). As long as
  that gets no answer, HailoRT is to stop nothing. Every run, new session
  and new model on the device asks once more and fails after the second
  the question takes. The first one after the chip answers works, on
  whichever model: the backend releases all of the device's models then,
  because HailoRT may have closed the streams of one of them to run
  another. On a Hailo-8 that a test kept silent, runs of 1 to 64 MiniLM
  rows failed after 11 s, 10 of them for the frame, and later ones after
  1 s. The first run after that was right, on the same model, on another
  one, in a new session and on a model just loaded.

  Some waits of up to eleven minutes are left. If the chip falls silent
  between its answer and the end of the release, runs fail until HailoRT
  has given the frames up, and the first one after that can fail too. If
  HailoRT refuses a frame while the chip is silent, it stops the model by
  itself, and the run takes that long. And the release of the last
  context or model on a silent device waits for the frames the chip still
  has. Sessions and the other models go at once.

  HailoRT 4 starts up to two threads for each stream when it configures a
  model, and never recovers the HEF if it cannot start one. So on a
  Hailo-8 the backend first tries whether the process can have as many at
  once. If it cannot, the run, the session or the load fails and says so,
  and works again as soon as it can.

  If the Hailo-8's driver has lost the device, later runs fail at once,
  and only a new process can use the device again. A Hailo-10H is not
  asked: HailoRT reaches it through its server on the device and waits
  for that itself. On one that gave no more answers, runs took 10 to 50 s
  to fail, and worked again as soon as it did.

  Session release takes the shared VDevice lock and detaches the jobs
  without waiting for their frames. Each submission reserves its three
  aligned host buffers until HailoRT's completion callback says it no
  longer uses them: on success, on `HAILO_STREAM_ABORT` (the frame was
  canceled after its channels stopped, as when a failed run releases its
  model) and on `HAILO_STREAM_NOT_ACTIVATED` (the transfer was refused
  before launch). The run still fails on such a frame. A late completion
  releases the reservation even after the session and model close, and
  the next run gives a frame that is not back new memory. A missing
  callback, or one with any other status, leaves the buffers charged
  across device reopen. HailoRT calls no callback for a submission that
  `run_async` refuses. On a Hailo-8, Hailo-8L or Hailo-8 A0 that HailoRT
  runs in this process (the scan finds PCIe devices, and no
  multi-process service), `HAILO_QUEUE_IS_FULL` returns the reservation
  immediately. Other errors can leave the output queued, so the
  reservation stays charged. Any other device (a Hailo-10H, a Hailo-15,
  or a Hailo-8 behind the multi-process service) goes through HailoRT's
  server, where a refusal can follow a partial transfer even when the
  queue is full, so every refusal there keeps its reservation.
  The Linux image containing the Hailo callback
  stays mapped until process exit once a Hailo session initializes. This
  also keeps the callback's C++ destructor callable after logical runtime
  release. If the loader cannot identify and retain the image, session
  creation fails before inference.

  Each physical device has 128 reservations and 96 MiB of aligned submitted
  frame storage. Models on that device share its budget, and retained frames
  keep their charge when the device reopens. Session creation checks the
  full window against both limits, rounding each stream buffer up
  separately to 16 KiB. A window that cannot fit even in an empty table is
  refused with `TURBO_E_UNSUPPORTED_OPTION` naming field 1, `max_batch`,
  before allocating its slots.
  Admitted sessions still charge the device's table as they submit each
  frame. For the
  largest shipped S128 recipe, BGE-base, two 128 × 768 streams and a
  128 × 12 × 128 attention bias use at most 768 KiB per frame at 16 bits.
  Two 32-frame bursts therefore need at most 48 MiB. The budget admits a
  second such window while one remains outstanding. Direct Hailo-10H
  MiniLM uses at most two 576 KiB frames. Scheduled burst 32 can use up
  to 64 such frames. These limits cover submitted
  buffers only; idle sessions and SDK allocations use additional memory.
  A submission that would exceed either limit fails its run with
  `TURBO_E_RUNTIME` before dispatch. Runs work again once completions
  free enough space. If callbacks never confirm enough completions, and
  for refused submissions they never do, restart the process to clear the
  retained reservations.
  `TURBO_HAILO_FRAME_TIMEOUT_MS`, read when a session is made, sets the
  frame timeout to a whole number of ms from 0 to 600000 instead of 10 s;
  any other value refuses the session with `TURBO_E_INVALID_ARGUMENT`.
  `core/tests/hailo_release.rs` sets 0, so frames genuinely miss it on a
  device that answers. It checks that the same session, one made before
  the failure and a new one then give the vectors they gave before, over
  failures repeated, that no frame's memory is kept, and that the
  release of such a session, and of its model straight after, returns at
  once. A token type other than 0 is `TURBO_E_UNSUPPORTED_OPTION`,
  naming the row: the HEF computes type 0 only.
- **Late pooling and `cpu_threads`.** The session is made through
  `session_open`, and its vectors hold `max(max_batch, max_ranges)`
  rows. After `turbo_embed_write_ranges` the run sends every row as
  usual, and as each frame comes back the host pools every range of
  that frame's row: the mean of the dequantized hidden states of the
  range's tokens whose mask is 1, summed in double in column order, cut
  to `output_dim`, normalized when asked, and written at the range's
  index. Frames come back in any order, so a vector's place is always
  the range's index in the list, never its row. A range over a whole
  row gives that row's mean vector bit for bit. The device is not a
  CPU, so `turbo_session_desc.cpu_threads` must be 0; any other value
  is `TURBO_E_UNSUPPORTED_OPTION` naming field 6.
- **What a result reports.** Stages: upload and encode on the device,
  lookup, pooling and normalize on the host, and the hidden states
  downloaded; the vectors are `TURBO_PLACE_HOST`. `h2d_bytes` is each
  frame's rows and bias, `d2h_bytes` each frame's hidden states.
  `host_allocs` and `device_allocs` are 0: the backend allocates nothing
  in a run. The exception is the run after a failed one: its
  `host_allocs` counts the configured model and the frames it makes
  anew, and on a Hailo-8 the threads it tries for HailoRT. What HailoRT
  allocates is its own and is not counted.

## Bundles

The bundle tool makes the HEFs (bundle/README.md, step 4): a recipe's
`hef-hailo10h-s128`, `hef-hailo8-s128` and `hef-hailo8l-s128` artifacts
are compiled from the upstream ONNX export by Hailo's Dataflow Compiler,
in a container built locally, on the calibration texts the recipe
carries. MiniLM on Hailo-8 uses `all-minilm-l6-v2.hailo8-calibration.jsonl`
under `bundle/recipes/`. It includes the original 180 short texts and 23
longer concatenations of those texts for the 128-token encoder, and its
recipe lists `"a16": ["normalization"]` with `compiler_optimization`
`"max"` (see
[MiniLM on Hailo-8](#minilm-on-hailo-8)). Hailo-8L
takes the same texts and the same `a16`, at the default optimization.
Both MiniLM recipes use the
218 texts in `bge-base-en-v1.5.hailo10h-calibration.jsonl` for Hailo-10H.
They keep the S128 frame and use 16-bit residual adds and normalizations
with `compiler_optimization` set to `"max"`.

The MiniLM recipes are `bundle/recipes/all-minilm-l6-v2.json` and
`bundle/recipes/all-minilm-l6-v2-npu-s256.json`. The BGE recipes
`bundle/recipes/bge-small-en-v1.5-hailo.json` and
`bundle/recipes/bge-base-en-v1.5-hailo.json` add HEFs and calibration
texts to the catalogued BGE recipes, so a BGE bundle made by name still
needs no compiler image. Both quantize the HEFs of all three chips on the
same 218 texts. BGE-small's first Hailo-10H HEF was 8-bit throughout,
compiled by 5.4.0. On a Hailo-10H every pooled reference case
reaches a cosine of 0.953 or more against the F32 reference, 65 more
texts (empty and one-word texts, sentences, BGE queries and 128-token
passages) reach 0.958 or more against the CPU, and `hailortcli run2` runs
it at 113 frames/s, the same on HailoRT 5.1.1 and 5.5.0. Quantized on the
short MiniLM texts alone, the compiler's emulator gave 0.68 on a 128-token
passage. With 16-bit residual adds and normalizations the 65 texts reach
0.975, at 91 frames/s.

That 8-bit HEF fails the token check: reference case 5, token 1, is at
0.8906. The recipe's HEF is now compiled as MiniLM's is: Dataflow
Compiler 5.5.0 with one row of attention bias, 16-bit residual adds and
normalizations, and `compiler_optimization` `"max"`. On two Raspberry
Pi 5 boards with a Hailo-10H (HailoRT and firmware 5.5.0, 2026-12-23;
frames a second from `hailortcli run2`, one frame at a time and with
`--batch-size 32`; the first four rows on one board, the last on both):

| Hailo-10H HEF | Token vectors (189 tokens) | Minimum pooled cosine | Conformance | `run2` | batch 32 |
|---|---|---|---|---|---|
| 5.4.0, 8-bit (`898f8851`) | fail, 0.8906 on case 5 | 0.9535 | 15 of 16 | 113.1 | 450 |
| 5.5.0, one row, 8-bit (`c2d093fe`) | fail, 0.8906 on case 5 | 0.9535 | 15 of 16 | 117.4 | not measured |
| 5.5.0, one row, 8-bit, `"max"` (`7f186237`) | fail, 0.8906 on case 5 | 0.9535 | 15 of 16 | 138.5 | 679 |
| 5.5.0, one row, 16-bit adds and normalizations (`c8426514`) | minimum 0.9664 | 0.9823 | 16 of 16 | 91.2 | not measured |
| the same, `"max"` (`6adad7d8`, manifest `9b04452f`) | minimum 0.9664 | 0.9823 | 16 of 16 | 119.1 | 555 |

The compiler version and the one-row bias change the frame time and not
the vectors; the 16-bit layers change the vectors. The `"max"` search
took about six hours on a build machine busy with other work.

BGE-small's Hailo-8 HEF is quantized on the same 218 texts with 16-bit
normalizations (`"a16": ["normalization"]`, default optimization,
Dataflow Compiler 3.34.0). On a Raspberry Pi 5 and a Compute Module 5
with a Hailo-8 (HailoRT and firmware 4.23.0, 2026-12-23), against the F32
reference cases (a failing check reports its first case under the
floor), frames a second from `hailortcli run2` and
`hailortcli run --batch-size 32`:

| Hailo-8 HEF | Pooled vectors | Token vectors (189 tokens) | Conformance | `run2` | `run --batch-size 32` |
|---|---|---|---|---|---|
| 8-bit, `"max"`, the 180 short MiniLM texts (`527d93e0`) | fail, 0.448 on case 7 | fail, 0.921 on case 3 | 12 of 16 | 33.8 | 183 |
| 8-bit, `"max"`, the 218 texts (`75ff564c`) | minimum 0.954 | fail, 0.9297 on case 3 | 15 of 16 | 33.9 | 171 |
| 16-bit residual adds and normalizations (`d9888b8d`) | minimum 0.971 | minimum 0.946 | 16 of 16 | 29.5 | 95 |
| 16-bit normalizations (`b5f892ac`, manifest `680fe34d`) | minimum 0.969 | minimum 0.950 | 16 of 16 | 33.4 | 158 |

The first row is the build the recipe named before: a 118-token case
falls to 0.448 because no calibration text was that long. The last row is
the recipe's.

The Hailo-8L HEFs of MiniLM and BGE-small are quantized as their Hailo-8
HEFs are, at the default optimization. No Hailo-8L board was at hand.
HailoRT runs a Hailo-8L HEF on a Hailo-8, more slowly than one compiled
for it, so the vectors were checked there: on the Compute Module 5 of the
table above, 2026-12-23, with test bundles that offer the HEF as `hailo8`
(the library loads a HEF only on its own architecture). What a Hailo-8L
does in a second is not measured.

| Hailo-8L HEF, on a Hailo-8 | Pooled vectors | Token vectors | Conformance |
|---|---|---|---|
| BGE-small, 8-bit, `"max"`, the 180 short MiniLM texts (`0d5aeeb3`) | fail, 0.448 on case 7 | fail | 12 of 16 |
| BGE-small, 16-bit normalizations, the 218 texts (`cab05fba`, manifest `d9f2d4dc`) | minimum 0.969 | minimum 0.950 | 16 of 16 |
| MiniLM, 16-bit normalizations, the 203 texts (`f2065fcb`, manifest `71f9b578`) | minimum 0.964 | minimum 0.939 | 16 of 16 |

The first row is the build BGE-small's recipe named before, with the
fault of its first Hailo-8 build.

BGE-base's first HEFs for the two chips were 8-bit throughout, quantized
on the 180 short texts with `"max"`, and both fail the check on case 0, the
empty text. The recipe's are quantized on the 218 texts with
`"outliers": "split"` (see
[Loud feed-forward neurons](#loud-feed-forward-neurons)), at the default
optimization. All four on that Compute Module 5, 2026-12-24, frames a
second from `hailortcli run`, one frame at a time and with
`--batch-size 32`:

| BGE-base HEF, on a Hailo-8 | Pooled vectors | Token vectors | Conformance | `run` | batch 32 |
|---|---|---|---|---|---|
| for a Hailo-8, 8-bit (`8f9da0c6`) | fail, 0.922 on case 0 | fail, 0.922 on case 0 | 13 of 16 | 11.2 | 115 |
| for a Hailo-8, the loud neurons split off (`6148d2f0`, manifest `1273fe58`) | minimum 0.948 | minimum 0.939 | 16 of 16 | 10.6 | 85 |
| for a Hailo-8L, 8-bit (`f64ab0d9`) | fail, 0.922 on case 0 | fail, 0.922 on case 0 | 13 of 16 | 10.5 | 83 |
| for a Hailo-8L, the loud neurons split off (`3be04c78`, manifest `0dfc58f3`) | minimum 0.948 | minimum 0.939 | 16 of 16 | 10.0 | 57 |

How far the first HEFs were off on other texts the reference cases do not
show. The mean and the lowest cosine between the Hailo-8's vector and the
CPU's (F32), with BGE's first-token pooling; for either build the Hailo-8L
HEF gives the same numbers as the Hailo-8 HEF:

| Texts | 8-bit (`8f9da0c6`) | the loud neurons split off (`6148d2f0`) |
|---|---|---|
| 200 ArguAna documents, cut to 128 tokens | 0.790, 0.060 | 0.963, 0.857 |
| 40 sentences and passages | 0.886, 0.610 | 0.969, 0.933 |
| 99 texts of a few words | 0.933, 0.672 | 0.971, 0.833 |
| those and 800 random words and strings of a few signs | 0.936, 0.672 | 0.972, 0.833 |

One text takes the Hailo-8 about 94 ms, whatever its length. The chip has
no memory of its own, so every pass through BGE-base's contexts brings all
the weights over PCIe: about 85 ms whatever the pass carries, and about
9 ms for each frame in it. The module's own CPU (four Cortex-A76 cores,
F32) takes 43 ms for a text of 16 tokens, 153 ms for 64 tokens and 311 ms
for 128. One text of up to about 35 tokens is therefore faster on the CPU,
and longer texts and batches of 8 or more are faster on the chip: 32 texts
of mixed length take under half a second there and 1.8 s on the CPU, and 32
full rows take the CPU 10.3 s.

`bundle/recipes/bge-small-en-v1.5-hailo-s256.json` is BGE-small for longer
texts: its one HEF, `hef-hailo10h-s256`, takes 256 tokens. It is a recipe
of its own because the loader takes the first artifact for the device's
`target`, so a bundle runs one frame length. Its calibration texts
(`bundle/recipes/bge-small-en-v1.5.hailo10h-s256-calibration.jsonl`) are
the 128-token HEF's and 30 passages of 36 MiniLM texts joined, so that
every position is calibrated. 5.4.0 compiled it at 8 bits throughout. That
HEF fails the token check, so the recipe's is now compiled by 5.5.0 with
`"outliers": "split"` (see
[Loud feed-forward neurons](#loud-feed-forward-neurons)). On a Raspberry Pi 5
with a Hailo-10H (HailoRT and firmware 5.5.0, 2026-12-23 and 24), at the
default `compiler_optimization`:

| Hailo-10H HEF, 256 tokens | Token vectors | Minimum pooled cosine | Conformance | `run2` | batch 32 |
|---|---|---|---|---|---|
| 5.4.0, 8-bit (`89709c6e`, manifest `7e2f3854`) | fail, 0.9183 on case 3 | 0.9649 | 15 of 16 | 58.8 | 148 |
| 5.5.0, 16-bit normalizations (`2b753537`) | fail, 0.9294 on case 3 | 0.9686 | 15 of 16 | 76.5 | 189 |
| 5.5.0, 16-bit adds and normalizations (`236baa5e`) | minimum 0.9541 | 0.9781 | 16 of 16 | 54.9 | 145 |
| 5.5.0, the loud neurons split off (`f59f4245`, manifest `4765923e`) | minimum 0.9817 | 0.9890 | 16 of 16 | 71.3 | 183 |

What the longer window is for, with the 8-bit HEFs of 5.4.0 on HailoRT
5.1.1 (nDCG@10 by `turbo-eval`, 1,406 queries, chunks of at most 126 and 254
tokens, the CPU held to the same limit):

| HEF | worst reference case | `run2` frames/s | ArguAna, Hailo-10H | ArguAna, CPU F32 | embedding ArguAna |
|---|---|---|---|---|---|
| `hef-hailo10h-s128` | 0.953 | 113 | 0.519 | 0.538 | 100 s |
| `hef-hailo10h-s256` | 0.965 | 59 | 0.593 | 0.609 | 168 s |

The recipe's HEF of 5.5.0 (`f59f4245`) gives 0.597 with the longer window,
and embeds the set in 142 s (HailoRT 5.5.0). A 256-token frame still takes
longer than a 128-token one, so short texts run faster on the 128-token HEF.

BGE-base's Hailo-10H HEF is compiled with `"outliers": "split"` (see
[Loud feed-forward neurons](#loud-feed-forward-neurons)). The calibration
texts are the MiniLM texts, 30 passages of six of them joined, and eight
texts of one word or none: quantized on the short texts alone, BGE-base
gave a cosine as low as 0.59 to the CPU's vectors on held-out sentences
and 0.65 on 128-token passages.

A 12-layer BERT feeds one attention bias to every layer, and the
compiler's first partition can place that input's reshape after a layer
that reads it (`Context-Partition topology error`). `hef_compile.py`
then compiles once more with the layer-bucket context partition that
`compile_deberta.py` uses, and the HEF's report lists the extra
`context_switch_param` line. 5.4.0 needed that for the NER model below;
5.5.0 with one row of bias compiles both 12-layer models at the first
try.

`bundle/recipes/dslim-bert-base-ner-hailo.json` is a second build of
`dslim/bert-base-NER` with a Hailo-10H HEF. Its upstream ONNX export ends in the token classifier (the recipe's `onnx-f32`, which no backend runs and which is declared `OUTPUT_HIDDEN_STATES` because the manifest has no logits value, gives those logits), so
`hef_compile.py` cuts the export at the classifier's input, the last
layer's hidden states, and the report says `output=classifier_input`. The
classifier runs on the host from `weights-f32`, as it does for every
other backend. The cut takes a classifier written as
`Add(MatMul(x, W), b)` with `W` and `b` initializers. A classifier in
another shape (a `Gemm`, the table as the `MatMul`'s first operand, a
bias from a `Constant` node) is refused, so it cannot be compiled into
the HEF as if the export were an encoder's. Its calibration texts are 180 sentences with names from
the public-domain workbench samples
(`bundle/recipes/dslim-bert-base-ner.hailo-calibration.jsonl`), and it is
compiled with `"outliers": "split"` (see
[Loud feed-forward neurons](#loud-feed-forward-neurons)). On two
Raspberry Pi 5 boards with a Hailo-10H (HailoRT and firmware 5.5.0,
2026-12-23 and 24) every HEF below gives the names the CPU gives on
the texts of `a_device_finds_the_names_the_cpu_finds`
(`analysis/namefind-dl/tests/device.rs`): plain sentences, letters
outside ASCII, a combining mark, emoji, punctuation, texts without a name
and one longer than a chunk of words. Only the last HEF, which the recipe
names, passes the token check and the test's bound of 0.05 on the
probabilities:

| Hailo-10H HEF | Token vectors | Largest probability difference from the CPU, word decoding | piece decoding | `run2` | batch 32 |
|---|---|---|---|---|---|
| 5.4.0, full bias (`2d32ff41`, one board) | fail, 0.9116 on case 1 | 0.011 over 34 names | 0.12 over 38 names | 64.0 | 213 |
| 5.5.0, one row (`dff694a2`, manifest `1ea7d7b4`) | fail, 0.9116 on case 1 | 0.011 over 34 names | 0.12 over 38 names | 63.6 | 227 |
| 5.5.0, one row, the loud neurons split off (`097a9bff`, manifest `7cd21ac0`) | minimum 0.9716 | 0.0017 over 34 names | 0.016 over 38 names | 58.5 | 214 |

The CPU gives each of these names 0.9 or more. Where it is less sure, the
rounding shows more: in piece decoding "Zo" of "Zoë" has 0.51 on the CPU and
0.60 on the device, and in word decoding a name in the middle of a
broken-off sentence has 0.77 and 0.72. The names were the CPU's in every
text tried.

A call's time on one of those boards, and the memory of the process
(`analysis/namefind-dl/examples/device_timing.rs`, 128 tokens, word decoding):

| | Hailo-10H (`097a9bff`) | of that, CPU time of the host | CPU, F32, 4 threads |
|---|---|---|---|
| a sentence of 16 words | 35.7 ms | 0.8 ms | 82 ms |
| 8 of them in one call | 129 ms | 7 ms | 476 ms |
| 40 of them as one text | 258 ms | 32 ms | 4,652 ms |
| peak resident memory | 600 MiB | | 799 MiB |

A Hailo-10H encodes every row twice and compares the two answers, so one
sentence takes two frames of 17.1 ms.

The compiler is not the same for every chip. Every Hailo-10H recipe names
Dataflow Compiler 5.5.0 (`bundle/hailo/Dockerfile`, image
`turbo-hailo-dfc`), the Hailo-8's and Hailo-8L's 3.34.0 on Python 3.10
(`bundle/hailo/Dockerfile.hailo8`, image `turbo-hailo-dfc3`), the newest
of the 3.x line that Hailo's Model Zoo names for those chips (v2.20.0,
October 2026). Each runs the same `hef_compile.py`, with the artifact's
`target` as the compiler's architecture. A HEF made by a 3.x compiler
loads in HailoRT 4.x; 3.34.0 makes HEFs that HailoRT 4.23.0 runs.

5.5.0 cannot stand in for 3.34.0. It refuses `hailo8l` ("Please use
Dataflow Compiler v3.x instead") and takes `hailo8` only with
`allow_hailo8()` in the model script. It then quantizes the model and
stops in the allocator with `allocator_param(automatic_reshapes):
unexpected/unsupported HW arch 8`. MiniLM stops there with
`automatic_reshapes` at its default and at `disabled`, and so does a
network of two convolutions, which compiles for the Hailo-10H, with
`automatic_resize_reshapes` at `disabled` as well (2026-12-23).

A HEF is compiled for one architecture (`target`) and a fixed frame:
`fixed_seq` tokens, one row. A case longer than `fixed_seq` is refused
with `TURBO_E_CAPACITY`. The backend loads the HEF whose `target` is the
device's `arch`.

### Loud feed-forward neurons

In each feed-forward block of a BERT encoder a few of the neurons between
the two dense layers are far louder than the rest, on a few tokens only
([CLS], [SEP], a full stop). The compiler gives an 8-bit tensor one range
for all its channels, and an 8-bit table one step for all its weights, so
those neurons set the rounding of all the others. In BGE-base's sixth block
one neuron has a weight of 8.2, where the largest weight of the median
neuron is 0.15. A newer compiler, more calibration texts and 16-bit residual
adds and normalizations do not cure that: BGE-base's lowest token vector
stays under the floor with all three.

`"outliers": "split"` in a recipe (`hef_compile.py --outliers split`,
`bundle/hailo/outliers.py`) takes the eight loudest neurons of each block, by
their activation over the calibration texts, out of the block and gives them
two small tables of their own at 16 bits, with the activation between them,
whose output is added to the block's. Everything else they pass through is at
16 bits too: the residual adds, the add of the word rows and the positions,
and the normalizations. The adds of the attention bias stay at 8 bits: with
`heads * seq` values a token they are the largest tensors of the graph. The
encoder computes the same function: the script checks the changed graph
against the export before it compiles it. The report says `outliers=split`.

On Raspberry Pi 5 boards with a Hailo-10H (HailoRT and firmware 5.5.0,
2026-12-23 and 24), at the default `compiler_optimization`; frames a second
from `hailortcli run2`, one frame at a time and with `--batch-size 32`:

| Hailo-10H HEF of BGE-base | Token vectors | Minimum pooled cosine | Conformance | `run2` | batch 32 |
|---|---|---|---|---|---|
| 5.4.0, 16-bit adds and normalizations (`df2382e7`) | fail, 0.9230 on case 1 | 0.9333 | 15 of 16 | 57.1 | 199 |
| 5.5.0, the same with one row of bias (`05e81221`) | fail, 0.9230 on case 1 | 0.9333 | 15 of 16 | 57.2 | 202 |
| 5.5.0, all feed-forward layers at 16 bits too (`a00576d1`) | minimum 0.9566 | 0.9713 | 16 of 16 | 18.4 | 25.7 |
| 5.5.0, the loud neurons split off (`04880cb8`, manifest `f0144f00`) | minimum 0.9500 | 0.9594 | 16 of 16 | 58.7 | 214 |

The mean cosine to the CPU's vectors at full precision, with first-token
pooling, over texts that no recipe calibrates on:

| Hailo-10H HEF | 40 sentences and passages | 99 texts of a few words | 200 ArguAna documents |
|---|---|---|---|
| BGE-base, 16-bit adds and normalizations (`05e81221`) | 0.9656 | 0.9575 | 0.9731 |
| BGE-base, the loud neurons split off (`04880cb8`) | 0.9804 | 0.9764 | 0.9833 |
| BERT-NER, 8-bit of 5.5.0 (`dff694a2`) | 0.9835 | 0.9696 | 0.9855 |
| BERT-NER, the loud neurons split off (`097a9bff`) | 0.9979 | 0.9955 | 0.9982 |
| BGE-small at 256 tokens, 8-bit of 5.4.0 (`89709c6e`) | 0.9780 | 0.9734 | 0.9806 |
| BGE-small at 256 tokens, the loud neurons split off (`f59f4245`) | 0.9908 | 0.9914 | 0.9914 |

On ArguAna (nDCG@10 by `turbo-eval`, 1,406 queries, chunks of at most 126
tokens) BGE-base gave 0.531 before the split and 0.535 with it; the CPU at
full precision gives 0.550. Lone punctuation is what it embeds worst: of 899
words and short texts six are under 0.90 to the CPU's vector, "%" lowest at
0.866. Before the split it was 18, and "?" lowest at 0.806.

A softmax input whose range is long is the next largest error: in BGE-base's
last three layers one step is 0.88, 1.37 and 0.79. Shifting each head's keys
so that the queries' top scores lie closer together, which no softmax sees,
brings the steps to 0.47, 0.26 and 0.18. Simulated rounding promised a gain
from that; on the chip the token check failed at 0.9194, so the script does
not do it.

### Dropped keys of short texts

A frame has `fixed_seq` keys whatever its text is, and the bias of -100
drops the ones past the text. The compiler gives the scores after that bias
one 8-bit range. It starts 6.24 (ln 512) under the lowest best score any
query has in calibration, because a key that far under the best one has a
share that rounds to 0. On the device a dropped key sits at that floor and
not at -100. For a query whose best score is lower than any in calibration
the floor is too near: each dropped key keeps a share, and one word in a
window of 256 tokens leaves about 250 of them.

BGE-small's first 256-token HEF of 5.5.0 (`c822829a`) passed every reference
case and still did that. Of 800 random words and strings of a few signs,
three got a vector far from the CPU's ("terre", "engined" and
"municipalities", at cosines of 0.59 to 0.62), and of 99 other short texts two
("login" and "C++", at 0.85 and 0.84). Every other one of the 800 was at 0.959
or more.

`hef_compile.py` therefore gives the compiler each calibration frame twice,
the second time with the scores of the kept keys 3 lower (`SCORE_ROOM`; the
report says `score_room=3.0`). A softmax gives the same shares when all its
scores are lower by the same, so the encoder computes the same from both
frames and no other range changes, and the floor of the scores is 3 lower.
Over those 899 texts the best score fell at most 2.3 under the calibration's,
in BGE-small at 256 tokens and in BGE-base and BERT-NER at 128. The
256-token HEF built so (`f59f4245`) gives the five texts vectors at 0.990 to
0.994. The lowest of the 899 is 0.947 (">`>:"), where the 8-bit HEF of 5.4.0
has 0.886.

### MiniLM token accuracy on Hailo-10H

The eight reference cases that fit S128 gave 181 live tokens. The table
compares the HailoRT InferModel output for each token with the f64 BERT
encoder at `c58652726352e000a60adfcb275408f411f236aa`. All three builds
used the same word embeddings and attention biases prepared from MiniLM
manifest `e57c4f36` by `bench/reference/hailort_reference.py`. This is
a conformance check. The 218 calibration texts include reference cases
0 and 1 (the empty string and the quick brown fox sentence). The
118-token case is absent from calibration.

| Calibration texts | Explicit `a16` settings | HEF SHA-256 prefix | Minimum token cosine | Tokens below 0.93 |
|---:|---|---|---:|---:|
| 180 | None | `4032905b` | 0.83537848 | 28 |
| 203 | None | `cb1b6b2d` | 0.86729947 | 19 |
| 218 | `ew_add`, `normalization` | `ba9ace8e` | 0.96720147 | 0 |

The 180-text HEF gave identical live states through InferModel, single-row
range writes and full batches. All 28 misses occurred in the 118-token
case, whose mean-pooled cosine was 0.97491109. The error was already
present in the HEF output before pooling. The 218-text build changed the
compiler image, calibration and precision together, so these runs do not
isolate their individual effects. These accuracy results establish no
throughput or capability rating for that build.

The sealed S128 bundle with manifest
`c577e36f5221b467f3806e553ee59f5be3b440031fdd416d04f96c45a8c75fca`
contains the 218-text HEF above. A second compile gave a different HEF
digest, so the manifest records the conversion as non-reproducible.
On Hailo-10H with firmware 5.1.1, single-row and full-batch writes gave
the same minimum cosines to four decimal places for token vectors
(0.9672), pooled vectors (0.9737) and sparse weights (0.9925). The
ninth case exceeds 128 tokens and returned the expected capacity error.

### MiniLM single-frame latency on Hailo-10H

Both MiniLM recipes use `compiler_optimization` set to `"max"` for the
218-text Hailo-10H conversion. The compiler spends more time placing
the graph on the device. The resulting HEF `f2dcbcd5` returned the
same FP32 output bytes as the default allocation (`ba9ace8e`) for all
eight S128 inputs.

On a Raspberry Pi 5 with HailoRT and firmware 5.1.1, each pass warmed
up with 8 frames and timed 240 synchronous InferModel calls. The second
pass reversed the order of the HEFs. Times exclude configuration and
input preparation. These are single-frame measurements, separate from
the burst throughput measurements below.

| HEF | Calibration texts | p50, ms (two passes) | p95, ms (two passes) |
|---|---:|---:|---:|
| `4032905b` | 180 | 12.52, 12.54 | 12.86, 12.88 |
| `ba9ace8e` | 218 | 14.97, 14.93 | 15.30, 15.15 |
| `f2dcbcd5` | 218 | 13.63, 13.76 | 14.27, 14.29 |

The 180-text HEF is faster but misses the token accuracy floor on 28
tokens. The optimized 218-text bundle has manifest
`3beb33a01117e3690519873db3b00c511cd0b6d1c4dd843cfe801e99eb8f33f9`.

The same board was then moved to HailoRT, driver and firmware 5.5.0 and
measured again the same day, with the same script, inputs and HEFs. For
each HEF the eight output arrays were byte for byte the same on both
releases. 5.5.0 is 0.1 to 0.2 ms a frame faster at p50, which is within
the difference between two passes.

| HEF | 5.1.1 p50, ms (two passes) | 5.5.0 p50, ms (two passes) | 5.5.0 p95, ms (two passes) |
|---|---:|---:|---:|
| `4032905b` | 12.52, 12.58 | 12.36, 12.55 | 12.66, 12.87 |
| `ba9ace8e` | 14.99, 14.93 | 14.81, 14.68 | 15.03, 15.27 |
| `f2dcbcd5` | 13.56, 13.66 | 13.38, 13.59 | 13.76, 14.14 |

Those three HEFs take the attention bias as `[128, 12 * 128]`: one row
of 1536 values for each of the 128 query positions, 196,608 values a
frame, although every query's row is the same (the bias depends on the
key alone). For the Hailo-10H, `hef_compile.py` now cuts the bias as
`[1, 12 * 128]`, one row that the compiled graph adds to every query,
and reports `bias_queries=1`. The backend reads which of the two a HEF
takes from the size of its bias stream, so bundles sealed before this
still load. Nothing else about the conversion changed: same export,
calibration texts, 16-bit layers and `max` optimization. The HEF
`4836f1a0` returned the same FP32 output bytes as `f2dcbcd5` for all
eight S128 inputs, so its token cosines are the same. On the same board
with 5.5.0 and the same script:

| HEF | Bias input | p50, ms (two passes) | p95, ms (two passes) |
|---|---|---:|---:|
| `f2dcbcd5` | 128 x 1536 | 13.38, 13.59 | 13.76, 14.14 |
| `4836f1a0` | 1 x 1536 | 7.38, 7.40 | 7.54, 7.94 |

The bundle with `4836f1a0` has manifest
`95b891c032d691559e724d25ac71b75bf7c90434bb3286931bef7ff63857e6cb`.

Both MiniLM recipes now pin a compiler image built with Dataflow
Compiler 5.5.0 (Python 3.12, which is what the wheel's own pins need).
Its HEF at `max` optimization, `2fe9d17a`, returned the same FP32
output bytes as `4836f1a0` for all eight inputs, and so did its HEF at
default optimization. In the same session on the same board:

| HEF | Compiler | Optimization | p50, ms (two passes) | p95, ms (two passes) |
|---|---|---|---:|---:|
| `4836f1a0` | 5.4.0 | max | 7.37, 7.49 | 7.55, 7.61 |
| `2fe9d17a` | 5.5.0 | max | 7.45, 7.38 | 7.61, 7.55 |
| `2116c651` | 5.5.0 | default | 8.77, 8.77 | 9.33, 9.42 |

5.5.0 is neither faster nor more accurate here; the pin moves so the
conversion is on the release the boards run. The bundle with `2fe9d17a`
has manifest
`db765c26659e79ee95e603cddc6b932172cc07a9d0803725a441d7ff21da34f1`.

5.5.0 also compiles a bias shared by the heads, `[1, 128]`, which 5.4.0
refused. That HEF is not usable: its minimum token cosine was 0.2063,
110 of 181 tokens were under 0.93, and it was no faster (8.65 and
8.71 ms at default optimization).
Every 128-token Hailo-10H HEF is compiled with one row. A frame of more
than 128 tokens takes the full bias: 5.5.0 finds no place for the one row
there. BGE-base with one row runs at the same 57 frames/s and gives the
same vectors as with the full bias. On a Hailo-8, MiniLM compiled by 3.34.0
with one row (`ba0a4878`) gave the same vectors too, at 70.1 frames/s
against 66.3 and 382 against 366 in batches of 32, so `hef_compile.py` now
compiles 128-token Hailo-8 and Hailo-8L HEFs with one row. BGE-base's have
it. MiniLM's and BGE-small's were compiled before and take the full bias.

### MiniLM throughput measurements

The Hailo-10H measurements below use the 180-text HEF (Raspberry Pi 5,
HailoRT 5.1.1, firmware 5.1.1). Dataflow Compiler 5.4.0 compiled
all-MiniLM-L6-v2 in I8 from the upstream ONNX cut at the word-embedding
gather and the attention mask (128 tokens). With `compiler_optimization`
set to `"max"`, the minimum cosine against the pooled F32 reference
vectors was 0.937, over the tier's floor of 0.93. The table below
predates frame verification. See the [verified MiniLM measurements](benchmarks.md#verified-minilm-on-hailo-10h-2026-12-07)
for batch-32 performance of the 180-text build. Only the verified
burst-32 records back the Hailo-10H Model and Fastest capabilities.
Historical measurements through the
library (one session, `TURBO_PRECISION_MODEL`, mean pooling, normalized;
one row the mean of 200 runs, 64 rows the mean of 20, at commit
a74f0b5a, 2026-10-23):

| Compile | Contexts | Compile time (32 cores) | One row | 64 rows a run | `hailortcli run2 --batch-size 1` | `--batch-size 32` |
|---|---|---|---|---|---|---|
| default | 6 | about 3 min | 6.0 ms | 670 rows/s | 224 frames/s | 783 frames/s |
| `"max"` | 4 | about 25 min | 5.1 ms | 908 rows/s | 276 frames/s | 1186 frames/s |

The two give the same cosines to the reference cases and to 60
held-out texts (minimum 0.937, mean 0.972).

### Rows a run

A pass through a HEF's contexts loads the weights of each, whether one
frame goes through or 32, so what a small run costs is mostly its number of
passes. Left to itself, HailoRT's scheduler starts on the first frame a run
queues. That frame goes alone, and the frames queued meanwhile load every
context again. A run therefore says how many frames a pass has (see
Sessions, above).

The tables have the p50 of a run in ms, before that (`5a1dcc57c`) and after
(`5d0a23fb2`), with 128 tokens a row where the column says nothing else. Each
is the mean of two rounds on 2026-12-24.

On a Compute Module 5 with a Hailo-8 (HailoRT and firmware 4.23.0), from
`turbo-bench record --precision model --rows mixed` at batches of 1 to 64:

| Rows a run | MiniLM | BGE-small | BGE-base |
|---:|---:|---:|---:|
| 1 | 14.1 / 14.1 | 29.8 / 29.8 | 93.6 / 93.6 |
| 2 | 28.2 / 16.2 | 59.7 / 35.0 | 187.2 / 101.8 |
| 4 | 38.1 / 20.2 | 74.4 / 45.3 | 210.1 / 118.4 |
| 8 | 47.8 / 29.4 | 95.3 / 67.3 | 245.0 / 152.6 |
| 16 | 66.1 / 48.7 | 138.6 / 111.7 | 315.8 / 225.5 |
| 32 | 102.2 / 87.6 | 225.1 / 201.8 | 460.2 / 371.0 |
| 64 | 189.9 / 170.8 | 423.8 / 398.9 | 832.9 / 744.3 |

The rounds agree within 3%. BGE-base's HEF there is `6148d2f0`. How many rows
the session was opened for makes no difference. With
`HAILO_DISABLE_IDLE_OPT=0` in the environment the times are those before the
change.

On a Raspberry Pi 5 with a Hailo-10H (HailoRT and firmware 5.5.0), in a
session opened for 64 rows, as the server opens one for these bundles, each
run started with the chip under 68 °C:

| Rows a run | MiniLM | BGE-small | BGE-base | BGE-small, 256 tokens |
|---:|---:|---:|---:|---:|
| 1 | 9.5 / 9.5 | 17.8 / 17.8 | 35.5 / 35.5 | 31.9 / 32.0 |
| 2 | 14.9 / 11.7 | 24.0 / 21.7 | 48.0 / 44.5 | 46.0 / 44.0 |
| 3 | 16.5 / 13.7 | 27.0 / 25.1 | 56.0 / 53.5 | 56.0 / 56.0 |
| 4 | 17.5 / 15.7 | 30.0 / 28.4 | 65.0 / 62.4 | 66.2 / 67.8 |
| 6 | 20.6 / 19.7 | 36.0 / 35.4 | 82.0 / 80.4 | 97.3 / 91.5 |
| 8 | 23.8 / 23.7 | 42.5 / 42.2 | 99.5 / 98.2 | 118.1 / 115.4 |
| 12 | 35.6 / 31.9 | 54.6 / 56.1 | 134.0 / 134.2 | 159.2 / 163.2 |
| 16 | 42.0 / 39.9 | 75.7 / 70.2 | 168.6 / 170.5 | 200.5 / 210.7 |
| 24 | 55.4 / 55.9 | 101.3 / 97.7 | 251.0 / 242.2 | 291.0 / 305.3 |
| 32 | 73.4 / 73.1 | 133.7 / 134.2 | 319.2 / 319.4 | 373.8 / 374.0 |
| 64 | 137.2 / 137.7 | 251.8 / 251.3 | 618.0 / 618.3 | 719.3 / 719.3 |

The rounds agree within 2.2%, but for MiniLM at 2 to 8 rows before the change
(4% to 13%), where the frames in the second pass depended on how fast the host
queued them.

Before the change a run also took longer where the session's queue had no
room for all its frames, two a row. In a session opened for the run's own
rows, as `turbo-bench record` opens it, 2 rows took 18.2, 35.0, 70.3 and
61.9 ms with the four models, 8 rows 35.4, 60.7, 128.9 and 130.9 ms, and 32
rows 80.4, 134.3, 334.0 and 385.9 ms. The times after the change are the same
in either session, within 2%.

The Hailo-10H encodes each row twice, in separate passes, so a run of up to
32 rows takes two passes there, and a run of one row takes what it took. The
first pass waits until the host has queued the first copy of every row.
Before, the chip ran the first frame alone in that time, so a few sizes take
longer now: 256 tokens 2% to 5% at 4, 12, 16 and 24 rows, where the host needs
1.8 ms to queue a frame, BGE-small 3% at 12 rows and BGE-base 1% at 16.

The frames of a pass come back close together, which shows where the next one
starts. A program that queues frames in this order ran each of the four HEFs
300 times at ten sizes from 1 to 31 rows. The first pass always held the first
copy of every row and no second copy. With the copies of a row side by side,
as before, and room for 64 frames in the queue, 92 to 100% of the rows after a
run's first had both in one pass (100 runs of each size from 2 to 32 rows).

HailoRT does not say when a pass starts, so a run cannot enforce that order
without waiting for an output of the first pass before it queues a second
copy. With that wait, runs of 2 to 31 rows took 8 to 15 ms longer with MiniLM,
10 to 18 ms with BGE-small, 17 to 26 ms with BGE-base and 15 to 55 ms with
256 tokens. A run does not wait.

### MiniLM on Hailo-8

The 8-bit Hailo-8 build with the long-passage calibration (manifest
`4f56e01e`, `compiler_optimization` `"max"`) passed all 11 Chapter I
windows and all 24 reserved windows on a Pi 5 and a CM5. The hardware
[receipt](receipts/hailo8-minilm-3236.md) gives the encoder comparison,
HEF digest and workbench results. Its pooled vectors clear the floor, but
one token vector of the reference cases does not: case 7, token 7, at a
cosine of 0.9037 on both boards.

The current build keeps the normalizations at 16 bits
(`"a16": ["normalization"]`, `compiler_optimization` `"max"`, the same
calibration texts). On a Raspberry Pi 5 and a Compute Module 5 with a Hailo-8
(HailoRT and firmware 4.23.0, 2026-12-23), the same numbers on both
boards, frames a second from `hailortcli run2` (one frame at a time) and
`hailortcli run --batch-size 32`:

| Hailo-8 HEF | Token vectors (181 tokens) | Minimum pooled cosine | Conformance | `run2` | `run --batch-size 32` |
|---|---|---|---|---|---|
| 8-bit, `"max"` (`b734c3b4`, manifest `4f56e01e`) | fail, 0.9037 on case 7 | 0.9348 | 15 of 16 | 70.8 | 417 |
| 16-bit residual adds (`bfa765aa`) | fail, 0.9124 on case 7 | 0.9412 | 15 of 16 | 54.2 | 183 |
| 16-bit normalizations (`2086c81e`, manifest `141768e2`) | minimum 0.9392 | 0.9642 | 16 of 16 | 66.4 | 360 |
| 16-bit normalizations, `"max"` (`b754e285`, manifest `1af86e54`) | minimum 0.9392 | 0.9642 | 16 of 16 | 70.7 | 384 |
| 16-bit residual adds and normalizations (`6339fb5f`) | minimum 0.9472 | 0.9684 | 16 of 16 | 57.1 | 200 |

The 16-bit residual adds that the Hailo-10H build needs cost the Hailo-8
half its batch throughput and are not what moves the low token, so the
recipe names the normalizations alone. `"max"` gives the same vectors
and the single-frame time of the 8-bit build, at 8% fewer frames a second
in batches of 32; its search took about three hours on a build machine
busy with other work. Through the library on the
Compute Module 5 (`turbo-bench record`, the median of 200 runs of 32 rows
of mixed length): 102.2 and 102.3 ms in two passes on the Hailo-8, 103.7
and 103.6 ms for the default-optimization build in the same session, and
225.5 ms on the CPU at exact precision. The recipe's build also passes
`hailo8_minilm`, the four long Chapter I passages against CPU Exact. The
browser windows of the receipt were not run again on it. The Hailo-8
compiler takes `--a16` from the image
`turbo-hailo-dfc3@sha256:e8452af1...`, the 3.34.0 image of the 8-bit
builds with the first `hef_compile.py` that has the setting. `conv` and
`softmax` are not usable `a16` kinds: tried on BGE-base with both
compilers, `softmax` matches no layer and the model script is refused, and
16 bits for every `conv` layer is refused as unsupported on the target.
Both compilers do take the small 16-bit dense layers of
[`--outliers split`](#loud-feed-forward-neurons). The measurements below
are of the 8-bit builds on the original short-text calibration.

On the Hailo-8 (26 TOPS, on a Raspberry Pi 5 and on a Compute Module 5,
HailoRT 4.23.0), that model compiled by 3.34.0 with
`compiler_optimization` `"max"` had a minimum cosine of 0.936 to the
pooled F32 reference vectors, over the tier's floor of 0.93. The Hailo-8 has no
memory of its own, so a HEF's contexts are loaded in turn from the host
for every burst of frames: a run of one row pays for all of them, and
rows a second climb with the batch. Through the library (one session,
`TURBO_PRECISION_MODEL`, mean pooling, normalized; one row the median of
500 runs), the same on both boards (2026-10-06):

| Compile | Contexts | Compile time (32 cores) | One row | 32 rows a run | 64 rows a run | `hailortcli run --batch-size 32` |
|---|---|---|---|---|---|---|
| default | 4 | about 6 min | 14.7 ms | 282 rows/s | 301 rows/s | 333 frames/s |
| `"max"` | 3 | 45 to 50 min | 14.1 ms | 337 rows/s | 365 rows/s | 424 frames/s |

The two give the same vectors to the last digit the conformance suite
reports: the setting moves layers between the device's resources and
changes no weight or quantization.

### Heat on the Hailo-10H

Under constant load a Hailo-10H lowers its own clock, and a frame then
takes 10% longer. On a Raspberry Pi 5 with HailoRT and firmware 5.5.0
(2026-12-23), calls of 32 full rows of BGE-small (`6adad7d8`), one after
another:

| Neural core clock | Chip temperature | p50 of a call |
|---:|---|---|
| 600 MHz | 63 to 80 °C | 133.3 to 134.5 ms (7 runs of 140 calls) |
| 525 MHz | 75 to 82 °C | 147.4 to 147.7 ms (6 runs of 140 calls) |

The clock went down after 165 s of load, at 79.4 °C, and back up at
74.6 °C once the load ended. The frame rates on this page are from runs
of about ten seconds, so a board that works all the time needs enough
cooling on the accelerator to keep them. HailoRT logs the change as
`throttling state is now`; the Pi's `vcgencmd get_throttled` does not
show it. To compare two builds, start every run with the chip at the
same temperature: the slower clock hits whichever run comes when the chip
is hot.

### GLiNER encoders

A Hailo runs the encoder of a GLiNER package. The tokenizer, the token
projection, the LSTM and the span heads run on the host. The package is the
one [the converter writes](gliner.md), with a HEF beside the weights in its
`encoder-bundle/`.

A HEF takes windows of one length, 32 or 64 tokens with the label prompt.
A session opened without `max_seq` packs its windows to that length. A
sentence that does not fit into one is refused with `TURBO_E_CAPACITY`. The
workbench control **Allow NER windows to split long sentences** sends
`OpenSpanSchema.token_windows`, which cuts such a sentence into windows and
keeps the document's offsets.

These checkpoints have HEFs. Each encoder gives 768 values a token.

| Checkpoint | Entity and separator ID | Blocks | Head width |
|---|---|---:|---:|
| `urchade/gliner_small-v2.1` | 128002, 128003 | 6 | 512 |
| `gliner-community/gliner_small-v2.5` | 128001, 128002 | 6 | 768 |
| `urchade/gliner_multi-v2.1` | 250103, 250104 | 12 | 512 |

All three are local-only and accept-first (docs/licences.md): their HEFs,
packages and fitted projections stay on the machine that made them and are
never bundled.

The states of 640 packed windows of *Alice in Wonderland* and the US
Constitution beside the CPU's (F32), and the labeled spans on the last 64 of
them, which no step had seen, at threshold 0.5. On a Raspberry Pi 5 with a
Hailo-10H (Dataflow Compiler, HailoRT and firmware 5.5.0) and a Raspberry Pi
Compute Module 5 with a Hailo-8 (Dataflow Compiler 3.34.0, HailoRT and
firmware 4.23.0), 2026-12-25, at the default compiler optimization:

| Encoder, window | Chip | HEF | Contexts | Frames a second | Token cosine: mean, lowest | Spans: on both, Hailo, CPU |
|---|---|---|---:|---:|---|---|
| small v2.5, 32 | Hailo-10H | `1b897800` | 12 | 91 | 0.994, 0.972 | 52, 54, 59 |
| small v2.1, 64 | Hailo-10H | `ed809a50` | 12 | 88 | 0.993, 0.946 | 110, 113, 113 |
| multilingual v2.1, 32 | Hailo-10H | `d0d20b08` | 25 | 51 | 0.983, 0.688 | 46, 51, 51 |
| small v2.5, 32 | Hailo-8 | `4ca92e50` | 8 | 16.6; 107 in batches of 8 | 0.980, 0.880 | 52, 54, 59 |
| small v2.1, 64 | Hailo-8 | `7b72d106` | 8 | 13.2; 72 in batches of 8 | 0.972, 0.858 | 102, 113, 113 |
| multilingual v2.1, 32 | Hailo-8 | `08d2cec0` | 14 | 8.4; 52 in batches of 8 | 0.970, 0.646 | 47, 53, 51 |

The spans are those of the fitted package (below). In the multilingual encoder
68 of 18,850 tokens lie under 0.9 on the Hailo-10H and 118 on the Hailo-8. 59
and 61 of those are commas. The HEFs before these, compiled without
`--outliers split`, had a mean of 0.982 and a lowest of 0.948 (small v2.5) and
0.901 and 0.243 (small v2.1) on a Hailo-10H, and 0.801 and 0.462 (small v2.1)
on a Hailo-8. The package of v2.1 found 94 of the CPU's 113 spans on a
Hailo-10H and 85 on a Hailo-8. The multilingual encoder had no HEF whose
states were of use.

A Hailo-8 has no memory of its own, so a pass loads all contexts from the
host. One window of 32 tokens takes it 60 ms with small v2.5 and 119 ms with
the multilingual encoder, more than the board's CPU needs, and eight windows
in one run 75 and 154 ms. Give a session `max_batch` 8 there, and short texts
to the CPU.

Pack prompts and passages with the checkpoint's own package, one
`{"ids": [...]}` per line. Run the export in the GLiNER reference environment
and the compile in the target's Dataflow Compiler: 5.5.0 for a Hailo-10H,
3.34.0 for a Hailo-8.

```sh
python bundle/hailo/export_deberta.py "$bundle" calibration.jsonl encoder.onnx --seq 32 --frames frames.npz
python bundle/hailo/compile_deberta.py encoder.onnx frames.npz hailo10h build --outliers split
```

The export writes DeBERTa's relative attention with fixed shapes. It checks
every passage: no token's state may be further from the original encoder's
than 1e-4 of its length. The original runs at 64 bits for that, because at 32
bits the multilingual encoder is itself further off. The compiler script makes
the same check on the simplified graph and on Hailo's floating-point graph
before it quantizes.

An attention score is a sum, and what all keys of a query share changes no
softmax. The compiler gives a tensor one range, and such a share would take
it. The export leaves two of them out:

- What the keys have in common. In the last block of multilingual v2.1 the
  scores ran from -11,166 to 8,678. Without it the best scores of all queries
  lie within 21.1.
- The relative score's part that is the same at every distance. Its
  coefficients reach 4,857 in multilingual v2.1, where the others stay under
  84.

It also gives every head another basis for its queries and its keys. Their
products, the scores, stay the same, and all channels of both become about
equally loud. In the last block of multilingual v2.1 the queries reached 144
and rounding them was a fifth of what tells the scores of a query apart. It is
a hundredth now.

`--outliers split` takes the eight loudest neurons of each block out of its
feed-forward layers and gives them 16 bits
([Loud feed-forward neurons](#loud-feed-forward-neurons)). In multilingual
v2.1 the loudest is 23.7 times as loud as the ninth. A DeBERTa's states have
loud channels as well. In small v2.5 one of the 768 reaches 65, where the
median channel stays under 1.5, and every dense layer that reads the state
reads all of them with one 8-bit step: seven in an attention, the first one in
a feed-forward block. So `--outliers split` also turns the loud channels down
in front of those layers, and their weights take the factor back. The model
script `model.alls` beside the HEF names the layers. The compiler's own
equalization is off for the states they read, because it made the step of
those weights up to nine times coarser.

A dense layer of an attention that would still lose more than a quarter of
what it computes reads the state as it is, at 16 bits. In these three encoders
that is one layer, the last keys of multilingual v2.1. Each of its keys stays
within 10 but is what is left of a sum and a constant of up to 1,222. The
compiler of the Hailo-8 has no format for such a constant and stops with an
`AccelerasDecompositionError`. There the state's average comes off in front of
the layer, and at most 2.4 is left of the constant.

`--feed-forward-16`, for a Hailo-10H only, keeps every feed-forward layer of a
six-block encoder at 16 bits instead. That was the way before the split, and
it is slower and less exact.

### Fitting a GLiNER package to its HEF

The states of an 8-bit encoder differ a little from the ones the checkpoint's
heads were trained on. Two scripts fit the token projection, the first layer
after the encoder, to the states of one HEF. They change nothing else, and the
CPU keeps the original weights.

Capture the states on the board first. Copy the HEF and two C-order NumPy
arrays from the reference machine, in the same frame order: little-endian
float32 word rows `[frames, seq, hidden]` and a binary mask `[frames, seq]`
(for example uint8). The Rust tool uses HailoRT's own library and needs no
Python. With the board free, from the workspace root:

```sh
cargo build --locked --release -p turbo-hailo-capture --features hailo
target/release/turbo-hailo-capture model.hef rows.npy mask.npy chip.npy
```

It runs every frame twice, requires two identical and finite outputs, and
overwrites no file. `chip.npy.json` records the SHA-256 digests of the HEF and
of the states. Copy both files back to the reference machine and fit there.
`teacher.npy` holds the CPU's states of the same frames, and `positions.json`
two arrays, the word and the prompt token positions of each frame.

```sh
python bundle/hailo/calibrate_gliner_projection.py heads.safetensors chip.npy teacher.npy positions.json ridge.safetensors --train-frames 512 --ridge 100 --prompt-weight 1
python bundle/hailo/refine_gliner_projection.py heads.safetensors ridge.safetensors chip.npy teacher.npy positions.json fitted.safetensors --train-end 512 --validation-end 576
python bundle/hailo/package_gliner_projection.py gliner-small hef-hailo10h-s64 fitted.safetensors gliner-small-fitted
```

The first fits the projection by least squares, the second trains it against
the CPU's span scores with the LSTM and the heads frozen and keeps the epoch
that agrees best with the CPU on frames 512 to 575. The numbers above are from
the last 64 of 640 frames, all from *Alice in Wonderland* and the US
Constitution. The third writes the package. It adds two tensors, keyed by the
digests of the HEF and of the original heads, and refuses a fit made for
others. `hef-hailo10h-s64` is the artifact's name in the encoder's manifest.
The workbench counts the CPU's and the Hailo's execution of one checkpoint as
one voter.

Fit again whenever the HEF changes, and compare labeled spans on text the fit
has not seen. A package is tested on the board with

```sh
GLINER_PACKAGE=<package> TURBO_TEST_DEVICE=hailo cargo test --release -p turbo-gliner \
    --features turbo/hailo --test hailo -- --ignored --nocapture --test-threads=1
GLINER_PACKAGE=<package> TURBO_TEST_DEVICE=hailo cargo test --release -p turbo-kserve \
    --features hailo --test gliner_hailo_served -- --ignored --nocapture
```

The first one's results for these packages, ten short texts at threshold 0.5 and
the medians of 50 runs of one window, with the board's own CPU at F32 beside
it:

| Encoder, window | Chip | Token cosine: mean, lowest | Entities: on both, CPU alone, Hailo alone | Encoder ms: Hailo, CPU | Whole call ms: Hailo, CPU |
|---|---|---|---|---|---|
| small v2.5, 32 | Hailo-10H | 0.994, 0.985 | 30, 0, 0 | 21.0, 46.5 | 54.2, 80.9 |
| small v2.1, 64 | Hailo-10H | 0.990, 0.964 | 32, 0, 2 | 23.9, 51.6 | 42.4, 70.7 |
| multilingual v2.1, 32 | Hailo-10H | 0.983, 0.901 | 30, 1, 0 | 40.3, 93.1 | 52.0, 104.1 |
| small v2.5, 32 | Hailo-8 | 0.979, 0.958 | 30, 0, 0 | 60.2, 45.5 | 84.0, 78.6 |
| small v2.1, 64 | Hailo-8 | 0.973, 0.937 | 31, 1, 1 | 75.6, 50.4 | 85.7, 68.6 |
| multilingual v2.1, 32 | Hailo-8 | 0.971, 0.900 | 29, 2, 0 | 118.6, 90.2 | 126.3, 101.7 |

### A chapter through three GLiNER encoders on a Hailo-10H

A session on the chip and one on the CPU take the same package, so one command
serves both sides, with `backend` as `hailo` or `cpu`. GLiNER2 base v1 finds
the relations on the CPU in both.

```sh
turbo-kserve --listen 127.0.0.1:50051 \
  --model "name=small21,bundle=$small21,device=$backend,sessions=1,max_batch=8,max_seq=64" \
  --model "name=small25,bundle=$small25,device=$backend,sessions=1,max_batch=8,max_seq=32" \
  --model "name=multi,bundle=$multi,device=$backend,sessions=1,max_batch=8,max_seq=32" \
  --model "name=gliner2-cpu,bundle=$relations,device=cpu,sessions=1,max_batch=1,max_seq=128"
```

`max_batch` 8 sends up to eight windows of a text in one run. The default is
one window a run, which costs a Hailo-10H about half its speed on a long text.

Load Chapter I of *Pride and Prejudice* in Analyze, with `person, location` at
0.5 and token windows on, and run each model. For the vote, take all three as
voters with a minimum of two, and gliner2-cpu with `sibling of, spouse of,
lives in` at 0.5, one sentence at a time. On a Raspberry Pi 5:

| Configuration | CPU spans | Hailo-10H spans | On both | CPU time | Hailo-10H time |
|---|---:|---:|---:|---:|---:|
| small v2.1, 64 tokens | 47 | 47 | 44 | 1.94 s | 0.77 s |
| small v2.5, 32 tokens | 48 | 46 | 45 | 3.50 s | 1.69 s |
| multilingual v2.1, 32 tokens | 57 | 58 | 55 | 5.14 s | 1.13 s |
| all three, two of three agree, with relations | 49 | 48 | 45 | 16.35 s | 7.94 s |

Times are the medians of three warm runs, from Analyze to the inspected graph
in the browser. With all three, the GLiNER calls end after 2.9 s on the
Hailo-10H and after 10.8 s on the CPU. The rest is GLiNER2's, which is on the
CPU either way. Both runs find five relations, and the CPU's alone
*Mr. Bennet spouse of wife*.

The [run data](receipts/gliner-hailo-encoders.json) hold every time, the
spans that differ, the edges, the digests of the packages, HEFs and programs,
and the server's memory.

Two receipts from before these encoders, on HailoRT 5.1.1 and 4.23.0, stay for
their graphs and as a comparison:
[small v2.1 on both chips](receipts/gliner-hailo-chapter.json) and
[both small encoders together](receipts/gliner-small-v25-hailo10h-chapter.json).
The second one's saved graphs, one from
[the CPU](receipts/gliner-small-v25-hailo10h/cpu-chapter-i.graph) and one from
[the Hailo-10H](receipts/gliner-small-v25-hailo10h/hailo-chapter-i.graph), open
in Analyze under Graph wire inspector. `cargo test --locked -p turbo-kserve
--test offsets chapter_graphs` imports and exports both without a device and
compares the bytes.

### Multilingual v2.1 as the third 10H voter (experimental)

In the 10H configuration, place the two small encoders on the 10H and
keep multilingual v2.1 on the CPU. That placement kept all six CPU edges
and took 13.50 s against 17.45 s on the CPU in the table below. Every
measured configuration with multilingual on the 10H either drops an edge
or is slower than the CPU.
The opt-in [second pass](#rechecking-uncertain-mentions-on-the-10h) also
recovers the missing relationship on the 10H, with a latency and recall cost.
With both small encoders already on the 10H, moving multilingual to the
10H saved another 3.48 seconds but dropped one of six predicted edges.
The missing edge was `man` → `lives in` → `neighbourhood`. The location
lost quorum. All three runs also predicted the incorrect relationship
`Jane` → `spouse of` → `Lizzy`. Agreement measures reproducibility here.

| Chapter I, two votes required | Warm browser median | Mentions | Exact matches to CPU | Matching CPU edges |
| --- | ---: | ---: | ---: | ---: |
| [CPU](receipts/gliner-multi-v21-hailo10h/cpu-chapter-i.graph) | 17.45 s | 54 | 54 | 6/6 |
| [Both small encoders on 10H](receipts/gliner-multi-v21-hailo10h/mixed-chapter-i.graph) | 13.50 s | 52 | 51 | 6/6 |
| [All three encoders on 10H](receipts/gliner-multi-v21-hailo10h/hailo-chapter-i.graph) | 10.03 s | 50 | 47 | 5/6 |

Open a linked graph in Analyze under Graph wire inspector, then select
Relationships. The [measurements](receipts/gliner-multi-v21-hailo10h-chapter.json)
use the same chapter and labels as above, with **all three** NER windows
set to 32 positions, including multilingual on CPU. GLiNER2 used 128
positions on CPU throughout. Timing covers the Analyze click through the
graph response, taking the median of three runs after one warm-up.
The recurrent layers, scoring and voting also ran on CPU. The saved
10H graph contains 20 mentions with two distinct voters and 30 with three.
Voting accepts overlapping mentions of the same type, such as “wife”
and “his wife”. The comparison requires identical boundaries and labels.

The twelve-block multilingual encoder needs 24 feed-forward projections
at 16 bits. With DFC 5.4.0, the subtraction in the final attention softmax
needed a nine-bit shift. The 10H compiler option `--feed-forward-16`
also selects the decomposed subtraction for 16-bit execution on this
encoder. The six-block recipe stays unchanged.

The standard FP32 export check failed on 116 of 131 frames, with maximum
absolute error 0.000750. For this separate experiment we compared the
lowered encoder with a double-precision reference (maximum error
0.00000488) and checked ONNX output against that reference by relative
L2 error per token (maximum 0.000088). These diagnostics do not satisfy
the normal component-wise check. The normal exporter still rejects this
candidate. The experimental HEF repeated all 640 frames byte for byte,
but median cosine against CPU was only 0.869 across live tokens. After
fitting the projection on 512 frames and selecting on 64, it matched 37
of 51 CPU spans on the remaining 64 frames. Multilingual alone matched
47 of 57 CPU spans in Chapter I. Keep this build out of automatic selection.

#### Why the 10H graph lost an edge

The 10H run had four fewer mentions overall. Seven CPU mentions disappeared
and three appeared only on the device. The missing spans were both instances
of “neighbourhood”, “Michaelmas”, “she” and three instances of “you”.
The new spans were two instances of “I” and one of “he”.

The first “neighbourhood” starts at UTF-16 offset 206. All three CPU
voters called it a location. On the 10H, small v2.1 scored the location
0.5735, small v2.5 scored it 0.4665, and multilingual returned a person
prediction at 0.1906 in a diagnostic run at 0.10. Only one location vote
cleared 0.50. GLiNER2 therefore had no endpoint for the missing edge.
The [individual votes](receipts/gliner-multi-v21-hailo10h-diagnostics.json)
include the other nine differences. The lower diagnostic threshold
retained the labels, boundaries and scores of all original voter predictions.

Changing only the NER threshold to 0.45 in the workbench recovered all
six CPU edges. The [0.45 graph](receipts/gliner-multi-v21-hailo10h/threshold-045-chapter-i.graph)
has 56 mentions, with 51 exact CPU matches and five extra mentions. The
CPU reference remains at 0.50. The relation threshold stays at 0.50.

A [second calibration](receipts/gliner-multi-v21-hailo10h/larger-fit-chapter-i.graph)
used 2,048 training frames and separate 192-frame validation and test
splits from *Alice in Wonderland* and the US Constitution. The 10H
repeated all 2,432 frames byte for byte. No projection blend in the
validation sweep beat the refined projection. It recovered 63 of 89 CPU
spans on the test split, versus 64 for the prior projection, which had
sampled from both books without the same regional split. Neither fit
used Chapter I. At 0.50 the new ensemble matched 46 CPU mentions and
five edges in 9.98 s (warm median). Keep the prior projection for trials.

The 0.45 setting is a Chapter I experiment. Replaying the prior multilingual
head alone on the 192 test frames at 0.45 recovered two more CPU spans
but added four more unmatched spans. Agreement F1 fell from 0.757 to 0.754.
For the larger fit, validation selected 0.40. On those same test frames
it matched 71 of 89 CPU spans and returned 26 unmatched spans (F1 0.763).
These comparisons measure agreement with CPU predictions. They do not
establish accuracy against human annotations or justify a new default.

#### Rechecking uncertain mentions on the 10H

An experimental S32 package can rescore uncertain spans in a second
encoder window. Use the original sealed device bundle and its matching
calibrated heads to build the package.

```sh
python bundle/hailo/package_gliner_projection.py \
  SOURCE_PACKAGE hef-hailo10h-s32 CALIBRATED_HEADS NEW_PACKAGE --centered-rescore
```

Load the new package on the 10H, select it as the multilingual voter in
Analyze and enable **Allow NER windows to split long sentences**. The
changed policy applies only to token windows. CPU, sentence-aligned
windows and existing packages keep their usual scoring. The package
binds the policy to the digests of the HEF and the source heads. An
older runtime refuses this projection. The checkpoint still has one vote.

At the 0.50 cutoff the first pass keeps decoded mentions scoring at
least 0.875. Any span scoring at least 0.125 for some label can be
rechecked if it is compatible with those mentions. Both floors sit a
quarter of the way in: 0.125 is a quarter of the cutoff and 0.875 leaves
a quarter of the room above it. The first pass is a prefilter, so a span
that every original window scores below 0.125 is never rechecked, even
where a balanced window alone would score it over the cutoff. The second
pass scores every requested label in one window per proposed span,
choosing the most whole words on the shorter side and the earliest start
on a tie. Only a score passing the original 0.50 cutoff can produce a
new mention. Spans that cross an original window boundary are never
proposed. Both passes use the 10H encoder and the same projection.

On Chapter I, small v2.1 at 64 positions, small v2.5 at 32 and centered
multilingual at 32 recovered the first “neighbourhood” (UTF-16 units
206-219). Small v2.1 scored it 0.612 and multilingual scored it 0.766.
Small v2.5 abstained. GLiNER2 then scored `man → lives in → neighbourhood`
at 0.998. With its usual window, multilingual scored the location at
0.144. The balanced window moved from source units 171-261 to 169-255.

The [saved 10H graph](receipts/gliner-multi-v21-hailo10h/centered-s64-chapter-i.graph)
has 42 mentions, each present in the original 54-mention CPU reference,
and all six directed edges. Eighteen mentions received two votes and 24
received three. Four browser runs produced the same mentions and edges.
Warm click-to-graph medians were 22.51 s on the 10H and 17.64 s on the
original CPU configuration, so this placement is slower than the CPU on
the same board. [See the Relationships tab](receipts/gliner-multi-v21-hailo10h/centered-s64-workbench.png)
or [its six predictions](receipts/gliner-multi-v21-hailo10h/centered-s64-relations.png).
The second “neighbourhood”, at 3920-3933, is still missing.

Keeping all three windows at 32 recovers [all six edges](receipts/gliner-multi-v21-hailo10h/centered-s32-chapter-i.graph)
and 47 exact CPU mentions in 23.25 s. It returns two additional mentions
(“I” at 749 and “he” at 2996), both already present in the ordinary 10H
graph. The extra “I” at 1864 disappears.

CPU itself changes when small v2.1 moves to 64 positions. That reference
has 49 mentions and seven edges in 17.08 s. The 64/32/32 10H graph matches 40 of those
mentions and six edges. “You” at 3565 and “woman” at 4355 occur only on
the device in this comparison. The additional CPU edge is
`Mr. Bennet → spouse of → wife`. The sample guided this experiment and
the twelve-block HEF still fails the normal FP32 check. Keep automatic
selection unchanged. Open the [matched CPU graph](receipts/gliner-multi-v21-hailo10h/cpu-s64-chapter-i.graph)
or inspect the [timings, per-model votes and exact differences](receipts/gliner-multi-v21-hailo10h/centered-window-comparison.json).
Reproduce either comparison locally with
`cargo run -p turbo-kserve --example compare_ner_graphs -- REFERENCE.graph CANDIDATE.graph`.

The [Hailo-8 workbench comparison](gliner-hailo8-rescoring.md) uses the
same chapter, two-vote ensemble and 0.50 cutoffs on two physical boards.
It includes the saved graphs and the CPU work that remains in the pipeline.

## Device or CPU

A Hailo-8 has no memory of its own, so a frame of one row pays for
loading every context from the host, and a frame is always `fixed_seq`
tokens however few the row holds. The host CPU's time follows the
tokens instead. So for short rows sent one a run the CPU is faster, and
the embed crate's `Calibration` (`analysis/embed/src/calibrate/`) decides
per configuration. `Calibration::measure` runs the sentence vector step
over the caller's texts at each window (tokens a row) and batch (rows a
run) asked, on the device at `Precision::Model` and on the CPU at
`Precision::Exact`, and keeps the lowest cosine of the device's vectors
to the CPU's and the fastest time of each side.
`Calibration::side` gives the device for a configuration where its
cosine clears the floor (0.93 for I8) and it is faster than the CPU, and
the CPU, at `Precision::Exact`, elsewhere; a configuration that was not
measured is an error. The batch is the session's cap on rows a run
(`max_batch`), not the rows a call sends: a call of fewer documents runs
fewer rows, on the side its cap chose, so a document's vectors do not
depend on what else a call sends. The caller's texts are what is timed,
so the short runs at the end of a call are in the times as far as the
texts have them; a caller whose calls are mostly a sentence or two
calibrates and opens the step with a batch of 1.
`Calibration::load_or_measure` keeps the measurement in a directory,
keyed by the bundle, the device, its runtime and driver, the library's
build and what was asked, and `Calibration::annotator` opens the step on
the chosen side. `TURBO_CALIBRATION_FORCE` set to `device` or `cpu`
overrides the choice; any other value is an error. `Dispatch` (below)
also reads `TURBO_CALIBRATION_PREFER`, its preference between the two
sides, on any device: `offload` runs a call on the device unless the
device's time is at least 1.25 times the CPU's, `offload=<margin>` sets
that margin to a number from 0 to 1, and `latency` (or `offload=0`)
runs it on the faster side. Any other value is an error naming the
variable, before anything is measured. Unset, the default is per
backend: `offload` on a Hailo (backend `hailo`), the one device whose
load measurement (below) backs the margin, and `latency` on every other
device, which therefore dispatches as it did before the preference.
The device's cosine must clear the floor under every preference.

Measured on the Hailo-8 (on a Raspberry Pi 5, HailoRT 4.23.0, firmware
4.23.0) with the `"max"` HEF of the bundle above, against the Pi 5's CPU
(4 Cortex-A76 cores, the `cpu` backend at `Precision::Exact`, F32), at
commit 0ddf5820, 2026-10-23. The texts are the 12 documents of
`analysis/embed/tests/data/calibration-texts.txt` three times over (168
sentences); each time is the median of 5 runs of the whole step:

| Window | Rows a run | Min cosine | Hailo-8 | CPU | Runs on |
|---|---|---|---|---|---|
| 16 | 1 | 0.965 | 2996 ms | 1632 ms | CPU |
| 16 | 8 | 0.965 | 1239 ms | 1477 ms | Hailo-8 |
| 16 | 32 | 0.965 | 640 ms | 1394 ms | Hailo-8 |
| 32 | 1 | 0.962 | 1602 ms | 1521 ms | CPU |
| 32 | 8 | 0.962 | 671 ms | 1393 ms | Hailo-8 |
| 32 | 32 | 0.962 | 351 ms | 1385 ms | Hailo-8 |
| 64 | 1 | 0.949 | 799 ms | 1294 ms | Hailo-8 |
| 64 | 8 | 0.949 | 334 ms | 1242 ms | Hailo-8 |
| 64 | 32 | 0.949 | 176 ms | 1243 ms | Hailo-8 |
| 128 | 1 | 0.935 | 504 ms | 1150 ms | Hailo-8 |
| 128 | 8 | 0.935 | 223 ms | 1109 ms | Hailo-8 |
| 128 | 32 | 0.935 | 133 ms | 1125 ms | Hailo-8 |

The crossover is at one row a run: the CPU wins up to 32 tokens a row
and the Hailo-8 from 64. From 8 rows a run the Hailo-8 wins at every
window, by 1.2 times at 16 tokens and 8 rows and up to 8.4 times at 128
tokens and 32 rows. Every window clears the floor. The same measurement
on the Hailo-8 on a Compute Module 5 gives the same cosines, device times
within 0.2% and CPU times within 5%, and the same choice at every
configuration. Opened through the calibration, each configuration ran
on the side chosen, within 10% of that side's measured time, and gave a
document sent alone the vectors it got among the rest. One sentence sent
alone took 14.1 ms on the Hailo-8 and 7.5 ms on the CPU at every
configuration: a call that small, sent to a session whose batch chose
the Hailo-8, spends about 6.5 ms more than the CPU would.

`Dispatch` chooses per call instead of per configuration: it holds the
step on the Hailo-8 and on the CPU at one window and cap, and runs each
call whole on one side. A call the calibration timed (the whole set, its
first sentence alone or its first text alone) is judged by its median
time on each side over every cap it was timed at; any other by each
side's cost, fitted to the calibration's times as a cost a run, a row
and a token. The preference in force picks the side from those two
times: on a Hailo by default the device unless it is 25% or more slower
than the CPU, under `latency` (the default elsewhere) the faster. The
margin is there because a time
taken on a quiet machine does not count what a call on the CPU takes
from everything else: on the Hailo-8 on a Raspberry Pi 5 at commit
89e6a6ae, with two or four busy processes beside it, a batch of one
128-token row took 14.1 ms on the Hailo-8 throughout but 41.0, 82.2 and
100.5 ms on the CPU, and 32 rows took 94.4, 94.5 and 106.6 ms on the
Hailo-8 against 1307, 2208 and 2625 ms on the CPU; beside four busy
processes, each kept 86% of its idle rate while the Hailo-8 ran the 32
rows and 52% while the CPU did. The calibration keeps each side's fastest time, since
another process on the machine can only slow a run, and times each side
in blocks of its own runs (device, CPU, CPU, device, each after one
untimed run), as the dispatch test times them: timed in turns of one
run each, the calibration put a document's CPU time 7% or more above
the test's at window 32 and cap 1 on the Hailo-8's host, and a call's runs,
rows and tokens are planned the way it runs. Each document's layers
record the side that made its vectors. Through one instance on the
Hailo-8 on a Raspberry Pi 5 at commit 5f46f682, 2026-10-24, the middle
of six medians each (dispatched, then the step fixed on the Hailo-8 and
on the CPU, in ms):

| Window | Cap | One sentence | One document | All 168 sentences |
|---|---|---|---|---|
| 16 | 1 | CPU 7.5 (14.1, 7.5) | CPU 46.6 (84.5, 47.0) | CPU 1619 (2999, 1617) |
| 16 | 8 | CPU 7.6 (14.1, 7.5) | CPU 41.5 (41.9, 41.5) | Hailo-8 1242 (1239, 1417) |
| 16 | 32 | CPU 7.6 (14.1, 7.6) | CPU 41.3 (41.9, 41.3) | Hailo-8 640 (640, 1424) |
| 32 | 1 | CPU 7.5 (14.1, 7.5) | Hailo-8 42.2 (42.2, 42.7) | CPU 1514 (1605, 1511) |
| 32 | 8 | CPU 7.5 (14.1, 7.5) | Hailo-8 35.2 (35.2, 40.5) | Hailo-8 675 (674, 1398) |
| 32 | 32 | CPU 7.6 (14.1, 7.6) | Hailo-8 35.2 (35.2, 40.7) | Hailo-8 351 (351, 1387) |
| 64 | 1 | CPU 7.5 (14.1, 7.5) | Hailo-8 28.2 (28.2, 36.0) | Hailo-8 802 (802, 1290) |
| 64 | 8 | CPU 7.6 (14.1, 7.6) | Hailo-8 28.2 (28.2, 35.4) | Hailo-8 337 (337, 1252) |
| 64 | 32 | CPU 7.6 (14.1, 7.6) | Hailo-8 28.2 (28.2, 35.6) | Hailo-8 176 (176, 1243) |
| 128 | 1 | CPU 7.5 (14.1, 7.5) | Hailo-8 14.1 (14.1, 31.7) | Hailo-8 507 (507, 1144) |
| 128 | 8 | CPU 7.6 (14.1, 7.6) | Hailo-8 14.1 (14.1, 32.0) | Hailo-8 223 (223, 1107) |
| 128 | 32 | CPU 7.6 (14.1, 7.6) | Hailo-8 14.1 (14.1, 32.3) | Hailo-8 133 (133, 1122) |

On both boards every call ran whole on one side, both boards chose the
same side in every one of the 36 cells, and the side was the faster
wherever the two sides' six rounds did not overlap. They overlapped in
two cells, both on the Compute Module 5, and both ran on the CPU: one
document at window 16 and cap 8 (Hailo-8 41.91 ms, 41.89 to 41.91; CPU
41.31 ms, 41.29 to 44.75) and at window 16 and cap 32 (Hailo-8 41.92 ms,
41.90 to 41.99; CPU 41.25 ms, 41.16 to 41.94). The Hailo-8's times on
the two boards were within 0.23% of each other and the CPUs' within
2.6%.

What dispatch adds is read from six pairs of the dispatched call and the
step fixed on the side it chose, timed back to back: the middle
difference of the quiet pairs, those whose two times are each within
the board's window of the fastest on their side. The window comes from
six pairs of the fixed step timed against itself at the start of each
set: the narrowest part of the fastest time that holds four of them,
never under 0.5%, and a set whose window is over 5% gives no reading.
When none of three sets is quiet, all eighteen pairs are read at once:
their middle difference, held to the middle gap between two runs of the
step against itself (never under 0.5% of the fixed time, and no
reading over 5%).
The receipt's final percentage is the allowance used by that reading,
including the pooled allowance when the last individual set was noisy.
The `pairs` line retains each dispatch/fixed pair in ms, and `self-pairs`
retains every attempt's fixed/fixed pairs and its window as a fraction
(for example, `0.005` means 0.5%). Pair values retain their full floating
point precision so the reading can be checked from the log.
On the Hailo-8 boards the window is 0.5%, the value the readings below
were taken with. Planning a call took 0.001 to
0.08 ms. The reading was -0.05 to +0.72 ms on the Raspberry Pi 5 and
-0.02 to +3.90 ms on the Compute Module 5, and at most 0.35% of the
fixed time in every cell (the Compute Module 5's one sentence at
window 128 and cap 8, +0.027 ms); the largest in ms, +3.90 ms, is 0.26%
of the Compute Module 5's whole set at window 32 and cap 1, on the CPU.
One cell gave no reading: the Raspberry Pi 5's whole set at window 16
and cap 1, which ran on the CPU (dispatched 1618.9 ms; CPU 1616.7 ms,
1610.7 to 1620.5; Hailo-8 2998.7 ms, 2998.6 to 2998.7). Fewer than four
of its six pairs were quiet in each of three sets, so the test reported
it inconclusive. At commit 931116bc, 2026-11-06, with the offload
preference and the calibration timing each side in blocks, the run
under `TURBO_TEST_REQUIRE_HAILO=1` on the same board passed with every
cell read: that cell ran on the CPU (dispatched 1227.1 ms; CPU 1225.3
ms, 1222.5 to 1230.1; Hailo-8 2998.6 ms, 2998.6 to 2998.7) and dispatch
added +2.001 ms, 0.164% of the fixed time, on the second set of pairs.
The next run passed too (+2.221 ms, 0.177%); a third left one cell, one
sentence at window 64 and cap 8, inconclusive. Every other reading
was within the planning time and 0.5% of the fixed time, which the test
then required.

On the Hailo-10H (on a Raspberry Pi 5, HailoRT 5.1.1, firmware 5.1.1),
which has memory of its own, the same measurement at commit 67e1327b
(the CPU then timed at `Precision::Model`, which computes this model in
F32 as `Precision::Exact` does) chose the device at every configuration:
its slowest, 16 tokens and one row a run, took 1025 ms. At commit
9edfef03, 2026-11-07, six runs under `TURBO_TEST_REQUIRE_HAILO=1` ran
every cell on the device with no device error, and the whole set at
window 16 and cap 1 read every time (device 1018 to 1027 ms, CPU 1253 to
1277 ms, dispatch adding -0.21% to +0.29%). Each run still failed: 15 to
22 of the smaller calls, whose own runs on the 10H spread 1% to 3%,
never gave four pairs within 0.5%, and once one sentence read +0.524%.
Turning PCIe link power saving off moved this little (15 and 17
inconclusive against 16 to 22), so the spread is the 10H's own, which is
why the window is measured per board.

## Testing on a Hailo machine

From the workspace root. Every test in `core/tests/hailo.rs` that needs a
device fails when the backend lists none: a build with the hailo
backend that finds no device has run nothing on one.
`TURBO_TEST_REQUIRE_HAILO=0` lets such a test pass with a line saying it
was skipped, for a host that has no Hailo device.

```
# The full suite includes CPU conformance on the bundled fixtures.
env -u TURBO_TEST_REQUIRE_HAILO -u TURBO_TEST_DEVICE -u TURBO_TEST_BUNDLE \
    cargo test -p turbo --features hailo

export TURBO_TEST_REQUIRE_HAILO=1

# The Hailo-only tests, with a bundle that has a HEF for the device, and
# conformance on it (docs/conformance.md):
TURBO_TEST_BUNDLE=<bundle-dir> \
    cargo test --release -p turbo --features hailo --test hailo -- --include-ignored --nocapture
TURBO_TEST_BUNDLE=<bundle-dir> TURBO_TEST_DEVICE=hailo \
    cargo test --release -p turbo --features hailo --test conformance -- --include-ignored --nocapture

# Host-only session lifecycle, device registry and ownership checks using
# the HailoRT headers under TURBO_HAILORT_ROOT/include. No linked HailoRT
# or device required.
cargo test -p turbo --test hailo_frame_ownership -- --include-ignored

# Sessions used again and released after frames missed their timeout (in a
# binary of its own, since it sets TURBO_HAILO_FRAME_TIMEOUT_MS):
TURBO_TEST_BUNDLE=<bundle-dir> \
    cargo test --release -p turbo --features hailo --test hailo_release -- --include-ignored --nocapture
```

The tests that need a bundle are ignored without `--include-ignored`,
and fail if `TURBO_TEST_BUNDLE` is not set.
The listing test compares the devices listed with what
`hailo_scan_devices` returns, and each one's `arch` with its PCI device
id in sysfs (`1e60:45c4` is a Hailo-10H; `1e60:2864` a Hailo-8 or
Hailo-8L). HailoRT writes `hailort.log` into the directory a test runs
in.
