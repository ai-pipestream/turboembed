# The tagger's BiLSTMs on the Intel NPU (#860)

Device: `Intel(R) AI Boost` in an Intel Core Ultra 7 265T, NPU driver
32.0.100.4778 (Level Zero 0.15.21738), Windows 11 Pro. OpenVINO nightly
2026.5.0 (`2026.5.0-23311-786052d995f`), the build that machine's other
receipts use. Library at `bf37e752d26e2ba6eb8ca98496b9f5b81eb92a05`, release.

The question is whether the NPU beats the CPU packed path. In batches it
beats that path on one thread and loses to it on threads (the second
table). So nothing here is a backend: `lstm_npu.py` builds the two
networks as static OpenVINO graphs at the trainer's default sizes, with
random weights, and times synchronous calls. It pads every row to 40 words (or characters)
and holds the live states to the same LSTM computed in F64.
`sentence_lstm_timing` in `analysis/postag/tests/bilstm_batched.rs` times
the sentence BiLSTM alone on the CPU packed path over sentences of 1 to
40 words, and `batched_tagger_timing` the whole tagger.

## Against one thread

The library commit above computes a run on its caller's thread. Medians
of three interleaved rounds in ms, from `timing.log`. A round is a p50 of
200 calls of the OpenVINO graphs, 50 of the library's sentence BiLSTM and
15 of the whole tagger:

| Sentences (words) | Sentence BiLSTM, CPU packed | on the NPU | on OpenVINO's CPU | Whole tagger, CPU packed, words cached |
| ---: | ---: | ---: | ---: | ---: |
| 1 (8) | 0.099 | 1.279 | 0.503 | 0.128 |
| 32 (641) | 5.786 | 2.061 | 2.247 | 8.413 |
| 64 (1201) | 10.812 | 3.366 | 3.975 | 15.626 |
| 256 (5519) | 51.021 | 13.345 | 15.427 | 72.695 |

- In batches the NPU runs the sentence BiLSTM 2.8, 3.2 and 3.8 times as
  fast as the CPU packed path. For one sentence it is 13 times slower.
- The NPU computes in F16. Its states differ from F64 by at most 1.1e-3,
  so it can only be a FASTEST tier: MODEL's bound on a device is 1e-5.
- OpenVINO's CPU plugin runs the same graph, padding included, on the same
  processor in 9 to 18% more time than the NPU in batches and 2.5 times
  as fast for one sentence, so most of the NPU's lead is over a single
  thread.
- One word per row, the character BiLSTM takes 1.4 ms for 1 word, 2.1 ms
  for 64 and 7.4 ms for 256 on the NPU.
- A graph takes 0.5 to 1.0 s to compile, once per shape.

## Against the threads

The same tests at `a8fc51549`, one thread, and at `7ff877ffa32e`, which
runs `turbo::cpu::lstm` on the machine's 20 processors, with the script on
the NPU in the same three rounds. Medians in ms, from `threads.log`:

| Sentences (words) | Sentence BiLSTM, one thread | on threads | on the NPU |
| ---: | ---: | ---: | ---: |
| 1 (8) | 0.139 | 0.109 | 1.272 |
| 32 (641) | 8.429 | 1.203 | 2.391 |
| 64 (1201) | 15.824 | 1.680 | 3.575 |
| 256 (5519) | 74.504 | 6.720 | 13.883 |

The CPU packed path is about twice as fast as the NPU in batches and 12
times as fast for one sentence, and it computes in F32. The NPU gets no
form of the tagger's LSTM.

## The device

The NPU did the work: during a 50-call run of the script its adapter's
running time (the Windows `GPU Engine` counters) was 1647 ms with device
NPU and 0.1 ms with device CPU. That pair ran on OpenVINO 2026.3.0 and is
not in the logs.

The word graph's time includes the output layer, one product a direction.
It leaves out what a backend adds on the host: padding and reversing the
rows, adding the two directions' emissions, and the CRF.

    python lstm_npu.py NPU --calls 200
    cargo test --release -p turbo-postag --test bilstm_batched -- --include-ignored --nocapture --test-threads 1 timing
