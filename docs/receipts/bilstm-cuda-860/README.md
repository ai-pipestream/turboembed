# The BiLSTM-CRF tagger on an RTX 4080 SUPER (#860)

`turbo-bench tag`, release build of
`b3ab1f651df6adc03383b654221e5e99d2ac55e9` with `postag,cuda`. GPU: NVIDIA
GeForce RTX 4080 SUPER, driver 620.73.04. CPU: AMD Ryzen 9 9950X3D.

The question is whether the GPU beats the CPU packed path. Against one CPU
thread it does from 32 sentences a call. Against 16 threads it does not: it
is slower at 1 and 32 sentences a call and level at 256.

- Model: a BiLSTM-CRF bundle trained for this run by the repository's
  trainer at its defaults (5 epochs) on UD English EWT r2.18's training
  split; `postag.json` SHA-256
  `7e1a9b4e3c8125ad0d9bd4fbccd091474dcd4e89d3ee81204b4521d13c21d50c`, not in
  the repository.
- Corpus: that release's test split, `en_ewt-ud-test.conllu`, SHA-256
  `fa024f43dc5da3c5ac02563bc9bd0e974f46cbb1560823976a8f342a37dc494a`, 2,077
  sentences and 25,094 words, not in the repository.
- `runs.tsv`: every run. Three repetitions (`quiet-1` to `quiet-3`) of the
  GPU (`cuda`), the CPU on one thread (`cpu1`, `--cpus 6`) and on 16 threads
  (`cpu16`, `--cpus 0-15`), both tiers, 1, 32 and 256 sentences a call,
  interleaved, 30 warm passes a run.
- `benchmarks/records/tag/rtx4080super.cuda.*.f41653bb.b3ab1f651df6.json`:
  for each tier and size, the GPU record of the repetition with the median
  warm speed.

Warm words a second, median of the three repetitions:

| Sentences a call | Tier | RTX 4080 SUPER | CPU, 1 thread | CPU, 16 threads |
| ---: | --- | ---: | ---: | ---: |
| 1 | MODEL | 89,990 | 150,254 | 146,251 |
| 1 | FASTEST | 85,670 | 126,759 | 130,610 |
| 32 | MODEL | 455,002 | 233,046 | 500,165 |
| 32 | FASTEST | 446,783 | 237,793 | 562,866 |
| 256 | MODEL | 687,190 | 241,483 | 648,741 |
| 256 | FASTEST | 680,346 | 236,628 | 651,170 |

- Against one thread the GPU is 0.6 to 0.7 times as fast at 1 sentence a
  call, 1.9 to 2.0 times at 32 and 2.8 to 2.9 times at 256.
- Against 16 threads it is 0.6 to 0.7 times as fast at 1, 0.8 to 0.9 times
  at 32, and 1.04 to 1.06 times at 256, inside the spread between
  repetitions.
- FASTEST is not faster than MODEL on this GPU at any size.
- Every run, on both devices and both tiers, tags 23,815 of the 25,094 words
  as the corpus does (94.90%).
- The GPU did the work. In the 18 GPU runs the tool's own process peaked at
  17 to 81% GPU compute (`pid_sm%_samples`, one sample a second); in the 36
  CPU runs it stayed at 0 to 1%.
- The machine was in use: the one-minute load was 12 to 47
  (`load_before`, `load_after`), which the 16-thread CPU numbers feel most.
