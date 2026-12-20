# The chunker's size weight

`turbo-chunker` prices every chunk it could cut: the boundary that closes
it, plus a penalty for its distance from the budget's target. This page
says what the weight of that penalty means, which value each caller
passes, and what the value does to the chunks on a real corpus.

## What the weight means

A chunk of `size` tokens pays
`size_weight * (size - target)^2 / target^2`, rounded down. A chunk a
whole target away from the target, which is one of twice the target's
size or an empty one, pays exactly `size_weight`.

The weight is in the units boundary costs are in. With the default costs
a section start is free, a heading costs 100, the end of a paragraph 400,
a gap between list items 600 and a plain sentence boundary 1,000. So a
weight of 1,000 prices a whole target of distance as one sentence cut,
and it means the same at every target, because the distance is already
divided by the target.

| Caller | Size weight |
| --- | --- |
| `AnalyzeDocumentProgressive` (`AnalyzePipelineRequest`, `turbo:chunker`) | `ChunkBudget.size_weight` when non-zero; 1,000 when 0 or `chunk_budget` is unset |
| `ProjectChunks` with `strategy_budgets` | each `BudgetSpec.size_weight`, as set (0 is 0) |
| `ProjectChunks` strategy matrix with no budgets listed | 1,000 |
| `turbo-eval` (`--size-weight`) and its committed chunker records | 1,000 |

The pipeline used to pass twice the target. That value grows with the
target: at a target of 32 it is 64, under a fifth of a paragraph
boundary, and the target hardly pulls; at a target of 4,096 it is 8,192,
eight sentence boundaries. The measurement below compares it with the
1,000 default the pipeline passes now.

## Measured on the Qasper test split

[Qasper v0.3](https://github.com/allenai/qasper) supplies real paper
texts, section layout, questions and evidence. Its data licence is CC BY
4.0. The [aggregate receipt](receipts/chunker-4479/qasper.json) holds
every setting, the input hashes and the counts.

All 416 test papers and 1,451 questions were used, without tuning: 76,174
sentences, 1,506,101 tokens, 5,663 section starts and 3,395 evidence
spans. The chunker runs as the pipeline runs it: Markdown structure, the
default boundary costs, sections as hard limits, two tokens of overhead
and a target of half the maximum. A token is a word, not a model's
subword, so no embedding model is involved. Each paper is laid out twice:
as plain text, where the structure is paragraphs only, and with each
section name as a `##` heading.

The sweep (`turbo_chunker::eval::sweep`) scores each setting. Evidence
IoU is its oracle measure: for each evidence span, the chunks that
overlap it, so it says how tightly the cuts wrap the evidence. A mean
counts the two overhead tokens of every chunk. Retrieval
is the corpus-wide BM25 posting index with English terms, k1=1.2 and
b=0.75, over each setting's chunks.

**Plain text (paragraphs only)**

| Max / target | Weight | Chunks | Mean / target | Evidence IoU (oracle) | Document nDCG@10 | Evidence recall@5 | Evidence precision@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 / 32 | 64 (twice the target) | 31,181 | 1.57 | 0.776 | 0.3764 | 0.069 | 0.0477 |
| 64 / 32 | 1000 | 35,049 | 1.41 | 0.851 | 0.3810 | 0.063 | 0.0501 |
| | change | +12% | | +0.075 | +0.0046 | -0.006 | +0.0023 |
| 128 / 64 | 128 (twice the target) | 15,259 | 1.57 | 0.641 | 0.3819 | 0.116 | 0.0431 |
| 128 / 64 | 1000 | 18,346 | 1.31 | 0.746 | 0.3803 | 0.110 | 0.0465 |
| | change | +20% | | +0.105 | -0.0016 | -0.006 | +0.0034 |
| 254 / 127 | 254 (twice the target) | 7,707 | 1.55 | 0.407 | 0.3779 | 0.170 | 0.0334 |
| 254 / 127 | 1000 | 9,814 | 1.22 | 0.514 | 0.3771 | 0.157 | 0.0381 |
| | change | +27% | | +0.106 | -0.0008 | -0.013 | +0.0047 |
| 510 / 255 | 510 (twice the target) | 4,425 | 1.34 | 0.240 | 0.3755 | 0.210 | 0.0250 |
| 510 / 255 | 1000 | 4,984 | 1.19 | 0.270 | 0.3729 | 0.198 | 0.0266 |
| | change | +13% | | +0.030 | -0.0027 | -0.012 | +0.0017 |
| 2046 / 1023 | 2046 (twice the target) | 1,368 | 1.08 | 0.074 | 0.3643 | 0.310 | 0.0123 |
| 2046 / 1023 | 1000 | 1,274 | 1.16 | 0.070 | 0.3644 | 0.313 | 0.0119 |
| | change | -7% | | -0.004 | +0.0001 | +0.002 | -0.0005 |
| 254 / 200 | 400 (twice the target) | 7,557 | 1.01 | 0.399 | 0.3799 | 0.171 | 0.0329 |
| 254 / 200 | 1000 | 7,445 | 1.02 | 0.390 | 0.3788 | 0.169 | 0.0322 |
| | change | -1% | | -0.009 | -0.0011 | -0.002 | -0.0007 |

**Markdown (section names as headings)**

| Max / target | Weight | Chunks | Mean / target | Evidence IoU (oracle) | Document nDCG@10 | Evidence recall@5 | Evidence precision@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 / 32 | 64 (twice the target) | 32,463 | 1.51 | 0.799 | 0.3778 | 0.070 | 0.0498 |
| 64 / 32 | 1000 | 35,354 | 1.39 | 0.853 | 0.3796 | 0.066 | 0.0516 |
| | change | +9% | | +0.054 | +0.0018 | -0.004 | +0.0018 |
| 128 / 64 | 128 (twice the target) | 16,716 | 1.44 | 0.694 | 0.3824 | 0.116 | 0.0460 |
| 128 / 64 | 1000 | 18,869 | 1.28 | 0.760 | 0.3787 | 0.111 | 0.0477 |
| | change | +13% | | +0.066 | -0.0038 | -0.005 | +0.0017 |
| 254 / 127 | 254 (twice the target) | 9,742 | 1.23 | 0.508 | 0.3830 | 0.164 | 0.0390 |
| 254 / 127 | 1000 | 10,976 | 1.10 | 0.561 | 0.3798 | 0.151 | 0.0399 |
| | change | +13% | | +0.054 | -0.0032 | -0.013 | +0.0009 |
| 510 / 255 | 510 (twice the target) | 7,060 | 0.84 | 0.374 | 0.3892 | 0.186 | 0.0321 |
| 510 / 255 | 1000 | 7,372 | 0.81 | 0.391 | 0.3874 | 0.188 | 0.0344 |
| | change | +4% | | +0.017 | -0.0018 | +0.001 | +0.0022 |
| 2046 / 1023 | 2046 (twice the target) | 6,098 | 0.24 | 0.324 | 0.3944 | 0.200 | 0.0285 |
| 2046 / 1023 | 1000 | 6,097 | 0.24 | 0.324 | 0.3944 | 0.200 | 0.0285 |
| | change | -0% | | -0.000 | -0.0000 | +0.000 | -0.0000 |
| 254 / 200 | 400 (twice the target) | 9,710 | 0.79 | 0.506 | 0.3843 | 0.164 | 0.0387 |
| 254 / 200 | 1000 | 9,578 | 0.80 | 0.496 | 0.3854 | 0.167 | 0.0389 |
| | change | -1% | | -0.010 | +0.0011 | +0.003 | +0.0002 |

What the rows show:

- Up to a maximum of 254 twice the target gives the number of chunks of
  no weight at all, or nearly: a mean of 50.3 tokens against 50.3 at
  64/32, 100.7 against 100.7 at 128/64 and 197.4 against 201.2 at
  254/127, on plain text. The weight still moves where the cuts fall, in
  409 to 416 of the 416 papers, but the chunks fill toward the maximum,
  about 1.55 times the target.
- On plain text, at 1,000 the mean falls to 1.2 to 1.4 times the target
  and evidence IoU rises by 0.03 to 0.11 at every maximum up to 510.
  With headings the direction is the same and the effect smaller: IoU
  rises by 0.02 to 0.07. That costs 4% to 27% more chunks.
- BM25 document nDCG@10 moves by at most 0.005 either way. Evidence
  recall@5 falls a little with smaller chunks and evidence precision@5
  rises a little.
- At 2046/1023 twice the target is 2,046 and the direction turns:
  1,000 gives slightly larger chunks.
- With headings and a maximum larger than most sections, the weight
  changes nothing: the sections decide.

These are one English corpus of scientific papers, word tokens, and
lexical retrieval. Section starts are a silver boundary reference, not
human topic labels. No significance claim and no dense retrieval claim
is made.

## Reproduce

Fetch the Qasper test archive from the URL in
`analysis/eval/src/sets/qasper.rs`. The example checks its SHA-256, checks
that every evidence span and every chunk reads the same in both layouts,
and writes aggregates only, no corpus text.

```sh
cargo run --locked --release -p turbo-eval --example size_weight_sweep -- \
  "$QASPER_ARCHIVE" qasper-size-weight.json
```

Two runs give the same bytes.
