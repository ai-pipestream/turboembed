# Rule date, time, money and percent entities against gold (#1731)

Exact-span F1 of the deterministic `date`, `time`, `money` and `percent`
entities against gold, beside spaCy `en_core_web_trf` and Stanza on the
same text. A match is the same UTF-8 byte span and the same type; each
document counts its distinct spans. Intervals are each system's F1 minus
the base's, over 1,000 paired bootstrap resamples of whole documents
(seed 1731, 2.5th to 97.5th percentile).

Two rule rows:

- `served` is what the server answers: `AnalyzeDocumentProgressive` with
  `turbo-sentdetect:rules`, `turbo-tokenize:uax29-untyped` and
  `turbo-namefind:rule-entities`, which adds the money, quantity,
  temporal and time extractors, projects `turbo:times` with
  `TimeEntityFilter::DatesAndTimes` and resolves dates and clock times
  against `turbo:temporal` (grammar dates with no numeric twin such as
  `tomorrow` are kept, date-and-clock mentions are split;
  docs/grpc-analysis.md). The spans come from `turbo-kserve`'s
  `rule_entities_served` example, which starts a real server on a
  loopback port with no model. **This row is the deterministic baseline**
  and the base of every interval below.
- `rules` is the library pipeline of
  `analysis/query/tests/rule_entities_gold.rs` (`RuleEntityProjector` and
  `ConsensusEntityMerger` over the temporal, time, money and quantity
  layers), which takes dates from `turbo:temporal` alone and only clock
  times from `turbo:times` (`TimeEntityFilter::ClockTimesOnly`). It was
  the only rule row of the first record; it stays as the library's
  regression row.

The only references are gold, the rules themselves and the two peers (#1509).

## MASC held-out documents, `date`

MASC 3.0.0, corpus SHA-256 `445449f5...afd` (4,425 files), the recipes'
split (documents at 9 modulo 10, Twitter genre excluded): the 39 held-out
documents with a named entity layer, 443 gold `date` spans, none
discontinuous. 85 of them are among the entities MASC places in no single
sentence; spans are scored over the whole document, so they count.

| system | tp | fp | fn | precision | recall | F1 | vs served (95%) |
|---|---|---|---|---|---|---|---|
| served (the deterministic baseline) | 173 | 192 | 270 | 0.4740 | 0.3905 | 0.4282 | |
| rules (library, clock times only) | 68 | 57 | 375 | 0.5440 | 0.1535 | 0.2394 | -0.1888 [-0.3173, -0.1164] |
| spaCy 3.8.7 `en_core_web_trf` 3.8.0, `DATE` | 242 | 250 | 201 | 0.4919 | 0.5463 | 0.5176 | +0.0894 [-0.0199, +0.2482] |
| Stanza 1.10.1 OntoNotes, `DATE` | 198 | 183 | 245 | 0.5197 | 0.4470 | 0.4806 | +0.0524 [-0.0165, +0.1665] |

The MASC NE head of #1730 has no trained checkpoint yet, so it has no row.

Reading note: the served rules lead the library row by 105 more true
spans, from the grammar dates the library leaves to `turbo:temporal`
(weekdays, months, seasons, `today`, `last night`, decades). Both peers
still score higher, but neither interval excludes zero. MASC's `date`
is wider than the rules' date: the commonest gold spans the served rules
miss are deictic and vague times (`now` or `Now` 19, `tonight` 10,
`night` 9), decades and centuries written with or without an article
other than MASC's (`the 1990s` 6 missed beside `1990s` 4 extra, `21st
century` 5 missed beside `the 21st century` 5 extra), and durations
(`7 years`, `ten years`, `three days`), which the rules leave alone by
design. Of the 192 served spans not in gold, 30 are one timestamp
(`2008-11-10`) repeated in the page furniture of
`data/written/ficlets/1402`, many are e-mail header weekdays and dates
(`Wed`, `Tue`, `28 Nov 2000`) and full dates that MASC leaves
unannotated, and some are wrong readings: the verb `sat` as Saturday,
`Bo'sun` as Sunday, and street, bill and part numbers (`Suite 1950`,
`AB 1890`, `ISO 8859/1`) as years. Those are #5012.

## The reviewed set, all four types

The four documents of `analysis/query/tests/support/rule_entities_corpus.rs`
(32 gold spans: 12 `date`, 6 `time`, 8 `money`, 6 `percent`). The set was
written for the rules and reviewed against them, so the rules' 1.0 is a
regression floor, not a ranking. The served pipeline gives the same 32
spans.

| system | date | time | money | percent | micro F1 | micro vs served (95%) |
|---|---|---|---|---|---|---|
| served | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | |
| rules (library) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] |
| spaCy `en_core_web_trf` | 0.9167 | 0.2857 | 0.2353 | 1.0000 | 0.6269 | -0.3731 [-0.5000, -0.2063] |
| Stanza OntoNotes | 0.8696 | 0.7273 | 0.3750 | 1.0000 | 0.7419 | -0.2581 [-0.4000, -0.0714] |

Reading note: the peers' `money` misses are mostly OntoNotes span
conventions, not missed amounts: OntoNotes leaves the currency symbol out
(`4,500` for `$4,500`, `75.50` for `£75.50`), and spaCy splits `$350K`.
spaCy's `time` spans take a following word (`9:30am and`) or split `5pm`.
Both peers type `3 hours` as `time`. With four documents the intervals
are wide.

## Reproduce

The peer images are built from `analysis/eval/reference/peers/spacy-trf`
and `analysis/eval/reference/peers/stanza`; the runs used image IDs
`sha256:4ec00d0f...0496` (spaCy 3.8.7, `en_core_web_trf` 3.8.0, torch as
the image reports it, 2.15.0) and `sha256:968c0e5e...b1ee6` (Stanza
1.10.1), on CPU with no network.

```sh
cargo build --release -p turbo-query --example rule_entities_gate
cargo build --release -p turbo-kserve --example rule_entities_served
G=target/release/examples/rule_entities_gate
S=target/release/examples/rule_entities_served
P=analysis/eval/reference/peers
$G export --set masc --masc MASC-3.0.0 --out masc.jsonl
# masc.jsonl: sha256 2389f9ebb8f0b460b532e2fd9d03d2c7477ae95173fe1ac83f89cba918300edb
$G export --set reviewed --out reviewed.jsonl
# reviewed.jsonl: sha256 5126146999e27b36265dc5aa442a2a268979bf5bc6ba5613eb50b3f371a475e7
for set in masc reviewed; do
  $S --docs $set.jsonl --out $set.served.jsonl
  docker run --rm --network none -v "$PWD/$P/spacy:/s:ro" -v "$PWD:/d" --entrypoint python \
    turbo-peer-spacy-trf:3.8.7 /s/span_predict.py /d/$set.jsonl /d/$set.spacy-trf.jsonl en_core_web_trf
  docker run --rm --network none -v "$PWD/$P/stanza:/s:ro" -v "$PWD:/d" --entrypoint python \
    turbo-peer-stanza:1.10.1 /s/span_predict.py /d/$set.jsonl /d/$set.stanza.jsonl
done
for set in masc reviewed; do
  $G score --set $set --masc MASC-3.0.0 --peer served=$set.served.jsonl \
    --peer spacy-trf=$set.spacy-trf.jsonl --peer stanza=$set.stanza.jsonl --base served --out $set.json
done
```

`--masc` is only read for the `masc` set. MASC 3.0.0 is the archive the
recipes pin (`turbo_train_recipes::masc::RELEASE`, SHA-256
`0b300d96...8493`); its files hash to the corpus digest in `masc.json`.

The served and peer prediction files of these runs are in
`predictions/`; the receipts name each by SHA-256, so `score` reproduces
the tables from them without rerunning the server or a peer. The served
files were made at the commit that added the served row; rerunning
`rule_entities_served` on a later main shows what the grammar's changes
since then did to the baseline. Both peer runs together took under three
minutes on a 16-core desktop CPU.
