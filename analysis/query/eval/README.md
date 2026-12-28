# Date-range correctness (#4628)

Run from the repository root, with Python 3.10 or newer, Git, tar, Cargo and
both revisions available locally. Use a new output directory for each run.

```sh
python3 -B -m unittest discover -s analysis/query/eval
python3 -B analysis/query/eval/compare.py target/date-eval
```

The default comparison uses the main commit before #4606
(`b48db713d3d80610268c09e0ae0e3799f410cab5`) and the optimized PR
(`b3d2ce9162d014012d9327e4537e3afb96ad0192`). Use `--base REV --head REV`
to compare other trusted local revisions. The driver builds the same Rust
example in a fresh archive of each revision. It passes only the case ID,
language and input text to the collector. It never changes the checkout.

The example is this checkout's `analysis/query/examples/date_readings.rs`,
copied over each archive's own, so one collector reads both revisions. Each
revision must offer what it calls: the six `TimeAnnotator` constructors and
`find`, `OnePassQueryAnalyzer::builder` with a default language and a
reference date, and the filter payloads it prints. A revision without them
does not build, and the comparison stops there.

The collector reads no clock and no time zone. A reference is a calendar
day, and every bound is a count of seconds from 1970-01-01 on that
calendar with no offset, so the observations are the same under any `TZ`.
The output directory must not exist: the driver creates it and stops if it
is already there.

## How to review the labels

Review [the corpus](../../grammar/eval/date_ranges.tsv) before consulting
predictions. The 15 known cases cover the issue examples and controls.
The 42 held-out cases were written separately from the timing corpora and
frozen before collection. They are constructed examples, not a traffic sample.
For each row, check the intended reading in the input language, the precise
substring consumed by each filter and the content words that remain. Record
any disagreements separately. Never regenerate labels from a parser run.

- `-` means absent. `*` selects the full input. Other surfaces must be
  unique in the input. Spans use half-open UTF-8 byte offsets.
- `reject` identifies text that must not supply a filter. A descending pair
  in a single month cannot roll into next year. A shared month abbreviation
  with a Spanish connector (`jul 27 a 9`) still names that pair. A clock
  suffix in `july 31 to 2 pm` instead makes 2 an hour. In `fair July twenty
  to five` we take the named month as context for two day numbers. The
  isolated words `twenty to five` could also name a clock. A separate date or
  clock after a semicolon survives the rejection.
- Separate readings with `;`. Each has the form `surface=value`, optionally
  `outer~inner=value` for a comparison such as `under $83`. Money and mass use
  the comparison, decimal amount and currency or unit. The time grammars
  should emit nothing for those readings.
- References are June 30, July 14 and August 1, 2026, at local midnight.
  A bare `MM-DD` names the next occurrence on or after the reference.
  `YYYY-MM-DD..YYYY-MM-DD` gives the first and last named days, following
  the reference-year rule in [the grammar guide](../../../docs/grammar.md).
  `HH:MM/minutes` gives the clock and its precision. Points have no grammar
  end. Grammar ranges name the last day. The planner uses half-open intervals
  through the end of the last day or clock unit.
- `residual` is the expected free text using the input language's stopwords.
  Both time grammars run in that language. The planner runs with each of
  `en`, `es` and `nl` as its default. The same-language rows measure intended
  behavior. The other rows probe language fallback against the same labels.
  Cross-language differences can reflect stopword choices or disabled
  grammars. In particular, Dutch times require the Dutch profile.

## Reading the results

`manifest.tsv` records both commit IDs and hashes of the labels, collector and
scoring code. `base.tsv` and `head.tsv` contain raw observations. Missing,
duplicate or unexpected observations stop the comparison.

`golden.tsv` holds the lines the collector wrote for six cases that every
profile reads as labelled. `cargo test -p turbo-query --example
date_readings` holds the collector to those lines, and the scorer's tests
read the same file against the labels. A renamed kind or a moved field
fails one of the two instead of moving a score. The same Rust test pins the
label file, so a changed row fails until it has been reviewed.

`cases.tsv` reports gold and observed readings and free text separately.
Each reading records the outer and inner spans, kind, relation and normalized
value. Dates use local seconds since 1970-01-01. Clocks use seconds since
midnight. `_` means no bound. `fixed` and `regressed` mean only one build
matched the label. Both missed it for `shared-error` (same output) or
`changed-error` (different outputs).

`scores.tsv` separates the known and held-out sets, the three layers and
the language, profile and case group. Select one aggregation at a time.
`*` pools a dimension. Profile `same` or `cross` groups matching or differing
input and profile languages. Counts include each reference and selected
profile. They are repeated measurements of the same texts.

- Exact filter precision is matched / emitted and recall is matched /
  expected. Undefined ratios are `-`. Duplicate readings count separately.
  `exact` counts whole rows with the correct multiset. `missed` counts absent
  gold filters. `lost_from_base` counts previously correct filters lost on head.
- `false_time / ordinary` counts ordinary queries with any temporal result.
  `leak / rejected` counts queries with any result overlapping the rejected
  text. `partial` counts those with a strict subspan reading.
- `free_exact / plans` compares the residual text independently of filters.
  A successful command means collection and scoring completed. Inspect the
  per-case differences for parser errors.

## First comparison

These numbers are the default comparison, with the label file at SHA-256
`36e660f586698afbff0eefab3937e336a458806255abbfbf115ae17444fd002d`, the
`date_ranges.tsv` line of its manifest.

On the 42 held-out inputs the two time grammars each matched 126/126 rows
on the optimized revision, up from 78/126. For same-language plans, exact
filter sets and residual text each improved from 72/126 to 126/126.

| Held-out planner measure across all profiles | Before | Optimized |
|---|---:|---:|
| Exact filter precision | 192/339 | 192/192 |
| Exact filter recall | 192/216 | 192/216 |
| Any leak from rejected text | 138/162 | 0/162 |
| Partial leak | 33/162 | 0/162 |
| Ordinary queries with false times | 0/54 | 0/54 |
| Exact residual text | 198/378 | 255/378 |

Both builds missed the same 24 held-out filters. These were four Dutch
inputs (`n15`, `n18`, `n19`, `n23`) with English and Spanish defaults at
three references. No previously correct filter was lost. In the known set
the optimized planner matched 45/45 same-language rows and 78/90
cross-language rows. The 12 misses likewise came from Dutch ranges
(`n05` and `n06`) under the other defaults.
