# Checking the currency of each amount

An article can use more than one currency, even within a sentence.
Label each amount independently before looking at predictions. Use the
currency the writer meant. Mark a genuinely ambiguous span with `?`.
Record where an original report came from separately from the site
that republished it. A reader's browser preferences can suggest a
destination for conversion. They tell us nothing about the writer.

The [evidence levels](money.md#the-currency-of-a-bare-sign) order rules.
Neither a score of 0.9 for a supplied country nor a vote of nine names
out of ten establishes a 90% chance of a correct decision.

## Prepare the comparison

Keep the source texts, sampling frame, inclusion rules, dates, evidence
for the labels, independent annotations and adjudication record with
the evaluation. Verify reuse rights for each source. Use the same
publisher identifier for all of its domains. Assign syndicated copies
to the same story family. Put a whole publisher and a whole story
family in a single split, including any publishers connected through
shared stories. Reserve test data until the policy is fixed.

The scorer accepts two UTF-8 files with tab-separated columns in the
order shown. The first is the gold file. One row identifies one amount.

```text
document family split publisher host language country length date wire mixed rights start end currency
```

- `document` and `family` are stable IDs. `split` is train, calibration,
  test or stress. `publisher` identifies the original publisher. `host`
  identifies the outlet serving this copy. `rights` identifies the rights
  record. A missing publisher, family or rights record stops scoring.
- `language` is the language of the text. `country` is the original
  reporting country in two capital letters. `length` counts Unicode
  scalar values. `date` is the article publication day in YYYY-MM-DD.
  Use a dash for missing host, language, country or date.
- `wire` says whether a wire credit is visible. `mixed` says whether
  the story uses multiple currencies. Each is yes, no or unknown.
- `start` and `end` are half-open UTF-8 byte offsets in the original.
  Check them against the text before sharing the table. `currency`
  is the three-letter source code or `?`.

The second file contains results aligned to the same spans.

```text
document start end policy source currency outcome
```

Use the document-money layer. Leave a missing extraction in the
denominator with `miss`, `-`, `missed` in the last three columns.
Count unmatched extra predictions separately before alignment. The
scorer rejects extra or repeated spans and incomplete comparisons.
It cannot detect a policy omitted altogether.

| Policy | Request settings or control |
|---|---|
| written | Accept only evidence written at the amount. |
| origin | Supply a trusted reporting country when known. Limit evidence to written and given. |
| host | Repeat with the host's country instead. |
| incorrect | Repeat with a deliberately incorrect country, keeping its value in the run record. |
| document | Omit the country. Allow document evidence. |
| dateline | Also allow a dateline guess. |
| vote | Also allow a vote from country names. |

Run each policy on the same inputs. Keep the request, country supplied,
code commit, rate version, publication date, target and rounding policy
with each run. Verify the requested settings and evidence on the actual
responses. The scorer checks allowed evidence types but cannot validate
the origin of caller metadata.

Use lowercase source names from `CurrencySource` without the prefix.
For `default` retain the legacy code or use a dash for an excluded
amount. A legacy USD value is an abstention. If the caller explicitly
converts a fallback, retain the actual code used. Set `outcome` to
`converted`, `excluded`, `no-rate` or `no-date` from per-span evidence.
Do not assign a document's aggregate missing-rate count to arbitrary
spans. Keep the data out of the repository unless cleared for release.

```sh
python3 scripts/currency_eval.py gold.tsv predictions.tsv > counts.tsv
```

## Read the counts

Coverage divides decisions by all labelled amounts, including misses
and ambiguous labels. Accuracy divides correct decisions by correct
plus incorrect decisions. A dash means there was no such decision.
An amount with a known source and no rate still tests the source rule.

A wrong conversion here means a conversion using a known incorrect
source, including a forced fallback. A conversion on an ambiguous label
is unverifiable. Rate selection, arithmetic and rounding need separate
checks. Groups overlap. Compare each policy's all row within a split.

Keep the [wire and short-text stress tests](money.md#the-currency-of-a-bare-sign)
apart from the held-out estimate. Test an uncredited wire, two foreign
sentences before a domestic article, a second bare dollar after a US
price and a local report with a wire-style sign-off. Compare the number
of wrong conversions with the number left out under stricter settings.

The bundled unit tests use synthetic data only. No independent accuracy
estimate or calibrated probability is available from them. Before
unattended use, report uncertainty using the sampling design and
independent publisher and story groups. Do not treat repeated prices
in a story as independent trials. For calibration use a separate split,
then check predicted and observed frequencies on untouched data and
report sample sizes by group. For now, retain evidence and abstentions
in the output and review ambiguous prices before converting them.

## Compare the policies on the server

Run the [server comparison](../server/tests/document_region/stress.rs)
from the repository root.

```sh
cargo test --locked -p turbo-kserve --test suite document_region::stress::
```

The test specifies what the writer meant for 12 prices in 6 made-up
stories. It runs each policy on the same texts and checks the original
and converted layers at matching byte offsets. All 12 prices were
found. The request supplies the publication date and converts to euros.
The test table covers all the currencies on that day. Each decision
therefore produces a conversion. The last column counts prices left
out because the source was undecided.

| Policy | Right source | Wrong source | Left out |
|---|---:|---:|---:|
| written | 5 | 0 | 7 |
| origin | 10 | 1 | 1 |
| host | 10 | 2 | 0 |
| incorrect | 5 | 7 | 0 |
| document | 5 | 2 | 5 |
| dateline | 6 | 2 | 4 |
| vote | 6 | 2 | 4 |

In the wire story without a credit the US writer meant USD for
`$118`. The Australian host and the document rule both led to AUD.
After two sentences about Canada, the document rule treated a US
`$3.20` as CAD. The reporting country corrected both. It also resolved
the price after a written US amount and the local paper's price before
an agency-style sign-off. The document rule had left those prices out.

The Sydney and Dallas shops both use just the dollar sign. Giving
Australia as the origin misprices Dallas. Giving the US host misprices
Sydney. In the last story the origin is missing and the dateline helps.
The incorrect setting supplies New Zealand throughout. Even then the
server keeps all five written currencies.

These cases give no estimate of how often a publisher, a host or a
rule will be right on other stories. Keep them in the stress split,
apart from the earlier wire and prefix experiments and independent labels.
