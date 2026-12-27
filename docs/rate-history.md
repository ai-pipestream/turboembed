# A local history of euro reference rates

Use this when you already receive ECB histories and want to reproduce a
conversion after a correction. Python 3.10 or later with SQLite runs the
import. The server still reads one ordinary CSV at startup. The lesson's
fixed table stays fixed. A rate never identifies a dollar sign.

## Choosing a source

| Series | Coverage and timing | Corrections and reuse |
|---|---|---|
| [ECB reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html) | Selected currencies per euro on working days, normally about 16:00 CET, excluding TARGET closures. Series start and end on different days. RUB illustrates a suspended series. | The [ECB framework, section 6](https://www.ecb.europa.eu/stats/pdf/exchange/Frameworkfortheeuroforeignexchangereferencerates.en.pdf) describes exceptional republication. The [ESCB reuse policy](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) requires attribution and unmodified data and metadata. Check third-party rights separately. |
| [Bank of Canada daily averages](https://www.bankofcanada.ca/rates/exchange/daily-exchange-rates/) | Selected currencies, Canadian dollars per foreign unit, normally by 16:30 ET on business days. Different direction, calendar and measurement. | A correction schedule was not verified. The [terms](https://www.bankofcanada.ca/terms/) cover source credit, accurate reproduction, disclosure of changes, sale notices and third-party exceptions. |

This tool accepts the first series only. It distributes no rates. Use the
provider's data for reference. Keep original files, metadata, source links
and notices. Check the applicable rights before distributing any extract
or derived table. Do not fill one provider's gaps with the other's quotes.

## Backfill and daily operation

Prepare a complete history and a separate coverage file. For example,
these are invented values for a two-day import.

```text
Date,USD,JPY,GBP,
2026-07-10,1.2000,160.00,N/A,
2026-07-09,1.1000,155.00,0.8500,
```

The coverage file lists the expected columns, then the reference day,
the publication day if known (a dash otherwise) and any currencies
known to lack a quote that day.

```text
USD JPY GBP
2026-07-10 2026-07-10 GBP
2026-07-09 -
```

Build this check from a trusted calendar and provider notices independently
of the incoming file. Copying the incoming gaps into the check would hide
an incomplete download. A date is a calendar day, with no time component.
Use a distinct version for each release, including a correction on the
same day.

```sh
python3 scripts/rate_history.py rates.sqlite refresh july10-a history.csv coverage.txt
python3 scripts/rate_history.py rates.sqlite status
python3 scripts/rate_history.py rates.sqlite quote 2026-07-12 USD JPY --version july10-a
python3 scripts/rate_history.py rates.sqlite export july10-a.csv --version july10-a
```

Schedule the refresh after delivery on each publication day. Use one
writer. Verify the source before import. The tool does not download
files. Compare the last reference day in the status line with the last
expected fixing, including holidays. Alert on a mismatch or an import
error. A recent import time alone says nothing about missing dates.

The importer expects ASCII, unique three-letter uppercase quote codes,
an implicit euro base, and positive plain decimals up to 64 characters.
An expected gap is empty or `N/A`. Dates and gaps must agree exactly
with the coverage file. A day on which all expected quotes are absent
still counts as a row. It prevents reuse of older quotes. Keep the same columns, in the same order, and all
prior dates. To change the schema, backfill a separate database and
check it before switching. The direct [CSV loader](money.md#rates)
continues to accept its wider decimal syntax.

SQLite records the changed rows and activates the release in one
transaction. Status, quote and export open the database read-only.
A checksum of each full history guards against an incomplete restore.
It does not authenticate the source. Retrying the same version and values leaves the active
version alone. An interrupted transaction leaves the previous version
available. Export writes a temporary file in the destination directory
and replaces the CSV only when complete. Use a separate output path
per release. Keep the version with your conversion record. Start the
server with `--exchange-rates july10-a.csv` in addition to its usual
flags. Activation, export and restarting the server are separate steps.

## What the document records

The document converter includes a fingerprint of the loaded CSV bytes
in its configuration key. A correction on the same reference day changes
the processing provenance of both the converted amounts and the rates.
Loading the same bytes again restores the original key. Even a change
of line endings can change the key.

Keep the release name and the file. The fingerprint is a local cache key.
It cannot authenticate the file or identify a release by name. Two
releases can export identical bytes. The older fixed-date and dated
converters keep their existing configuration keys and always recompute
during incremental analysis. A custom rate provider can opt into reuse
by supplying a stable snapshot key for an immutable table.

## Reproduce a conversion

Use the article's publication date when available. The quote command
reports the requested date, selected reference date, known publication
date, version, provider, import time, inputs and cross rate. It selects
by reference day, including corrections in the chosen version. This is
not a reconstruction of what was public at a given hour. For that
question you need a release known to have been available then.

The example returns 133.3333333333333 JPY per USD. Asking for GBP
returns `missing-target`, even though the previous day has a quote.
A row seven days old works. At eight days the reason is `stale`.
Other refusals are `missing-source` and `no-prior-row`. A missing rate
returns exit code 1. An invalid import or command returns 2. The server
converts from both original quotes and applies its own rounding. Do
not multiply by the rounded display rate.

To roll back, run `python3 scripts/rate_history.py rates.sqlite activate july10-a`,
then restart with that version's CSV. A new import must still include all
dates from the latest import. Back up the database with SQLite's backup
API. Test a restore by exporting a known version and comparing it with the
retained CSV.
