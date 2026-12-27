"""Score aligned, independently labelled currency spans. No document text is needed."""

import argparse
import csv
import datetime
import sys
from collections import Counter, defaultdict

LABELS = "document family split publisher host language country length date wire mixed rights start end currency"
RESULTS = "document start end policy source currency outcome"
COUNTS = ("amounts known ambiguous missed abstained decided correct wrong ambiguous-decisions "
          "excluded no-rate no-date converted fallback-conversions wrong-conversions unverifiable-conversions").split()
# Compare the named evidence policies, not the ordinal protobuf values.
POLICIES = {
    "written": {"written"},
    "origin": {"written", "given"},
    "host": {"written", "given"},
    "incorrect": {"written", "given"},
    "document": {"written", "document"},
    "dateline": {"written", "document", "dateline"},
    "vote": {"written", "document", "dateline", "vote"},
}


def read(file, schema):
    reader = csv.DictReader(file, delimiter="\t", strict=True)
    if reader.fieldnames != schema.split():
        raise ValueError("expected TSV columns " + schema)
    for row in reader:
        if None in row or any(not value or value != value.strip() or not value.isprintable()
                              for value in row.values()):
            raise ValueError(f"invalid fields at line {reader.line_num}")
        start, end = row["start"], row["end"]
        if not all(s.isascii() and s.isdigit() for s in (start, end)) or int(end) <= int(start):
            raise ValueError(f"invalid span at line {reader.line_num}")
        yield (row["document"], int(start), int(end)), row


def iso(text, size=3):
    return len(text) == size and text.isascii() and text.isalpha() and text.isupper()


def labels(file):
    documents, spans, assignments = {}, {}, {}
    currencies = defaultdict(set)
    for key, row in read(file, LABELS):
        split = row["split"]
        if split not in ("train", "calibration", "test", "stress"):
            raise ValueError("unknown split")
        if row["currency"] != "?" and not iso(row["currency"]):
            raise ValueError("use a currency code or ?")
        if row["country"] != "-" and not iso(row["country"], 2):
            raise ValueError("use a country code or -")
        if row["date"] != "-" and datetime.date.fromisoformat(row["date"]).isoformat() != row["date"]:
            raise ValueError("expected YYYY-MM-DD")
        if not row["length"].isascii() or not row["length"].isdigit() or int(row["length"]) <= 0:
            raise ValueError("invalid document length")
        if any(row[field] not in ("yes", "no", "unknown") for field in ("wire", "mixed")):
            raise ValueError("expected yes, no or unknown")
        # A Unicode scalar takes at most four bytes. The label producer
        # checks exact byte boundaries against the original document.
        if key[2] > 4 * int(row["length"]):
            raise ValueError("span exceeds possible byte length")
        if any(row[field] in ("-", "?") for field in ("document", "family", "publisher", "rights")):
            raise ValueError("missing document provenance")
        if row["currency"] != "?":
            currencies[key[0]].add(row["currency"])
            if row["mixed"] == "no" and len(currencies[key[0]]) > 1:
                raise ValueError("multiple known currencies in a single-currency document")
        metadata = [row[name] for name in LABELS.split()[1:-3]]
        if documents.setdefault(key[0], metadata) != metadata or key in spans:
            raise ValueError("inconsistent document or duplicate amount")
        for field in ("publisher", "family"):
            if assignments.setdefault((field, row[field]), split) != split:
                raise ValueError(field + " crosses splits")
        spans[key] = row
    if not spans:
        raise ValueError("no labelled amounts")
    previous_end = {}
    for doc, start, end in sorted(spans):
        if previous_end.get(doc, 0) > start:
            raise ValueError("overlapping money spans")
        previous_end[doc] = end
    return spans


def measure(gold, row):
    policy, source, currency, outcome = (row[k] for k in ("policy", "source", "currency", "outcome"))
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    stats = Counter(amounts=1)
    stats["ambiguous" if gold == "?" else "known"] += 1
    if source == "miss":
        if currency != "-" or outcome != "missed":
            raise ValueError("miss requires - and missed")
        stats["missed"] += 1
        return stats
    if outcome not in ("converted", "excluded", "no-rate", "no-date"):
        raise ValueError("invalid conversion outcome")
    stats[outcome] += 1
    if source == "default":
        if not iso(currency) and not (currency == "-" and outcome == "excluded"):
            raise ValueError("missing fallback code")
        stats["abstained"] += 1
        if outcome == "converted":
            stats["fallback-conversions"] += 1
    elif source in POLICIES[policy] and iso(currency):
        stats["decided"] += 1
        if gold == "?":
            stats["ambiguous-decisions"] += 1
        else:
            stats["correct" if gold == currency else "wrong"] += 1
    else:
        raise ValueError("unexpected evidence or currency for " + policy)
    if outcome == "converted" and gold != currency:
        stats["unverifiable-conversions" if gold == "?" else "wrong-conversions"] += 1
    return stats


def groups(label):
    yield "all"
    length = int(label["length"])
    for limit, band in [(500, "<500"), (2000, "500-1999"), (5000, "2000-4999")]:
        if length < limit:
            yield "length=" + band
            break
    else:
        yield "length=5000+"
    for key in ("publisher", "host", "language", "country", "wire", "mixed"):
        yield key + "=" + label[key]


def score(gold, predictions):
    spans = labels(gold)
    seen = defaultdict(set)
    scores = defaultdict(Counter)
    for key, row in read(predictions, RESULTS):
        policy = row["policy"]
        if key not in spans or key in seen[policy]:
            raise ValueError("extra or duplicate prediction")
        seen[policy].add(key)
        label = spans[key]
        stats = measure(label["currency"], row)
        for group in groups(label):
            scores[label["split"], policy, group].update(stats)
    if not seen or any(len(keys) != len(spans) for keys in seen.values()):
        raise ValueError("each policy needs an explicit outcome for every amount")
    return dict(scores)


def report(scores, out):
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(["split", "policy", "group", *COUNTS, "coverage", "accuracy-among-labelled-decisions"])
    for key, stats in sorted(scores.items()):
        answered = stats["correct"] + stats["wrong"]
        coverage = stats["decided"] / stats["amounts"]
        accuracy = stats["correct"] / answered if answered else "-"
        writer.writerow([*key, *(stats[k] for k in COUNTS), coverage, accuracy])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold")
    parser.add_argument("predictions")
    args = parser.parse_args()
    try:
        with open(args.gold, encoding="utf8", newline="") as gold, open(
                args.predictions, encoding="utf8", newline="") as predictions:
            report(score(gold, predictions), sys.stdout)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
