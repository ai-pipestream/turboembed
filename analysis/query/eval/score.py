"""Date-range evaluation. All offsets are half-open UTF-8 byte spans."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, time

REFERENCES = ("2026-06-30", "2026-07-14", "2026-08-01")
PROFILES = ("en", "es", "nl")


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    lang: str
    group: str
    text: str
    reject: str
    readings: str
    residual: str

    def span(self, surface):
        text = self.text.encode()
        value = text if surface == "*" else surface.encode()
        if not value or text.find(value) < 0 or text.find(value) != text.rfind(value):
            raise ValueError(f"{self.id}: expected one occurrence of {surface!r}")
        start = text.index(value)
        return start, start + len(value)


def load_cases(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [Case(**r) for r in csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)]
    cases = {c.id: c for c in rows}
    if not rows or len(rows) != len(cases) or len({c.text for c in rows}) != len(rows):
        raise ValueError("Empty corpus or duplicate ID/text")
    for c in rows:
        if c.split not in ("known", "held") or c.lang not in PROFILES or not c.text:
            raise ValueError(c.id)
        if c.reject != "-":
            c.span(c.reject)
    return cases


def midnight(day):
    return (day - date(1970, 1, 1)).days * 86400


def expected(case, reference, layer):
    """Translate calendar labels to the public conventions of each layer."""
    if case.readings == "-":
        return ()
    result = []
    for reading in case.readings.split(";"):
        surface, spec = reading.split("=")
        full, _, inner = surface.partition("~")
        start, end = case.span(full)
        left, right = case.span(inner or full)
        if not start <= left < right <= end:
            raise ValueError(f"{case.id}: value outside filter")
        pos = f"{start}:{end}|{left}:{right}"
        if spec.startswith(("Eq:", "Lt:")):
            if layer == "planner":
                op, value = spec.split(":")
                kind = {"EUR": "Money", "USD": "Money", "kg": "Quantity"}[value.split()[1]]
                result.append(f"{pos}|{kind}|{op}|{value}")
            continue
        if ".." in spec:
            first, last = (date.fromisoformat(s) for s in spec.split(".."))
            if first > last:
                raise ValueError(f"{case.id}: inverted gold range")
            kind, lo, hi = "DateRange", midnight(first), midnight(last)
            limit = hi + 86400
        elif "/" in spec:
            clock, minutes = spec.split("/")
            point = time.fromisoformat(clock)
            kind, lo, hi = "Time", point.hour * 3600 + point.minute * 60, "_"
            limit = lo + int(minutes) * 60
        else:
            anchor = date.fromisoformat(reference)
            day = date.fromisoformat(f"{anchor.year}-{spec}")
            if day < anchor:
                day = day.replace(year=anchor.year + 1)
            kind, lo, hi = "Date", midnight(day), "_"
            limit = lo + 86400
        if layer == "planner":
            result.append(f"{pos}|{kind}|Range|[{lo},{limit})")
        else:
            result.append(f"{pos}|{kind}|None|{lo},{hi}")
    return tuple(sorted(result))


def keys(cases):
    for c in cases.values():
        for ref in REFERENCES:
            for layer in ("document", "query"):
                yield c.id, ref, c.lang, layer
            for profile in PROFILES:
                yield c.id, ref, profile, "planner"


def observations(path, cases):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for line in stream:
            ident, ref, profile, layer, result, free = line.rstrip("\r\n").split("\t")
            key = ident, ref, profile, layer
            if key in rows:
                raise ValueError(f"{path}: duplicate {key}")
            readings = tuple(sorted(result.split(";"))) if result else ()
            for reading in readings:
                outer, inner, kind, op, value = reading.split("|")
                start, end = map(int, outer.split(":"))
                left, right = map(int, inner.split(":"))
                data = cases[ident].text.encode()
                if not (0 <= start <= left < right <= end <= len(data) and kind and op and value):
                    raise ValueError(f"{key}: invalid reading {reading}")
                data[start:end].decode()
                data[left:right].decode()
            rows[key] = readings, free
    missing = set(keys(cases)) ^ rows.keys()
    if missing:
        raise ValueError(f"{path}: missing or unexpected observations {sorted(missing)[:5]}")
    return rows


def score(case, layer, gold, actual, free):
    # Multisets prevent a duplicate output from matching the same label twice.
    matched = sum((Counter(gold) & Counter(actual)).values())
    totals = Counter(rows=1, matched=matched, emitted=len(actual), expected=len(gold),
                     exact=int(actual == gold), missed=len(gold) - matched)
    if case.group == "ordinary":
        totals["ordinary"] = 1
        totals["false_time"] = int(any(
            r.split("|")[2].startswith(("Time", "Date", "Duration", "Set")) for r in actual
        ))
    if case.reject != "-":
        start, end = case.span(case.reject)
        spans = [tuple(map(int, r.split("|")[0].split(":"))) for r in actual]
        totals["rejected"] = 1
        totals["leak"] = int(any(a < end and b > start for a, b in spans))
        totals["partial"] = int(any(start <= a and b <= end and (a, b) != (start, end)
                                    for a, b in spans))
    if layer == "planner":
        totals["plans"] = 1
        totals["free_exact"] = int(free == ("" if case.residual == "-" else case.residual))
    return totals


def change(want, before, after):
    if before == after == want:
        return "correct"
    if after == want:
        return "fixed"
    if before == want:
        return "regressed"
    return "shared-error" if before == after else "changed-error"


def compare(cases, out):
    base, head = (observations(out / f"{rev}.tsv", cases) for rev in ("base", "head"))
    groups = defaultdict(Counter)
    with (out / "cases.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow("id split lang group reference profile layer text filters gold base head "
                        "residual gold_free base_free head_free".split())
        for key in keys(cases):
            ident, ref, profile, layer = key
            c = cases[ident]
            gold = expected(c, ref, layer)
            free = "" if c.residual == "-" else c.residual
            old, old_free = base[key]
            new, new_free = head[key]
            diff = change(gold, old, new)
            residual = change(free, old_free, new_free) if layer == "planner" else "-"
            writer.writerow([ident, c.split, c.lang, c.group, ref, profile, layer, c.text, diff,
                             ";".join(gold), ";".join(old), ";".join(new), residual,
                             free if layer == "planner" else "", old_free, new_free])
            for rev, (actual, text) in [("base", base[key]), ("head", head[key])]:
                counts = score(c, layer, gold, actual, text)
                if rev == "head":
                    correct_before = Counter(old) & Counter(gold)
                    counts["lost_from_base"] = sum((correct_before - Counter(new)).values())
                relation = "same" if c.lang == profile else "cross"
                for lang, prof, group in [("*", "*", "*"), ("*", relation, "*"),
                                          (c.lang, "*", "*"),
                                          ("*", profile, "*"), ("*", "*", c.group),
                                          (c.lang, profile, c.group)]:
                    groups[rev, c.split, layer, lang, prof, group].update(counts)
    with (out / "scores.tsv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        metrics = "rows exact matched emitted expected missed lost_from_base false_time ordinary leak partial rejected free_exact plans"
        writer.writerow(("revision split layer lang profile group " + metrics + " precision recall").split())
        for key, counts in sorted(groups.items()):
            ratios = [f"{counts['matched'] / counts[k]:.5f}" if counts[k] else "-"
                      for k in ("emitted", "expected")]
            writer.writerow([*key, *(counts[k] for k in metrics.split()), *ratios])
