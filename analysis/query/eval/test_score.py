import csv
import tempfile
import unittest
from pathlib import Path

from compare import LABELS
from score import change, compare, expected, keys, load_cases, observations, score


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_cases(LABELS)

    def test_leaked_year_is_a_partial_false_positive(self):
        c = self.cases["s02"]
        year = ("24:28|24:28|DateRange|Range|[1767225600,1798761600)",)
        gold = expected(c, "2026-07-14", "planner")
        self.assertEqual(gold, ())
        self.assertEqual(c.span("2026"), (24, 28))
        counts = score(c, "planner", gold, year, "31 2 julio")
        self.assertEqual((counts["matched"], counts["emitted"], counts["expected"]), (0, 1, 0))
        self.assertEqual((counts["leak"], counts["partial"], counts["free_exact"]), (1, 1, 0))
        self.assertEqual(change(gold, year, ()), "fixed")

    def test_lost_clock_is_a_regression_even_if_date_survives(self):
        c = self.cases["e04"]
        gold = expected(c, "2026-07-14", "planner")
        self.assertIn("11:15|11:15|Time|Range|[50400,54000)", gold)
        date_only = tuple(item for item in gold if "|Date|" in item)
        counts = score(c, "planner", gold, date_only, "")
        self.assertEqual((counts["matched"], counts["missed"], counts["free_exact"]), (1, 1, 1))
        self.assertEqual(change(gold, gold, date_only), "regressed")
        self.assertEqual(change(gold, date_only, date_only), "shared-error")

    def test_utf8_offsets_and_touching_neighbors(self):
        c = self.cases["s22"]
        self.assertEqual(c.span("del 28 al 6 de julio"), (6, 26))
        gold = expected(c, "2026-07-14", "planner")
        self.assertEqual(gold, ("28:33|28:33|Time|Range|[67620,67680)",))
        counts = score(c, "planner", gold, gold, c.residual)
        self.assertEqual((counts["leak"], counts["matched"]), (0, 1))

    def test_duplicates_and_wrong_relation_or_value_span(self):
        c = self.cases["e13"]
        gold = expected(c, "2026-07-14", "planner")
        self.assertEqual(gold, ("10:19|16:19|Money|Lt|83 USD",))
        self.assertEqual(score(c, "planner", gold, gold * 2, "")["matched"], 1)
        for bad in ("10:19|16:19|Money|Eq|83 USD", "10:19|10:19|Money|Lt|83 USD"):
            self.assertEqual(score(c, "planner", gold, (bad,), "")["matched"], 0)

    def test_range_end_and_single_date_rollover(self):
        c = self.cases["e06"]
        doc = expected(c, "2026-08-01", "document")[0]
        self.assertTrue(doc.endswith("|DateRange|None|1785456000,1785628800"))
        plan = expected(c, "2026-08-01", "planner")[0]
        self.assertTrue(plan.endswith("|DateRange|Range|[1785456000,1785715200)"))
        c = self.cases["e15"]
        self.assertNotEqual(expected(c, "2026-06-30", "query"), expected(c, "2026-08-01", "query"))

    def test_an_ordinary_query_with_a_date_counts_once(self):
        c = self.cases["e11"]
        unexpected = ("0:6|0:6|Date|Range|[0,86400)",) * 2
        counts = score(c, "planner", (), unexpected, c.residual)
        self.assertEqual((counts["false_time"], counts["ordinary"]), (1, 1))

    def test_report_counts_a_fix_and_a_regression_independently(self):
        cases = {k: self.cases[k] for k in ("s02", "e04")}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for rev in ("base", "head"):
                with (out / f"{rev}.tsv").open("w", encoding="utf-8") as stream:
                    for ident, ref, profile, layer in keys(cases):
                        c = cases[ident]
                        items = expected(c, ref, layer)
                        if layer == "planner" and profile == c.lang and ref == "2026-07-14":
                            if ident == "s02" and rev == "base":
                                items = ("24:28|24:28|DateRange|Range|[1767225600,1798761600)",)
                            if ident == "e04" and rev == "head":
                                items = tuple(r for r in items if "|Time|" not in r)
                        free = c.residual if layer == "planner" and c.residual != "-" else ""
                        print(ident, ref, profile, layer, ";".join(items), free, sep="\t", file=stream)
            compare(cases, out)
            with (out / "scores.tsv").open(encoding="utf-8") as stream:
                totals = {r["revision"]: r for r in csv.DictReader(stream, delimiter="\t")
                          if r["profile"] == "same" and r["layer"] == "planner"}
            self.assertEqual(totals["base"]["partial"], "1")
            self.assertEqual(totals["head"]["partial"], "0")
            self.assertEqual(totals["head"]["lost_from_base"], "1")
            self.assertEqual(totals["head"]["expected"], "6")
            self.assertEqual(totals["head"]["matched"], "5")

    def test_real_collector_lines_score_as_labelled(self):
        # golden.tsv holds lines the collector wrote for six cases that
        # every profile reads as labelled. The collector's own test, under
        # cargo test, holds it to these lines. Here they go through the
        # reader and the label translation, so the two sides of the format
        # are checked against one file.
        golden = Path(__file__).with_name("golden.tsv")
        lines = golden.read_text(encoding="utf-8").splitlines()
        cases = {k: c for k, c in self.cases.items() if k in {line.split("\t")[0] for line in lines}}
        self.assertEqual(len(lines), 15 * len(cases))
        rows = observations(golden, cases)
        kinds = set()
        for key in keys(cases):
            ident, ref, _, layer = key
            c = cases[ident]
            readings, free = rows[key]
            self.assertEqual(readings, expected(c, ref, layer), key)
            residual = "" if c.residual == "-" else c.residual
            self.assertEqual(free, residual if layer == "planner" else "", key)
            kinds.update(r.split("|")[2] for r in readings)
        self.assertEqual(kinds, {"Date", "DateRange", "Time", "Money", "Quantity"})

    def test_missing_or_duplicate_records_fail_closed(self):
        self.assertEqual(len(set(keys(self.cases))), 15 * len(self.cases))
        row = "e01\t2026-07-14\ten\tplanner\t\tjuly 31 2\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "observations.tsv"
            for data in (row, row * 2):
                path.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    observations(path, self.cases)


if __name__ == "__main__":
    unittest.main()
