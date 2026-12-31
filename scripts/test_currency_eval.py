"""Synthetic labels test the scorer."""

import csv
import io
import unittest

import currency_eval as ce

GOLD = """document family split publisher host language country length date wire mixed rights start end currency
d1 f1 test local daily en AU 100 2025-01-07 no yes synthetic 0 3 AUD
d1 f1 test local daily en AU 100 2025-01-07 no yes synthetic 8 12 USD
d2 f2 test agency news en - 500 - yes unknown synthetic 0 3 ?
d3 f3 test other other fr CA 2000 - no no synthetic 0 4 CAD
d4 f4 test foreign paper en NZ 5000 - unknown no synthetic 0 2 NZD
d5 f5 stress madeup example en US 77 - no no synthetic 0 4 USD"""
RUN = """document start end policy source currency outcome
d1 0 3 document document USD converted
d1 8 12 document written USD no-rate
d2 0 3 document document CAD converted
d3 0 4 document default USD excluded
d4 0 2 document miss - missed
d5 0 4 document document AUD converted"""


def table(text):
    return io.StringIO(text.replace(" ", "\t") + "\n")


def evaluate(gold=GOLD, run=RUN):
    return ce.score(table(gold), table(run))


class Evaluation(unittest.TestCase):
    def test_errors_abstentions_and_ambiguous_labels_are_distinct(self):
        scores = evaluate()
        stats = scores["test", "document", "all"]
        self.assertEqual(stats["amounts"], 5)
        self.assertEqual(stats["correct"], 1)
        self.assertEqual(stats["wrong"], 1)
        self.assertEqual(stats["no-rate"], 1)
        self.assertEqual(stats["abstained"], 1)
        self.assertEqual(stats["missed"], 1)
        self.assertEqual(stats["ambiguous"], 1)
        self.assertEqual(stats["unverifiable-conversions"], 1)
        self.assertEqual(stats["wrong-conversions"], 1)
        self.assertEqual(scores["stress", "document", "all"]["wrong"], 1)
        for size in ("500-1999", "2000-4999", "5000+"):
            self.assertEqual(scores["test", "document", "length=" + size]["amounts"], 1)
        self.assertEqual(scores["test", "document", "mixed=yes"]["amounts"], 2)

    def test_policy_comparison_requires_the_same_amounts(self):
        extra = "\n".join(line.replace(" document ", " vote ", 1) for line in RUN.splitlines()[1:])
        paired = RUN + "\n" + extra
        scores = evaluate(run=paired)
        self.assertEqual(scores["test", "vote", "all"], scores["test", "document", "all"])
        self.assertRaises(ValueError, evaluate, GOLD, paired.rsplit("\n", 1)[0])
        self.assertRaises(ValueError, evaluate, GOLD, RUN + "\n" + extra.replace(" 0 3 ", " 1 3 "))

    def test_default_stays_an_abstention_even_when_converted(self):
        scores = evaluate(run=RUN.replace("USD excluded", "USD converted"))
        stats = scores["test", "document", "all"]
        self.assertEqual(stats["abstained"], 1)
        self.assertEqual(stats["fallback-conversions"], 1)
        self.assertEqual(stats["wrong-conversions"], 2)
        self.assertEqual(stats["wrong"], 1)

    def test_report_uses_only_resolvable_decisions_for_accuracy(self):
        output = io.StringIO()
        ce.report(evaluate(), output)
        output.seek(0)
        groups = {(r["split"], r["group"]): r for r in csv.DictReader(output, delimiter="\t")}
        accuracy = "accuracy-among-labelled-decisions"
        self.assertEqual(groups["test", "all"][accuracy], "0.5")
        self.assertEqual(groups["test", "all"]["coverage"], "0.6")
        self.assertEqual(groups["test", "wire=yes"][accuracy], "-")
        self.assertEqual(groups["stress", "all"][accuracy], "0.0")

    def test_controlled_source_variants(self):
        for policy, evidence in [("written", "written"), ("origin", "given"), ("host", "given"),
                                 ("incorrect", "given"), ("dateline", "dateline"), ("vote", "vote")]:
            prediction = RUN.splitlines()[0] + f"\nd1 0 3 {policy} {evidence} AUD no-date"
            stats = evaluate("\n".join(GOLD.splitlines()[:2]), prediction)["test", policy, "all"]
            self.assertEqual(stats["correct"], 1)
            self.assertEqual(stats["no-date"], 1)
            self.assertEqual(stats["converted"], 0)

    def test_known_labels_must_agree_in_a_single_currency_document(self):
        single = GOLD.replace("no yes synthetic", "no no synthetic")
        self.assertRaises(ValueError, evaluate, single)
        for value in ("AUD", "?"):
            result = evaluate(single.replace("8 12 USD", "8 12 " + value))
            self.assertEqual(result["test", "document", "mixed=no"]["amounts"], 4)

    def test_label_conflicts_and_leakage(self):
        for bad in [GOLD.replace("f2 test", "f1 train"),
                    GOLD.replace("test agency", "train local"),
                    GOLD.replace("yes synthetic 8", "no synthetic 8"),
                    GOLD.replace("2025-01-07", "2025-02-31"),
                    GOLD.replace("0 3 AUD", "3 3 AUD"),
                    GOLD.replace("8 12 USD", "2 12 USD"),
                    GOLD.replace("8 12 USD", "8 9999 USD"),
                    GOLD + "\n" + GOLD.splitlines()[1]]:
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, evaluate, bad)

    def test_incomplete_outputs_and_legacy_unspecified_sources(self):
        for bad in [RUN.replace("miss - missed", "miss - no-rate"),
                    RUN.replace("written USD", "written -"),
                    RUN.replace("default USD", "unspecified USD"),
                    RUN.replace("document CAD", "vote CAD"),
                    RUN.replace("document USD", "given USD"),
                    RUN + "\n" + RUN.splitlines()[1], RUN.rsplit("\n", 1)[0]]:
            with self.subTest(bad=bad):
                self.assertRaises(ValueError, evaluate, GOLD, bad)


if __name__ == "__main__":
    unittest.main()
