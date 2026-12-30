"""Operator-side reference history tests. All quote values here are invented."""

import io
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import rate_history as fx

SAMPLE = """Date,USD,JPY,GBP,
2026-07-10,1.2000,160.00,N/A,
2026-07-09,1.1000,155.00,0.8500,
"""
CAL = """USD JPY GBP
2026-07-10 2026-07-10 GBP
2026-07-09 2026-07-10
"""


class History(unittest.TestCase):
    def setUp(self):
        area = tempfile.TemporaryDirectory()
        self.addCleanup(area.cleanup)
        self.root = Path(area.name)
        self.path = self.root / "history.sqlite"
        self.db = fx.connect(self.path)
        self.addCleanup(self.db.close)
        self.store()

    def store(self, version="first", data=SAMPLE, coverage=CAL):
        return fx.refresh(self.db, version, data, coverage)

    def quote(self, when="2026-07-10", to="JPY", version=None, source="USD"):
        return fx.lookup(self.db, version, when, source, to)

    def test_no_future_row_or_older_fallback_for_missing_leg(self):
        self.assertEqual(self.quote("2026-07-08")["reason"], "no-prior-row")
        self.assertEqual(self.quote(to="GBP")["reason"], "missing-target")
        self.assertEqual(self.quote(source="GBP")["reason"], "missing-source")
        self.assertEqual(self.quote("2026-07-18")["reason"], "stale")
        for day in ("2026-07-11", "2026-07-12", "2026-07-17"):
            q = self.quote(day)
            self.assertEqual((q["requested"], q["reference"]), (day, "2026-07-10"))
            self.assertEqual(q["rate"], "133.3333333333333")
            self.assertEqual(q["source_quote"], "1.2000")
            self.assertEqual(q["provider"], "ECB")
        self.assertEqual(self.quote("2026-07-09", "USD", source="EUR")["published"], "2026-07-10")
        self.assertEqual(self.quote(to="USD")["rate"], "1")

    def test_correction_retry_and_rollback(self):
        corrected = SAMPLE.replace("1.2000", "1.2500")
        self.store("second", corrected)
        self.store("second", corrected)
        self.assertEqual(self.quote()["source_quote"], "1.2500")
        self.assertEqual(self.quote(version="first")["source_quote"], "1.2000")
        self.assertEqual(self.db.execute("select count(*) from releases").fetchone()[0], 2)
        with self.assertRaises(ValueError):
            self.store("second")
        fx.activate(self.db, "first")
        self.store("second", corrected)  # A retry must not undo a rollback.
        self.assertEqual(self.quote()["version"], "first")
        self.assertRaises(ValueError, fx.activate, self.db, "missing")
        self.assertEqual(self.quote()["version"], "first")

    def test_partial_corrupt_or_unexpected_input_keeps_last_good(self):
        for bad in ["0", "-12", "nan", "NaN", "Infinity", "1_300", "1e999999", "１", "", "N/A", ".", "2,1"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.store("bad", SAMPLE.replace("1.2000", bad))
        for bad in ["", SAMPLE.split("2026-07-09")[0], SAMPLE.replace("09", "99"),
                    SAMPLE.replace("09", "10"), SAMPLE.replace("JPY", "USD"),
                    SAMPLE.replace("USD", "usd"), SAMPLE.replace("USD", "CAD"),
                    SAMPLE + SAMPLE.splitlines()[1], SAMPLE.replace("N/A", "1")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.store("bad", bad)
        for bad in [CAL.replace("10 GBP", "08 GBP"), CAL.replace("10 GBP", "10 XYZ"),
                    CAL + CAL.splitlines()[1], CAL.replace("JPY", "USD")]:
            with self.assertRaises(ValueError):
                self.store("bad", coverage=bad)
        self.assertEqual(self.quote()["version"], "first")

    def test_reader_and_interrupted_import(self):
        reader = fx.connect(self.path)
        self.addCleanup(reader.close)
        def interrupt(*_):
            self.assertEqual(fx.lookup(reader, None, "2026-07-11", "USD", "JPY")["version"], "first")
            raise KeyboardInterrupt
        with patch.object(fx, "_activate", interrupt), self.assertRaises(KeyboardInterrupt):
            self.store("second", SAMPLE.replace("1.2000", "1.3"))
        self.assertRaises(ValueError, self.quote, version="second")
        self.store("second", SAMPLE.replace("1.2000", "1.3"))
        self.assertEqual(fx.lookup(reader, None, "2026-07-11", "USD", "JPY")["version"], "second")

    def test_export_preserves_frozen_rust_fixture_and_atomic_replace(self):
        path = Path(__file__).resolve().parents[1] / "analysis/numeric/tests/fixtures/ecb-snapshot.csv"
        frozen = path.read_text()
        self.db.close()
        self.db = fx.connect(self.root / "fixture.sqlite")
        self.addCleanup(self.db.close)
        rows = [line.rstrip(",").split(",") for line in frozen.splitlines()]
        codes = rows.pop(0)[1:]
        calendar = [" ".join(codes)]
        for day, *quotes in rows:
            missing = [c for c, q in zip(codes, quotes) if q in ("", "N/A")]
            calendar.append(" ".join([day, "-", *missing]))
        self.store("fixture", frozen, "\n".join(calendar))
        out = self.root / "rates.csv"
        out.write_text("old")
        with patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
            fx.export(self.db, None, out)
        self.assertEqual(out.read_text(), "old")
        fx.export(self.db, "fixture", out)
        self.assertEqual(out.read_text(), frozen)
        self.assertEqual(self.quote("2026-03-17")["published"], None)
        self.assertEqual(self.quote("2026-03-17", "RUB")["reason"], "missing-target")

    def test_reject_future_or_malformed_dates_and_protect_the_database(self):
        for date in ["2026-02-30", "9999-12-31", "20260710"]:
            with self.assertRaises(ValueError):
                self.store("bad", SAMPLE.replace("2026-07-10", date), CAL.replace("2026-07-10", date))
        self.assertRaises(ValueError, self.store, "bad", SAMPLE, CAL.replace("10 GBP", "10 GBP GBP"))
        self.assertRaises(ValueError, fx.export, self.db, None, self.path)
        self.assertEqual(self.quote()["version"], "first")

    def test_pinned_rows_survive_a_missing_currency_and_a_later_correction(self):
        changed = SAMPLE.replace("0.8500", "N/A")
        self.store("gap", changed, CAL.rstrip() + " GBP")
        self.store("restored", SAMPLE)
        self.assertEqual(self.quote("2026-07-09", "GBP", "gap")["reason"], "missing-target")
        self.assertEqual(self.quote("2026-07-09", "GBP", "first")["target_quote"], "0.8500")
        self.assertEqual(self.quote("2026-07-09", "GBP")["target_quote"], "0.8500")

    def test_explicit_all_gap_day_stops_lookup_in_a_single_series(self):
        with self.subTest("single currency"):
            db = fx.connect(self.root / "single.sqlite")
            self.addCleanup(db.close)
            history = "Date,RUB,\n2022-03-01,117.2010,\n2022-03-02,N/A,\n"
            coverage = "RUB\n2022-03-01 -\n2022-03-02 - RUB\n"
            fx.refresh(db, "v1", history, coverage)
            for source, target, reason in [("EUR", "RUB", "missing-target"), ("RUB", "EUR", "missing-source")]:
                row = fx.lookup(db, None, "2022-03-03", source, target)
                self.assertEqual(row["reference"], "2022-03-02")
                self.assertEqual(row["reason"], reason)
                self.assertIsNone(row["rate"])
            self.assertRaises(ValueError, fx.refresh, db, "partial", history, coverage.replace("- RUB", "-"))

    def test_read_commands_and_wrong_database(self):
        for table in ("unrelated", "SQLiteArchive"):
            other = self.root / f"{table}.sqlite"
            db = sqlite3.connect(other)
            db.execute(f"CREATE TABLE {table}(x)")
            db.close()
            original = other.read_bytes()
            for mode in ("ro", "rw", "rwc"):
                with self.assertRaises(ValueError):
                    fx.connect(other, mode)
                self.assertEqual(other.read_bytes(), original)
        db = fx.connect(self.path, "ro")
        self.addCleanup(db.close)
        self.assertEqual(fx.release(db, None)[1], "first")
        with self.assertRaises(sqlite3.OperationalError):
            db.execute("DELETE FROM changes")

    def test_incomplete_restore_cannot_replace_a_good_export(self):
        out = self.root / "pinned.csv"
        fx.export(self.db, None, out)
        self.store("second", SAMPLE.replace("1.2000", "1.2100"))
        with self.db:
            self.db.execute("DELETE FROM changes WHERE revision=2")
        self.assertRaises(ValueError, fx.export, self.db, None, out)
        self.assertRaises(ValueError, self.quote)
        self.assertEqual(out.read_text(), SAMPLE)
        self.assertEqual(self.quote(version="first")["source_quote"], "1.2000")
        with self.db:
            self.db.execute("DROP TABLE changes")
        for mode in ("ro", "rw", "rwc"):
            self.assertRaises(ValueError, fx.connect, self.path, mode)
        self.assertEqual(out.read_text(), SAMPLE)

    def test_orphaned_changes_cannot_become_part_of_a_new_version(self):
        self.store("b", SAMPLE.replace("1.2000", "1.2100"))
        fx.activate(self.db, "first")
        damaged = sqlite3.connect(self.path)
        try:
            damaged.execute("PRAGMA foreign_keys=OFF")
            with damaged:
                damaged.execute("DELETE FROM releases WHERE revision=2")
        finally:
            damaged.close()
        self.assertRaises(ValueError, self.store, "c")
        self.assertEqual(fx.release(self.db, None)[1], "first")
        self.assertEqual(self.quote()["source_quote"], "1.2000")
        self.assertRaises(ValueError, fx.connect, self.path)

    @staticmethod
    def archive(*files):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, text in files:
                archive.writestr(name, text)
        return out.getvalue()

    def test_daily_download_and_retry(self):
        data = self.archive(("eurofxref-hist.csv", SAMPLE.replace("1.2000", "1.2500")))
        with patch("rate_history.http.client.HTTPSConnection") as connect:
            server = connect.return_value
            reply = server.getresponse.return_value
            reply.length = None
            reply.status = 200
            reply.read.return_value = data
            for _ in range(2):
                fx.sync(self.db, "daily", CAL, "2026-07-10")
            connect.assert_called_with("www.ecb.europa.eu", timeout=30)
            server.request.assert_called_with("GET", "/stats/eurofxref/eurofxref-hist.zip")
            self.assertEqual(server.close.call_count, 2)
            self.assertEqual(self.quote()["source_quote"], "1.2500")
            self.assertEqual(self.db.execute("select count(*) from releases").fetchone()[0], 2)
            fx.activate(self.db, "first")
            with self.assertRaisesRegex(ValueError, "inactive"):
                fx.sync(self.db, "daily", CAL, "2026-07-10")
            self.assertEqual(self.quote()["version"], "first")

    def test_incomplete_daily_delivery_keeps_the_active_release(self):
        name = "eurofxref-hist.csv"
        good = self.archive((name, SAMPLE))
        with patch("rate_history.http.client.HTTPSConnection") as connect:
            reply = connect.return_value.getresponse.return_value
            reply.length = None
            for status, data, end in [
                (302, good, "10"), (503, good, "10"), (200, good[:-4], "10"),
                (200, good, "13"), (200, good, "09"),
                (200, self.archive(("other.csv", SAMPLE)), "10"),
                (200, self.archive((name, SAMPLE), ("extra", "")), "10"),
                (200, self.archive((name, SAMPLE.partition("2026-07-09")[0])), "10"),
            ]:
                reply.status, reply.read.return_value = status, data
                with self.subTest(status=status, end=end), self.assertRaises(ValueError):
                    fx.sync(self.db, "daily", CAL, "2026-07-" + end)
            reply.status, reply.read.return_value = 200, good
            with patch.object(fx, "MAX_ARCHIVE", 3), self.assertRaises(ValueError):
                fx.sync(self.db, "daily", CAL, "2026-07-10")
            with patch.object(fx, "MAX_HISTORY", 10), self.assertRaises(ValueError):
                fx.sync(self.db, "daily", CAL, "2026-07-10")
            reply.length = 1
            self.assertRaisesRegex(ValueError, "incomplete", fx.sync, self.db, "daily", CAL, "2026-07-10")
            reply.length = fx.MAX_ARCHIVE + 1
            self.assertRaisesRegex(ValueError, "oversized", fx.sync, self.db, "daily", CAL, "2026-07-10")
            reply.length = None
            reply.read.side_effect = TimeoutError()
            self.assertRaises(TimeoutError, fx.sync, self.db, "daily", CAL, "2026-07-10")
        self.assertEqual(self.quote()["version"], "first")
        self.assertEqual(self.db.execute("select count(*) from releases").fetchone()[0], 1)

    def test_daily_extension_and_history_loss(self):
        late = "2026-07-13,1.2100,165.00,0.86,\n"
        cal = "2026-07-13 2026-07-13\n"
        self.store("monday", SAMPLE + late, CAL + cal)
        self.assertEqual(self.quote("2026-07-13")["reference"], "2026-07-13")
        self.assertRaises(ValueError, self.store, "truncated", SAMPLE, CAL)
        self.assertEqual(self.quote()["version"], "monday")


if __name__ == "__main__":
    unittest.main()
