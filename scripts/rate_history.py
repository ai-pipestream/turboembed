"""Validate and version complete ECB history files outside the serving path."""

import argparse
import datetime as dt
import decimal
import http.client
import io
import os
import sqlite3
import tempfile
import zipfile
import zlib
from contextlib import closing
from pathlib import Path


def connect(path, mode="rwc"):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=" + mode, timeout=15, uri=True)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        objects = set(db.execute("SELECT type, name FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"))
        app = db.execute("PRAGMA application_id").fetchone()[0]
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if not objects and not app and not version and mode == "rwc":
            initialize(db)
        elif (app, version) != (0x54454658, 1) or objects != {
            ("table", name) for name in ("releases", "changes", "active")
        }:
            raise ValueError("not an intact rate history database")
        check_references(db)
    except BaseException:
        db.close()
        raise
    return db


def check_references(db):
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("incomplete release metadata")


def initialize(db):
    db.executescript("""
    BEGIN IMMEDIATE;
    PRAGMA application_id=0x54454658;
    PRAGMA user_version=1;
    CREATE TABLE releases (
        revision INTEGER PRIMARY KEY, version TEXT NOT NULL UNIQUE,
        imported TEXT NOT NULL, provider TEXT NOT NULL, base TEXT NOT NULL,
        codes TEXT NOT NULL, checksum INTEGER NOT NULL
    );
    CREATE TABLE changes (
        reference TEXT NOT NULL, revision INTEGER NOT NULL REFERENCES releases,
        published TEXT, quotes TEXT NOT NULL, PRIMARY KEY(reference, revision)
    );
    CREATE TABLE active (
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        revision INTEGER NOT NULL REFERENCES releases
    );
    COMMIT;
    """)


def day(text):
    date = dt.date.fromisoformat(text)
    if date.isoformat() != text:
        raise ValueError("expected YYYY-MM-DD")
    return date


def code(text):
    if len(text) != 3 or not text.isascii() or not text.isalpha() or not text.isupper():
        raise ValueError("expected three uppercase currency letters")
    return text


def number(text):
    # Limit the operator import to ordinary reference quotes. The existing
    # direct CSV loader also accepts exponents and arbitrary precision.
    parts = text.split(".")
    if (len(text) > 64 or len(parts) > 2 or not text.isascii()
            or not all(part.isdigit() for part in parts) or decimal.Decimal(text) <= 0):
        raise ValueError("expected a positive plain decimal")


def parse(data, coverage):
    lines = iter(coverage.splitlines())
    codes = [code(c) for c in next(lines, "").split()]
    if not codes or len(set(codes)) != len(codes) or "EUR" in codes:
        raise ValueError("expected unique quote codes excluding base EUR")
    calendar = {}
    today = dt.datetime.now(dt.timezone.utc).date()
    for line in lines:
        date, published, *missing = line.split()
        reference = day(date)
        if date in calendar or reference > today:
            raise ValueError("duplicate or future reference day")
        if published != "-" and not reference <= day(published) <= today:
            raise ValueError("publication before reference day or in the future")
        if len(set(missing)) != len(missing) or not set(missing) <= set(codes):
            raise ValueError("unexpected missing quote list")
        calendar[date] = (None if published == "-" else published, set(missing))

    def fields(line):
        row = [word.strip() for word in line.split(",")]
        if len(row) == len(codes) + 2 and not row[-1]:
            row.pop()
        if len(row) != len(codes) + 1:
            raise ValueError("wrong column count")
        return row

    if not data.isascii() or any(ord(c) < 32 and c not in "\r\n\t" for c in data):
        raise ValueError("unexpected character in reference table")
    rows = iter(data.splitlines())
    if fields(next(rows, "")) != ["Date", *codes]:
        raise ValueError("history header differs from expected currency list")
    result = {}
    for line in rows:
        date, *quotes = fields(line)
        if date not in calendar:
            raise ValueError("duplicate or unexpected date")
        published, missing = calendar.pop(date)
        for currency, quote in zip(codes, quotes):
            if currency in missing:
                if quote not in ("", "N/A"):
                    raise ValueError(f"{date} unexpected quote for {currency}")
            else:
                number(quote)
        result[date] = (published, ",".join(quotes))
    if not result or calendar:
        raise ValueError("missing reference rows")
    return ",".join(codes), result


def release(db, version):
    columns = "SELECT revision, version, imported, provider, base, codes FROM releases"
    if version is None:
        row = db.execute(columns + " JOIN active USING(revision)").fetchone()
    else:
        row = db.execute(columns + " WHERE version=?", (version,)).fetchone()
    if row is None:
        raise ValueError("unknown or inactive dataset")
    return row


def checksum(codes, rows):
    # Detect incomplete restores, including a missing correction which
    # would otherwise silently expose the previous value of that row.
    value = zlib.crc32(codes.encode("ascii"))
    for date, (published, quotes) in sorted(rows.items()):
        value = zlib.crc32(f"{date} {published} {quotes}\n".encode("ascii"), value)
    return value


def history(db, revision):
    # Imports are complete and may add dates, never drop them. Each change
    # replaces one whole row, including its explicit gaps.
    rows = {date: (published, quotes) for date, published, quotes in db.execute("""
        SELECT reference, published, quotes FROM changes JOIN (
            SELECT reference, max(revision) AS revision FROM changes
            WHERE revision <= ? GROUP BY reference
        ) USING(reference,revision) ORDER BY reference DESC
    """, (revision,))}
    codes, expected = db.execute("SELECT codes, checksum FROM releases WHERE revision=?", (revision,)).fetchone()
    if not rows or checksum(codes, rows) != expected:
        raise ValueError("incomplete or damaged history")
    return rows


def _activate(db, revision):
    history(db, revision)
    db.execute("INSERT OR REPLACE INTO active VALUES (1, ?)", (revision,))


def activate(db, version):
    with db:
        db.execute("BEGIN IMMEDIATE")
        check_references(db)
        revision = release(db, version)[0]
        _activate(db, revision)


MAX_ARCHIVE = 8 * 1024 * 1024
MAX_HISTORY = 32 * 1024 * 1024


def download():
    """Fetch only the ECB time series. Read the sole CSV member in memory."""
    with closing(http.client.HTTPSConnection("www.ecb.europa.eu", timeout=30)) as server:
        server.request("GET", "/stats/eurofxref/eurofxref-hist.zip")
        reply = server.getresponse()
        if reply.status != 200:
            raise ValueError(f"ECB returned HTTP {reply.status}")
        if reply.length is not None and reply.length > MAX_ARCHIVE:
            raise ValueError("oversized ECB response")
        data = reply.read(MAX_ARCHIVE + 1)
        if len(data) > MAX_ARCHIVE or reply.length:
            raise ValueError("oversized or incomplete ECB response")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            name = "eurofxref-hist.csv"
            if archive.namelist() != [name]:
                raise ValueError("unexpected ECB archive contents")
            member = archive.getinfo(name)
            if (member.file_size > MAX_HISTORY or member.flag_bits & 1
                    or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                raise ValueError("unsupported or oversized ECB file")
            with archive.open(member) as stream:
                raw = stream.read(MAX_HISTORY + 1)
            if len(raw) != member.file_size:
                raise ValueError("incomplete ECB history")
            return raw.decode("ascii")
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError) as error:
        raise ValueError("damaged ECB archive") from error


def sync(db, version, coverage, through):
    day(through)
    refresh(db, version, download(), coverage, through)
    if release(db, None)[1] != version:
        raise ValueError("requested version is inactive after rollback or a later import")


def refresh(db, version, data, coverage, through=None):
    if not (1 <= len(version) <= 128 and version.isascii()
            and all(c.isalnum() or c in "-._" for c in version)):
        raise ValueError("invalid version")
    codes, rows = parse(data, coverage)
    if through is not None and max(rows) != through:
        raise ValueError(f"expected history through {through}, got {max(rows)}")
    with db:
        db.execute("BEGIN IMMEDIATE")
        check_references(db)
        old = db.execute("SELECT revision, codes FROM releases WHERE version=?", (version,)).fetchone()
        if old:
            if codes != old[1] or rows != history(db, old[0]):
                raise ValueError("version already used for different data")
            return
        last = db.execute("SELECT revision, codes FROM releases ORDER BY revision DESC LIMIT 1").fetchone()
        previous = history(db, last[0]) if last else {}
        if (last and last[1] != codes) or not previous.keys() <= rows.keys():
            raise ValueError("currency schema changed or history shortened")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        revision = db.execute("""
            INSERT INTO releases(version, imported, provider, base, codes, checksum) VALUES (?, ?, 'ECB', 'EUR', ?, ?)
        """, (version, now, codes, checksum(codes, rows))).lastrowid
        db.executemany("INSERT INTO changes VALUES (?, ?, ?, ?)", (
            (date, revision, *values) for date, values in rows.items() if previous.get(date) != values
        ))
        _activate(db, revision)


def lookup(db, version, requested, source, target):
    """Explain a cross rate. Conversion and minor-unit rounding stay in Rust."""
    when = day(requested)
    revision, version, imported, provider, base, codes = release(db, version)
    result = dict(requested=requested, source=code(source), target=code(target),
                  provider=provider, base=base, version=version, imported=imported,
                  published=None, reference=None, rate=None, reason=None)
    rows = history(db, revision)
    reference = next((date for date in rows if date <= requested), None)
    if reference is None:
        return dict(result, reason="no-prior-row")
    published, quotes = rows[reference]
    result.update(reference=reference, published=published)
    if (when - day(reference)).days > 7:
        return dict(result, reason="stale")
    values = dict(zip(codes.split(","), quotes.split(",")))
    values[base] = "1"
    for key, currency in [("source", source), ("target", target)]:
        value = values.get(currency)
        if value in (None, "", "N/A"):
            return dict(result, reason="missing-" + key)
        result[key + "_quote"] = value
    context = decimal.Context(prec=16, rounding=decimal.ROUND_HALF_EVEN)
    result["rate"] = str(context.divide(decimal.Decimal(values[target]), decimal.Decimal(values[source])))
    return result


def export(db, version, destination):
    revision, version, _, _, _, codes = release(db, version)
    db_path = Path(db.execute("PRAGMA database_list").fetchone()[2])
    path = destination.resolve()
    if path in [Path(str(db_path) + suffix) for suffix in ("", "-journal", "-wal", "-shm")]:
        raise ValueError("refusing to overwrite the database")
    rows = history(db, revision)
    output = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, mode="w",
                                         encoding="ascii", newline="")
    temporary = Path(output.name)
    try:
        with output:
            output.write(f"Date,{codes},\n")
            for date, (_, quotes) in rows.items():
                output.write(f"{date},{quotes},\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    commands = parser.add_subparsers(required=True, dest="command")
    add = commands.add_parser("refresh")
    add.add_argument("version")
    add.add_argument("csv", type=Path)
    add.add_argument("coverage", type=Path)
    daily = commands.add_parser("sync", help="fetch and check the ECB history")
    daily.add_argument("version")
    daily.add_argument("coverage", type=Path)
    daily.add_argument("--through", required=True, help="expected latest reference date (YYYY-MM-DD)")
    commands.add_parser("activate").add_argument("version")
    commands.add_parser("status")
    write = commands.add_parser("export")
    write.add_argument("destination", type=Path)
    write.add_argument("--version")
    quote = commands.add_parser("quote")
    quote.add_argument("date")
    quote.add_argument("source")
    quote.add_argument("target")
    quote.add_argument("--version")
    args = parser.parse_args()
    try:
        if args.command not in ("refresh", "sync") and not args.database.is_file():
            raise ValueError("missing history database")
        mode = {"refresh": "rwc", "sync": "rwc", "activate": "rw"}.get(args.command, "ro")
        with closing(connect(args.database, mode)) as db:
            if args.command == "refresh":
                refresh(db, args.version, args.csv.read_text(encoding="ascii"),
                        args.coverage.read_text(encoding="ascii"))
            elif args.command == "sync":
                sync(db, args.version, args.coverage.read_text(encoding="ascii"), args.through)
            elif args.command == "activate":
                activate(db, args.version)
            elif args.command == "export":
                print(export(db, args.version, args.destination))
                return
            elif args.command == "quote":
                result = lookup(db, args.version, args.date, args.source, args.target)
                for key, value in result.items():
                    print(key, value if value is not None else "-")
                return 1 if result["reason"] else 0
            revision, version, imported, provider, base, codes = release(db, None)
            print(version, provider, base, codes, "through", max(history(db, revision)), "imported", imported)
    except (ValueError, OSError, sqlite3.Error, http.client.HTTPException) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
