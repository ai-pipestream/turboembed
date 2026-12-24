"""Run the same date collector at two local Git revisions and compare with hand labels."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from score import compare, load_cases

ROOT = Path(__file__).resolve().parents[3]
LABELS = ROOT / "analysis/grammar/eval/date_ranges.tsv"
COLLECTOR = Path("analysis/query/examples/date_readings.rs")
BASE = "b48db713d3d80610268c09e0ae0e3799f410cab5"
HEAD = "b3d2ce9162d014012d9327e4537e3afb96ad0192"


def resolve(rev):
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"],
        cwd=ROOT, text=True,
    ).strip()


def collect(sha, cases, output):
    # Build in independent archives, including separate target directories.
    # No checkout switches, shared build artifacts or edits to either revision.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        src = Path(tmp)
        with subprocess.Popen(["git", "archive", sha], cwd=ROOT, stdout=subprocess.PIPE) as git:
            subprocess.run(["tar", "-xf", "-"], cwd=src, stdin=git.stdout, check=True)
            if git.wait():
                raise RuntimeError(f"git archive failed for {sha}")
        shutil.copyfile(ROOT / COLLECTOR, src / COLLECTOR)
        inputs = "".join(f"{c.id}\t{c.lang}\t{c.text}\n" for c in cases.values())
        with output.open("w", encoding="utf-8") as stream:
            subprocess.run(
                ["cargo", "run", "--locked", "-p", "turbo-query", "--example", "date_readings"],
                cwd=src, env=dict(os.environ, CARGO_TARGET_DIR=str(src / "target")),
                input=inputs, text=True, encoding="utf-8", stdout=stream, check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for raw observations and scores")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--head", default=HEAD)
    args = parser.parse_args()
    cases = load_cases(LABELS)
    out = args.output.resolve()
    revisions = {"base": resolve(args.base), "head": resolve(args.head)}
    out.mkdir(parents=True)
    with (out / "manifest.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerows(revisions.items())
        for path in [LABELS, ROOT / COLLECTOR, Path(__file__), Path(__file__).with_name("score.py")]:
            writer.writerow([path.name, hashlib.sha256(path.read_bytes()).hexdigest()])
    for name, sha in revisions.items():
        collect(sha, cases, out / f"{name}.tsv")
    compare(cases, out)


if __name__ == "__main__":
    main()
