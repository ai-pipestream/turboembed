#!/usr/bin/env python3
"""Red/green cases for scripts/check-changelog-priority.py.

Runs the checker against the repository and against mutated copies of
CHANGELOG.md and docs/grpc.md, and against trees with no server source.
Usage: python3 -I scripts/check-changelog-priority-test.py
"""
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CHECK = ROOT / "scripts/check-changelog-priority.py"
CHANGELOG = (ROOT / "CHANGELOG.md").read_text()
GRPC = (ROOT / "docs/grpc.md").read_text()

# The x-turbo-priority line as #2816 merged it.
MERGED_2816 = """- Per-call `x-turbo-priority` metadata (`interactive` or `bulk`): a call
  that sends it waits in a bounded two-lane queue in front of the
  model's session pool, within its `grpc-timeout`, before an excess
  caller is refused with `UNAVAILABLE` (`TURBO_E_BUSY`) (#2370). For
  `ModelInfer` the queue is opt-in: without the header a call with every
  session held is still refused at once with `UNAVAILABLE`, as in
  v0.1.0. The search service and `ProjectChunks` always queue, with a
  default priority when the header is absent: `interactive` for
  `Search` and `ProjectChunks`, `bulk` for `IndexDocuments` and
  `Reindex` (#2614).
"""


def paragraph(text):
    start = text.index("- Per-call `x-turbo-priority`")
    end = text.index("\n- ", start + 1) + 1
    return start, end


def with_paragraph(new):
    start, end = paragraph(CHANGELOG)
    return CHANGELOG[:start] + new + CHANGELOG[end:]


def replaced(text, old, new):
    assert old in text, f"fixture text not found: {old!r}"
    return text.replace(old, new, 1)


def run(tmp, repo=ROOT, changelog=CHANGELOG, grpc=GRPC):
    c = tmp / "CHANGELOG.md"
    g = tmp / "grpc.md"
    c.write_text(changelog)
    g.write_text(grpc)
    out = subprocess.run([sys.executable, "-I", str(CHECK), str(repo), str(c), str(g)], capture_output=True,
                         text=True)
    return out.returncode, out.stdout


def main():
    para = CHANGELOG[slice(*paragraph(CHANGELOG))]
    cases = [
        ("repository as it stands", {}, 0, "7 handlers, 0 problems"),
        ("line as #2816 merged it", {"changelog": with_paragraph(MERGED_2816)}, 1),
        ("no server/src", {"repo": "EMPTY"}, 2),
        ("server/src without handlers", {"repo": "NOHANDLERS"}, 2),
        ("AnalyzeQuery in both lanes",
         {"changelog": with_paragraph(replaced(para, "`bulk` for `IndexDocuments`",
                                               "`bulk` for `AnalyzeQuery`, `IndexDocuments`"))}, 1),
        ("AnalyzeQuery in both lanes, after the bulk attribution",
         {"changelog": with_paragraph(replaced(para, "`Reindex` (#2614). `AnalyzeStream`",
                                               "`Reindex` (#2614) and `AnalyzeQuery` (#2370). `AnalyzeStream`"))},
         1),
        ("Search moved to bulk",
         {"changelog": with_paragraph(replaced(replaced(para, "`Search` and\n  `ProjectChunks` (#2614)",
                                                        "`ProjectChunks` (#2614)"),
                                               "`bulk` for `IndexDocuments`",
                                               "`bulk` for `Search`, `IndexDocuments`"))},
         1),
        ("RerankAndHighlight dropped from the calls that use the queue",
         {"changelog": with_paragraph(replaced(para, "`AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`,",
                                               "`AnalyzeQuery`, `ProjectChunks`,"))}, 1),
        ("unknown RPC in the interactive lane",
         {"changelog": with_paragraph(replaced(para, "`interactive` for\n  `AnalyzeQuery`",
                                               "`interactive` for\n  `BogusCall`, `AnalyzeQuery`"))}, 1),
        ("unknown RPC among the calls that use the queue",
         {"changelog": with_paragraph(replaced(para, "`AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`,",
                                               "`BogusCall`, `AnalyzeQuery`, `RerankAndHighlight`, `ProjectChunks`,"))},
         1),
        ('"always queue" put back',
         {"changelog": with_paragraph(replaced(para, "use the queue whenever", "always queue whenever"))}, 1),
        ("docs/grpc.md without the missing-header sentence",
         {"grpc": replaced(GRPC, "When the header is absent,", "Without the header,")}, 1),
        ("docs/grpc.md with Reindex in both lanes",
         {"grpc": replaced(GRPC, "`Search` queue as\n`interactive`",
                           "`Search`, and `Reindex` queue as\n`interactive`")},
         1),
    ]
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        (tmp / "EMPTY").mkdir()
        (tmp / "NOHANDLERS/server/src").mkdir(parents=True)
        (tmp / "NOHANDLERS/server/src/lib.rs").write_text("pub fn nothing() {}\n")
        for name, kw, want, *expect in cases:
            if kw.get("repo") in ("EMPTY", "NOHANDLERS"):
                kw = dict(kw, repo=tmp / kw["repo"])
            rc, out = run(tmp, **kw)
            ok = rc == want and all(e in out for e in expect)
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {rc}, want {want}" + "".join(f", {e!r}" for e in expect))
            if not ok:
                print("     " + out.strip().replace("\n", "\n     "))
    print(f"{len(cases)} cases, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
