#!/usr/bin/env python3
"""Checks the x-turbo-priority text in CHANGELOG.md and docs/grpc.md against the server.

Finds every gRPC handler under server/src that parses x-turbo-priority with a
default lane (`from_metadata(..)?.unwrap_or(Priority::X)` or
`check_rpc_headers(.., Priority::X)`) and requires:

- the CHANGELOG paragraph to list every such RPC in the sentence that names
  the calls using the queue, and in exactly one default lane, the right one,
  and to list no RPC there that no handler defaults;
- the CHANGELOG paragraph not to say "always queue": a call takes the queue
  only when it needs a model session;
- the docs/grpc.md "When the header is absent" sentence to put every such RPC
  in exactly one lane, the right one, and no other RPC in either lane;
- the docs/grpc.md list of calls the header routes to equal those RPCs plus
  the calls that read it with no default (ModelInfer);
- both texts to keep the phrases in REQUIRED, which carry the ModelInfer and
  AnalyzeStream claims the lane lists cannot.

It exits 2 on a tree with no server/src, one where no handler is found, a
header read it cannot classify (any Priority::from_metadata or
check_rpc_headers call outside a known shape), or a missing CHANGELOG or
docs file, so an empty or partial discovery never passes.

Usage: scripts/check-changelog-priority.py <repo> [changelog-file] [grpc-doc]
Exit 0 when everything matches, 1 on a mismatch, 2 on unusable input.
"""
import pathlib
import re
import sys

LANES = ("interactive", "bulk")

HANDLER_DEFAULT = re.compile(
    r"from_metadata\([^;]*?\)\?\s*\.unwrap_or\((?:crate::priority::)?Priority::(\w+)\)"
    r"|check_rpc_headers\([^)]*Priority::(\w+)\)"
)


def camel(name):
    return "".join(part.capitalize() for part in name.split("_"))


# Header reads that are not a defaulting handler but are known: ModelInfer
# reads the header with no default (the queue is opt-in), and
# check_rpc_headers is the search service's helper, whose callers pass the
# default and are matched by HANDLER_DEFAULT.
KNOWN_NO_DEFAULT = {"model_infer": "ModelInfer"}
KNOWN_HELPERS = {"check_rpc_headers"}


def is_test_file(path, src_root):
    """True only for the tree's test modules: tests.rs, testing.rs, *_tests.rs,
    *_test.rs, or anything under a tests/ directory. A name that merely
    contains "test" (latest.rs, attest.rs) is scanned like any other file."""
    stem = path.stem
    if stem in ("tests", "testing") or stem.endswith(("_tests", "_test")):
        return True
    return "tests" in path.relative_to(src_root).parts[:-1]


def enclosing_fn(text, pos):
    fns = re.findall(r"\bfn (\w+)", text[:pos])
    return fns[-1] if fns else None


def discover(src_root):
    """Maps each RPC that defaults a missing header to its lane.

    Returns (found, opt_in, unclassified): opt_in holds the RPCs that read the
    header with no default, and unclassified lists every header read or
    check_rpc_headers call the checker cannot attribute, so a handler written
    in another shape fails closed instead of going unseen.
    """
    found, opt_in, unclassified = {}, set(), []
    for path in sorted(src_root.rglob("*.rs")):
        if is_test_file(path, src_root) or path.name == "priority.rs":
            continue
        text = path.read_text()
        matched = []
        for m in HANDLER_DEFAULT.finditer(text):
            matched.append((m.start(), m.end()))
            lane = (m.group(1) or m.group(2)).lower()
            name = enclosing_fn(text, m.start())
            if name is None:
                unclassified.append(f"{path}: default outside any fn")
                continue
            if name == "start_progressive":
                name = "analyze_document_progressive"
            found[camel(name)] = lane
        sites = [m.start() for m in re.finditer(r"(?<=Priority::)from_metadata\(", text)]
        sites += [m.start() for m in re.finditer(r"(?<!fn )\bcheck_rpc_headers\(", text)]
        for pos in sites:
            if any(a <= pos < b for a, b in matched):
                continue
            name = enclosing_fn(text, pos)
            if name in KNOWN_NO_DEFAULT:
                opt_in.add(KNOWN_NO_DEFAULT[name])
            elif name in KNOWN_HELPERS:
                continue
            else:
                line = text.count("\n", 0, pos) + 1
                unclassified.append(f"{path}:{line} in fn {name}")
    return found, opt_in, unclassified


def names(fragment):
    return set(re.findall(r"`(\w+)`", fragment or ""))


def check_unknown(where, listed, found, problems):
    for rpc in sorted(listed - set(found)):
        problems.append(f"WRONG   {where}: {rpc} is listed but no handler defaults a missing header for it")


def check_lanes(where, lists, found, problems):
    check_unknown(where, lists["interactive"] | lists["bulk"], found, problems)
    for rpc, lane in sorted(found.items()):
        hits = [l for l in LANES if rpc in lists[l]]
        if hits == [lane]:
            print(f"ok      {where}: {rpc} in {lane}")
        elif not hits:
            problems.append(f"MISSING {where}: {rpc} (default {lane}) is in no lane")
        elif len(hits) > 1:
            problems.append(f"WRONG   {where}: {rpc} is in both lanes, default is {lane}")
        else:
            problems.append(f"WRONG   {where}: {rpc} is in {hits[0]}, default is {lane}")


# Phrases that carry claims the lane lists cannot: ModelInfer without the
# header does not wait, and AnalyzeStream's yield is bounded and skips
# document-graph batches. Losing one is the regression #2855 and #2879 fixed.
REQUIRED = {
    "CHANGELOG": ("never waits", "either priority lane has waiters", "document-graph batches take no session",
                  "MAX_INTERACTIVE_BURST"),
    "docs/grpc.md": ("does not queue", "either priority lane has waiters", "document-graph batches take no",
                     "MAX_INTERACTIVE_BURST"),
}


def require_phrases(where, text, problems):
    for phrase in REQUIRED[where]:
        if phrase not in text:
            problems.append(f"MISSING {where}: the x-turbo-priority text no longer says {phrase!r}")


def flat(text):
    return " ".join(text.split())


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    repo = pathlib.Path(argv[1])
    changelog = pathlib.Path(argv[2]) if len(argv) > 2 else repo / "CHANGELOG.md"
    grpc_doc = pathlib.Path(argv[3]) if len(argv) > 3 else repo / "docs/grpc.md"

    src_root = repo / "server/src"
    if not src_root.is_dir():
        print(f"ERROR   {src_root} is not a directory")
        return 2
    found, opt_in, unclassified = discover(src_root)
    if unclassified:
        for u in unclassified:
            print(f"ERROR   cannot classify this x-turbo-priority read: {u}")
        return 2
    if not found:
        print(f"ERROR   no handler under {src_root} defaults a missing x-turbo-priority header")
        return 2
    for path in (changelog, grpc_doc):
        if not path.is_file():
            print(f"ERROR   {path} is not a file")
            return 2

    problems = []

    para = re.search(r"- Per-call `x-turbo-priority`.*?(?=\n- |\n\n|\Z)", changelog.read_text(), re.S)
    if not para:
        print(f"ERROR   {changelog} has no x-turbo-priority paragraph")
        return 2
    para = flat(para.group(0))
    users = re.search(r"((?:`\w+`[, ]*(?:and )?)+)use the queue whenever", para)
    listed = names(users.group(1) if users else "")
    check_unknown("CHANGELOG", listed, found, problems)
    for rpc in sorted(found):
        if rpc not in listed:
            problems.append(f"MISSING CHANGELOG: {rpc} is not named among the calls that use the queue")
    lists = {
        "interactive": names((re.search(r"`interactive` for (.*?), `bulk` for", para) or [None, ""])[1]),
        # The whole bulk clause, attributions included, up to the end of its sentence.
        "bulk": names((re.search(r"`bulk` for (.*?)\.(?:\s|$)", para) or [None, ""])[1]),
    }
    check_lanes("CHANGELOG", lists, found, problems)
    if "always queue" in para:
        problems.append('WRONG   CHANGELOG: says "always queue"; the queue is only used when a model session is needed')
    require_phrases("CHANGELOG", para, problems)

    doc = flat(grpc_doc.read_text())
    routed = re.search(r"metadata \(`interactive` or `bulk`\) routes (.*?) through a bounded", doc)
    want = set(found) | opt_in
    if not routed:
        problems.append(f"MISSING docs/grpc.md: no list of the calls x-turbo-priority routes")
    else:
        got = names(routed.group(1))
        for rpc in sorted(want - got):
            problems.append(f"MISSING docs/grpc.md: {rpc} is not in the list of routed calls")
        for rpc in sorted(got - want):
            problems.append(f"WRONG   docs/grpc.md: {rpc} is in the list of routed calls but reads no header")
    absent_para = re.search(r"When the header is absent,.*?(?=\n\n|\Z)", grpc_doc.read_text(), re.S)
    require_phrases("docs/grpc.md", flat(absent_para.group(0)) if absent_para else "", problems)
    absent = re.search(r"When the header is absent, (.*?) queue as `interactive`, and (.*?) queue as `bulk`", doc)
    if not absent:
        problems.append(f"MISSING {grpc_doc}: no \"When the header is absent\" sentence")
    else:
        check_lanes("docs/grpc.md", {"interactive": names(absent.group(1)), "bulk": names(absent.group(2))}, found,
                    problems)

    for p in problems:
        print(p)
    print(f"{len(found)} handlers, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
