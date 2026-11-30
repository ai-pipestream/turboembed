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
  in exactly one lane, the right one, and no other RPC in either lane.

It refuses a tree with no server/src, or one where no handler is found, so an
empty discovery never passes.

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


def discover(src_root):
    """Maps each RPC that defaults a missing header to its lane."""
    found = {}
    for path in sorted(src_root.rglob("*.rs")):
        if "test" in path.name:
            continue
        text = path.read_text()
        for m in HANDLER_DEFAULT.finditer(text):
            lane = (m.group(1) or m.group(2)).lower()
            fns = re.findall(r"\bfn (\w+)", text[: m.start()])
            if not fns:
                continue
            name = fns[-1]
            if name == "start_progressive":
                name = "analyze_document_progressive"
            found[camel(name)] = lane
    return found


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
    found = discover(src_root)
    if not found:
        print(f"ERROR   no handler under {src_root} defaults a missing x-turbo-priority header")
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

    doc = flat(grpc_doc.read_text())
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
