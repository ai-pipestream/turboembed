#!/usr/bin/env python3
"""Checks the CHANGELOG x-turbo-priority paragraph against the server code.

Finds every gRPC handler that defaults a missing x-turbo-priority header
(`unwrap_or(Priority::X)` or `check_rpc_headers(.., Priority::X)`), maps the
handler to its RPC name, and requires the paragraph to name that RPC in the
right default list. It also refuses "always queue": a call takes the queue
only when it needs a model session (ProjectChunks without a query takes
none). Usage: scripts/check-changelog-priority.py <repo> [changelog-file]
"""
import re, sys, pathlib

repo = pathlib.Path(sys.argv[1])
changelog = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else repo / "CHANGELOG.md"

def camel(n): return "".join(p.capitalize() for p in n.split("_"))

found = {}
for f in (repo / "server/src").rglob("*.rs"):
    if "test" in f.name: continue
    src = f.read_text()
    for m in re.finditer(r"(?:unwrap_or\((?:crate::priority::)?Priority::(\w+)\)|check_rpc_headers\([^)]*Priority::(\w+)\))", src):
        prio = (m.group(1) or m.group(2)).lower()
        head = src[:m.start()]
        fns = re.findall(r"(?:pub(?:\([^)]*\))? )?async fn (\w+)", head)
        if not fns: continue
        name = fns[-1]
        if name == "start_progressive": name = "analyze_document_progressive"
        found[camel(name)] = prio

text = changelog.read_text()
para = re.search(r"- Per-call `x-turbo-priority`.*?(?=\n- |\n\n)", text, re.S).group(0)
para = " ".join(para.split())
inter = re.search(r"`interactive` for (.*?), `bulk` for", para)
bulk = re.search(r"`bulk` for (.*?)\(#", para)
lists = {"interactive": inter.group(1) if inter else "", "bulk": bulk.group(1) if bulk else ""}
bad = 0
for rpc, prio in sorted(found.items()):
    ok = f"`{rpc}`" in lists[prio]
    print(f"{'ok ' if ok else 'MISSING'} {rpc:28} default {prio}")
    bad += not ok
if "always queue" in para:
    print("WRONG   paragraph says \"always queue\"; the queue is only used when a model session is needed")
    bad += 1
print(f"{len(found)} handlers, {bad} problems")
sys.exit(1 if bad else 0)
