#!/usr/bin/env python3
"""Select PR tests from the changed paths and the checked-out Cargo workspace."""

import json
import os
from pathlib import Path
import subprocess
import sys


# Non-Rust inputs compiled into, embedded by, or read from the tests of
# crates that have no Cargo.toml edge to the files' owning crate, so the
# reverse dependency closure below cannot reach the consumer:
#
#   server/proto/           compiled by the clients/rust and zoo-remote
#                           build scripts, parsed by demo/tests/methods.rs
#   demo/static/            the page, its bundle and its sample texts, compiled
#                           into turbo-web, which the demo and the server run
#   docs/analysis.md        embedded by the Markdown parser and structure tests
#   docs/pii.md             checked by analysis/pii/tests/docs_paths.rs
#   docs/licences.md        embedded by analysis/normalize/tests/extracted_pdf.rs
#   docs/splate.md          embedded by analysis/eval/tests/splate_record.rs
#   NOTICE                  embedded by analysis/matcher/tests/phonetic.rs
#   clients/java mapping cases   checked by server/tests/typed_java_cases.rs
#   include/                read by server/src/status.rs; compiled into turbo
#   bundle/recipes/         embedded by core tokenizer pair tests and the
#                           eval record tests
#   analysis/zoo/index/zoo.json and analysis/train-recipes/masc-references.txt
#                           embedded by analysis/pins/src/lib.rs
#   analysis/normalize/tests/data/WordBreakTest-18.0.0.txt
#                           read by analysis/tokenize/tests/wordbreak.rs
#   analysis/hunspell/tests/snapshot-pairs.txt
#                           read by the goldens-tool recipe tests
#   analysis/coref/src/lexicon/first-names-en.txt
#                           compiled into the place-name step of turbo-geo
#   manual/                 embedded by the turbo-manual build script
CROSS_CRATE_INPUTS = (
    ("server/proto/", ("turbo-client", "turbo-zoo-remote", "turbo-kserve-demo")),
    ("demo/static/", ("turbo-web",)),
    ("docs/analysis.md", ("turbo-markdown-parser", "turbo-structure", "turbo-bpe-trainer")),
    ("docs/normalizers.md", ("turbo-normalize",)),
    ("docs/grpc.md", ("turbo-kserve",)),
    ("docs/pii.md", ("turbo-pii",)),
    ("docs/licences.md", ("turbo-normalize",)),
    ("docs/splate.md", ("turbo-eval",)),
    ("NOTICE", ("turbo-matcher",)),
    ("clients/java/src/test/resources/mapping-cases.txt", ("turbo-kserve",)),
    ("clients/java-api/", ("turbo-kserve",)),
    ("include/", ("turbo",)),
    ("bundle/recipes/", ("turbo", "turbo-eval")),
    ("analysis/sat/tests/data/texts.jsonl", ("turbo",)),
    ("analysis/goldens/data/", ("turbo-hunspell", "turbo-phrase-chunker")),
    ("analysis/zoo/index/zoo.json", ("turbo-pins",)),
    ("analysis/train-recipes/masc-references.txt", ("turbo-pins",)),
    ("analysis/normalize/tests/data/WordBreakTest-18.0.0.txt", ("turbo-tokenize",)),
    ("analysis/hunspell/tests/snapshot-pairs.txt", ("turbo-goldens-tool",)),
    ("analysis/coref/src/lexicon/first-names-en.txt", ("turbo-geo",)),
    ("manual/", ("turbo-manual",)),
    ("manual/examples/", ("turbo-manual-examples",)),
)


def covered_by_lint(path):
    return (path.startswith((".github/runner/", "scripts/runner-supervise"))
            or path in {"README.md", "CHANGELOG.md", "AGENTS.md", "rustfmt.toml"}
            or (path.startswith("docs/") and path.endswith(".md")))


def select(paths, packages, root):
    owners = {Path(p["manifest_path"]).parent: p["name"] for p in packages}
    names = set(owners.values())
    # Forward path dependencies. Cargo builds dev-dependencies only for the
    # package under test, so keep those edges apart.
    inputs = {p["name"]: set() for p in packages}
    dev_inputs = {p["name"]: set() for p in packages}
    for p in packages:
        for dep in p["dependencies"]:
            if not dep.get("path") or Path(dep["path"]) not in owners:
                continue
            (dev_inputs if dep["kind"] == "dev" else inputs)[p["name"]].add(
                owners[Path(dep["path"])])
    # Reverse edges: who builds a changed crate in.
    dependents = {name: set() for name in names}
    dev_dependents = {name: set() for name in names}
    for name in names:
        for need in inputs[name]:
            dependents[need].add(name)
        for need in dev_inputs[name]:
            dev_dependents[need].add(name)
    selected = set()
    lanes = set()
    full = False
    for path in paths:
        file = root / path
        owner = next((owners[parent] for parent in file.parents if parent in owners), None)
        if path.endswith("/Cargo.toml") and not file.is_file():
            full = True  # A removed member may now sit under a different owning crate.
        if owner:
            selected.add(owner)
        extra = {pkg for prefix, pkgs in CROSS_CRATE_INPUTS
                 if path.startswith(prefix) for pkg in pkgs}
        selected.update(extra)
        if path in {"LICENSE", "NOTICE"} or path.startswith((
                "examples/docling/clients/", "examples/docling/data/", "examples/manual/",
                "server/", "demo/", "turbo-web/", "clients/python/", "docs/grpc-quickstart.md", ".github/actions/setup-buf/",
                "scripts/package-proto-stubs.", "scripts/build-web.", "scripts/e2e-web.", "scripts/generate-web-stubs.")):
            lanes.add("proto")
        elif path.startswith(("clients/java", "clients/build.gradle", "clients/settings.gradle",
                              "clients/gradle")):
            lanes.update(("java", "proto"))
        elif path.startswith(".github/actions/apt-install/"):
            lanes.add("backend-linux")
        elif not owner and not extra and not covered_by_lint(path):
            full = True  # Shared fixtures, lockfiles, CI edits and unowned paths.

    if full:
        selected = set(names)
        lanes.update(("java", "proto", "backend-linux"))
    # A change to a crate reaches every crate that builds it in: follow
    # reverse normal and build dependencies to a fixpoint, then take one
    # hop over reverse dev dependencies (a dependency's dev-dependencies
    # are not compiled).
    pending = list(selected)
    while pending:
        extra = dependents[pending.pop()] - selected
        selected.update(extra)
        pending.extend(extra)
    for name in list(selected):
        selected.update(dev_dependents[name])
    # The hosted Linux backend job compiles turbo and its test targets. Only
    # a dependency reachable from turbo can change that build on a PR. The
    # macOS backend lane runs only on the hourly run, so a PR never selects it.
    core_inputs = {"turbo"}
    pending = ["turbo"]
    while pending:
        name = pending.pop()
        edges = (inputs[name] | dev_inputs[name]) if name == "turbo" else inputs[name]
        extra = edges - core_inputs
        core_inputs.update(extra)
        pending.extend(extra)
    if selected & core_inputs:
        lanes.add("backend-linux")
    if "turbo-kserve" in selected:
        lanes.add("proto")  # Client smoke tests exercise the running server.
    if "turbo" in selected:
        lanes.add("java")
    if selected & {"turbo", "turbo-bundle"}:
        lanes.add("static")
    return {
        "packages": sorted(selected),
        "lanes": sorted(lanes),
        "shards": [1, 2, 3, 4] if full else [1],
        "features": bool(selected & {"turbo", "turbo-kserve", "turbo-vector-index", "turbo-pii",
                                     "turbo-goldens-tool", "turbo-trainer"}),
        "ordinary": bool(selected - {"turbo", "turbo-fuzz"}),
    }


def main():
    base, head = sys.argv[1:]
    diff = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...{head}"])
    paths = [os.fsdecode(p) for p in diff.split(b"\0") if p]
    workspace = json.loads(subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"]))
    plan = select(paths, workspace["packages"], Path(workspace["workspace_root"]))
    for key, value in plan.items():
        print(f"{key}={json.dumps(value, separators=(',', ':'))}")


if __name__ == "__main__":
    main()
