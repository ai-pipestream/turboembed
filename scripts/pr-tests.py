#!/usr/bin/env python3
"""Select PR tests from the changed paths and the checked-out Cargo workspace."""

import json
import os
from pathlib import Path
import subprocess
import sys


def covered_by_lint(path):
    return (path.startswith((".github/runner/", "scripts/runner-supervise"))
            or path in {"README.md", "CHANGELOG.md", "AGENTS.md", "LICENSE", "NOTICE", "rustfmt.toml"}
            or (path.startswith("docs/") and path.endswith(".md")))


def select(paths, packages, root):
    owners = {Path(p["manifest_path"]).parent: p["name"] for p in packages}
    # Cargo builds dev-dependencies of the package under test only.
    dependencies = {
        p["name"]: {owners[Path(dep["path"])] for dep in p["dependencies"]
                    if dep.get("path") and Path(dep["path"]) in owners
                    and (p["name"] == "turbo" or dep["kind"] != "dev")}
        for p in packages
    }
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
        if path.startswith(("server/", "demo/", "clients/python/", ".github/actions/setup-buf/",
                            "scripts/package-proto-stubs.", "scripts/build-web.",
                            "scripts/e2e-web.", "scripts/generate-web-stubs.")):
            lanes.add("proto")
        elif path.startswith(("clients/java", "clients/pom.xml", "scripts/maven-ci")):
            lanes.update(("java", "proto"))
        elif path.startswith("include/"):
            selected.add("turbo")
        elif path.startswith(".github/actions/apt-install/"):
            lanes.add("backend-linux")
        elif not owner and not covered_by_lint(path):
            full = True  # Shared fixtures, lockfiles, CI edits and unowned paths.

    if full:
        selected = set(owners.values())
        lanes.update(("java", "proto", "backend-linux", "backend-macos"))
    # The hosted backend jobs compile turbo and its test targets. Only a
    # dependency reachable from turbo can change those builds on a PR.
    core_inputs = {"turbo"}
    pending = ["turbo"]
    while pending:
        extra = dependencies[pending.pop()] - core_inputs
        core_inputs.update(extra)
        pending.extend(extra)
    if selected & core_inputs:
        lanes.update(("backend-linux", "backend-macos"))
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
