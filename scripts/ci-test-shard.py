"""Emit Cargo package arguments for a Linux test shard into GITHUB_ENV."""

import json
import os
import subprocess


def main():
    metadata = subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version=1"])
    selected = set(json.loads(os.environ["SELECTED"]))
    hourly = os.environ["EVENT"] in ("schedule", "workflow_dispatch")
    ordinary = sorted(
        (p for p in json.loads(metadata)["packages"]
         if p["name"] not in {"turbo", "turbo-fuzz"} and (hourly or p["name"] in selected)),
        key=lambda p: p["name"],
    )
    first = int(os.environ["SHARD"]) - 1
    count = int(os.environ["COUNT"])
    shard = ordinary[first::count]
    if not shard:
        raise SystemExit("no packages selected for this test shard")
    print("PACKAGES=" + " ".join("-p " + p["name"] for p in shard))
    docs = [p["name"] for p in shard if any(target["doctest"] for target in p["targets"])]
    print("DOC_PACKAGES=" + " ".join("-p " + name for name in docs))


if __name__ == "__main__":
    main()
