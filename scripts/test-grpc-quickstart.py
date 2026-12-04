#!/usr/bin/env python3
"""Run the quick start shell snippets using the CLI with both checkout and packaged protos."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent.parent


def messages(path):
    data = path.read_text().lstrip()
    decoder = json.JSONDecoder()
    while data:
        message, end = decoder.raw_decode(data)
        yield message
        data = data[end:].lstrip()


def progressive(path):
    events = list(messages(path))
    assert events and "started" in events[0], events
    assert any("layersReady" in event for event in events), events
    assert not any("stepFailed" in event for event in events), events
    assert "receipt" in events[-1], events
    return events[-2]["complete"]


def replay(bundle, archive=None):
    guide = (ROOT / "docs/grpc-quickstart.md").read_text()
    startup, source_setup, release_setup, minimal, default, stream, pii = re.findall(
        r"^```sh\n(.*?)^```$", guide, re.M | re.S
    )
    assert re.findall(r"^```python\n(.*?)^```$", guide, re.M | re.S) == [
        (ROOT / "clients/python/quickstart_smoke.py").read_text()
    ]

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        if archive is None:
            (work / "server").symlink_to(ROOT / "server", target_is_directory=True)
            setup = source_setup
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(work, filter="data")
            work /= archive.name.removesuffix(".tar.gz")
            setup = release_setup
        (work / "bundles").mkdir()
        (work / "bundles/potion-base-8M").symlink_to(bundle, target_is_directory=True)
        with (work / "server.log").open("w") as log:
            server = subprocess.Popen(
                ["bash", "-ec", "exec " + startup], cwd=work, stdout=log, stderr=log
            )
        try:
            subprocess.run(
                ["bash", "-ec", """
for attempt in {1..50}; do
    if turbo-kserve health --addr 127.0.0.1:8081 >/dev/null 2>&1; then
        exit 0
    fi
    sleep 0.2
done
exit 1
"""],
                cwd=work, timeout=20, check=True,
            )
            if server.poll() is not None:
                raise RuntimeError("quick start server exited during startup")
            # Keep setup and calls in the same shell so they share the proto variable.
            calls = "\n".join(
                f"{{\n{call}}} >{name}.json"
                for name, call in zip(
                    ("minimal", "default", "stream", "pii"), (minimal, default, stream, pii)
                )
            )
            subprocess.run(["bash", "-ec", setup + calls], cwd=work, timeout=60, check=True)
        except (subprocess.SubprocessError, OSError, RuntimeError):
            print((work / "server.log").read_text(), file=sys.stderr)
            raise
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

        basic = progressive(work / "minimal.json")
        assert basic["graph"] and "typed" not in basic
        typed = progressive(work / "default.json")["typed"]
        assert typed["offsets"] == "OFFSET_MODE_CODE_POINT"
        kinds = {key for layer in typed["layers"] for ann in layer.get("annotations", []) for key in ann}
        assert {"sentence", "token", "entity", "chunk"} <= kinds, kinds
        assert any(
            ann.get("vector", {}).get("dim", 0) > 0 and not ann["vector"].get("empty", False)
            for layer in typed["layers"] if layer.get("anchorLayer") == "turbo:chunks"
            for ann in layer.get("annotations", [])
        )
        replies = list(messages(work / "stream.json"))
        assert [reply["id"] for reply in replies] == ["s1", "s2", "s3"], replies
        first, second, third = replies
        assert not first["vectors"]["tokens"].get("truncated", False)
        tokens = second["vectors"]["tokens"]
        assert tokens["truncated"] and 0 < tokens["kept"] <= 8, tokens
        assert third["failure"]["message"], third

        withheld = progressive(work / "pii.json")["typed"]
        assert not withheld.get("rawText") and withheld["withheldTextLen"] > 0
        findings = [
            ann for layer in withheld["layers"] if layer["id"] == "turbo:pii"
            for ann in layer.get("annotations", []) if "pii" in ann
        ]
        assert findings and all(ann["spans"] and "withheld" in ann["pii"]["value"] for ann in findings)
    print("All four grpcurl quick start calls passed with", "checkout protos" if archive is None else "packaged protos")


if __name__ == "__main__":
    archive, bundle = (Path(arg).resolve() for arg in sys.argv[1:])
    replay(bundle)
    replay(bundle, archive)
