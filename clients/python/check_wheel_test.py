#!/usr/bin/env python3
"""check_wheel.py refuses what PyPI refuses: given wheels it accepts,
this writes copies of each with one fault each and requires every copy
to be refused for that fault's reason. `scripts/package-proto-stubs.sh`
runs it on both wheels it has just built.

usage: check_wheel_test.py <wheel>...
"""

from __future__ import annotations

import pathlib
import sys
import tempfile
import zipfile

from check_wheel import problems, record_digest


def faulty_copy(src: pathlib.Path, dst: pathlib.Path, change, fix_record: bool, extra: str | None) -> None:
    """Copies `src` to `dst` with `change(name, data)` applied to each
    member (None drops it), RECORD rewritten to match when `fix_record`,
    and then an empty member `extra` added that RECORD does not list."""
    with zipfile.ZipFile(src) as zin:
        members = [(info, change(info.filename, zin.read(info.filename))) for info in zin.infolist()]
    members = [(info, data) for info, data in members if data is not None]
    if fix_record:
        record = next(info.filename for info, _ in members if info.filename.endswith(".dist-info/RECORD"))
        rows = [f"{info.filename},{record_digest(data)},{len(data)}" for info, data in members if info.filename != record]
        text = "\n".join([*rows, f"{record},,"]) + "\n"
        members = [(info, text.encode("utf-8") if info.filename == record else data) for info, data in members]
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info, data in members:
            zout.writestr(info, data)
        if extra is not None:
            zout.writestr(extra, b"")


def in_metadata(edit):
    """A change that applies `edit` to METADATA's text alone."""

    def change(name: str, data: bytes):
        if not name.endswith(".dist-info/METADATA"):
            return data
        text = data.decode("utf-8")
        edited = edit(text)
        if edited == text:
            raise SystemExit("the fault changed nothing in METADATA")
        return edited.encode("utf-8")

    return change


def replace(old: str, new: str):
    return in_metadata(lambda text: text.replace(old, new, 1))


def faults_refused(wheel: pathlib.Path) -> list[str]:
    """Each fault in a copy of `wheel` that check_wheel.py does not refuse
    for its reason."""
    if found := problems(wheel):
        return [f"{wheel.name} is refused before any fault: {found}"]
    name, version, _ = wheel.name.split("-", 2)
    unchanged = lambda n, d: d  # noqa: E731
    # (fault, change, RECORD rewritten to match, member added, reason)
    cases = [
        ("metadata 2.1 with License-File", replace("Metadata-Version: 2.4", "Metadata-Version: 2.1"), True, None,
         "license-file introduced in metadata version 2.4"),
        ("a License-File path outside licenses/", replace("License-File: LICENSE", "License-File: licenses/LICENSE"),
         True, None, "License-File licenses/LICENSE is not at"),
        ("License beside License-Expression",
         replace("License-Expression: Apache-2.0\n", "License-Expression: Apache-2.0\nLicense: Apache-2.0\n"),
         True, None, "License beside License-Expression"),
        ("another version in METADATA", replace(f"Version: {version}\n", f"Version: {version}.post1\n"), True, None,
         "is not the METADATA version"),
        ("a local version", replace(f"Version: {version}\n", f"Version: {version}+local\n"), True, None,
         "local version"),
        ("a direct reference",
         replace("Requires-Python:", "Requires-Dist: grpcio @ https://example.org/grpcio.whl\nRequires-Python:"),
         True, None, "direct reference"),
        ("no description", in_metadata(lambda text: text.split("Description-Content-Type:", 1)[0]), True, None,
         "no project description"),
        ("a member RECORD does not list", unchanged, False, f"{name}/extra.py", "RECORD lists"),
        ("a file changed after RECORD", lambda n, d: d + b"#\n" if n == f"{name}/__init__.py" else d, False, None,
         "does not match the file"),
        ("no WHEEL", lambda n, d: None if n.endswith(".dist-info/WHEEL") else d, True, None,
         f"no {name}-{version}.dist-info/WHEEL"),
    ]
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (fault, change, fix_record, extra, reason) in enumerate(cases):
            faulty = pathlib.Path(tmp) / str(i) / wheel.name
            faulty.parent.mkdir()
            faulty_copy(wheel, faulty, change, fix_record, extra)
            found = problems(faulty)
            if any(reason in p for p in found):
                print(f"{wheel.name}: refused: {fault}")
            else:
                failed.append(f"{wheel.name}: {fault}: expected {reason!r}, got {found}")
    return failed


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__.rsplit("usage: ", 1)[1].strip())
    failed = [f for arg in sys.argv[1:] for f in faults_refused(pathlib.Path(arg))]
    if failed:
        raise SystemExit("check_wheel.py accepts what PyPI refuses:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
