#!/usr/bin/env python3
"""Holds built wheels to the checks PyPI makes before it accepts an upload.

PyPI reads a wheel's name and version from its file name and refuses it
unless `<name>-<version>.dist-info/` holds WHEEL, METADATA and a RECORD
that lists every file; unless METADATA passes `packaging`'s validation
(the release PyPI pins) with its metadata version accepted, no local
version, no License beside License-Expression, a Summary of at most 512
characters and no direct reference among the requirements; unless the
name and version in METADATA are the ones in the file name; and unless
every License-File is present under `.dist-info/licenses/`. This script
makes those checks and two of its own: every RECORD hash and size match
the file, and the wheel carries a project description. It runs on the
wheels `scripts/package-proto-stubs.sh` builds, before they are smoke
tested, so a wheel PyPI would refuse never reaches a release.

usage: check_wheel.py <wheel>...
"""

from __future__ import annotations

import base64
import csv
import hashlib
import pathlib
import sys
import zipfile

from packaging.metadata import ExceptionGroup, Metadata
from packaging.utils import canonicalize_name

# The core metadata versions PyPI accepts.
PYPI_METADATA_VERSIONS = {"1.0", "1.1", "1.2", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6"}
# Signatures that must be absent from RECORD.
RECORD_EXEMPT = ("RECORD.jws", "RECORD.p7s")


def record_digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode("ascii").rstrip("=")


def problems(path: pathlib.Path) -> list[str]:
    """Every reason PyPI, or the two checks of this script, refuse `path`."""
    parts = path.name.split("-", 2)
    if len(parts) != 3 or not path.name.endswith(".whl"):
        return ["the file name is not <name>-<version>-<tags>.whl"]
    name, version, _ = parts
    dist_info = f"{name}-{version}.dist-info"
    found: list[str] = []
    with zipfile.ZipFile(path) as zf:
        members = {n for n in zf.namelist() if not n.endswith("/")}
        for required in ("WHEEL", "METADATA", "RECORD"):
            if f"{dist_info}/{required}" not in members:
                found.append(f"no {dist_info}/{required}")
        if found:
            return found

        try:
            meta = Metadata.from_email(zf.read(f"{dist_info}/METADATA"), validate=True)
        except ExceptionGroup as group:
            return [f"METADATA: {e}" for e in group.exceptions]
        except ValueError as e:
            return [f"METADATA: {e}"]
        if meta.metadata_version not in PYPI_METADATA_VERSIONS:
            found.append(f"metadata version {meta.metadata_version} is not one PyPI accepts")
        if meta.version.local:
            found.append(f"local version {meta.version}")
        if meta.license and meta.license_expression:
            found.append("License beside License-Expression")
        if meta.summary and len(meta.summary) > 512:
            found.append("a Summary over 512 characters")
        for req in meta.requires_dist or []:
            if req.url is not None:
                found.append(f"a direct reference in Requires-Dist: {req}")
        if name != canonicalize_name(meta.name).replace("-", "_"):
            found.append(f"file name {name!r} is not the normalized name of {meta.name!r}")
        if version != str(meta.version):
            found.append(f"file version {version!r} is not the METADATA version {meta.version}")
        for lic in meta.license_files or []:
            if f"{dist_info}/licenses/{lic}" not in members:
                found.append(f"License-File {lic} is not at {dist_info}/licenses/{lic}")
        if not (meta.description or "").strip():
            found.append("no project description")

        rows = list(csv.reader(zf.read(f"{dist_info}/RECORD").decode("utf-8").splitlines()))
        listed = {row[0] for row in rows}
        expected = members - {f"{dist_info}/{s}" for s in RECORD_EXEMPT}
        if listed != expected:
            found.append(f"RECORD lists {sorted(listed - expected)} and misses {sorted(expected - listed)}")
        for row in rows:
            if row[0] == f"{dist_info}/RECORD" or row[0] not in members:
                continue
            data = zf.read(row[0])
            if row[1:] != [record_digest(data), str(len(data))]:
                found.append(f"RECORD hash or size of {row[0]} does not match the file")
    return found


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__.rsplit("usage: ", 1)[1].strip())
    failed = False
    for arg in sys.argv[1:]:
        path = pathlib.Path(arg)
        found = problems(path)
        for problem in found:
            print(f"{path.name}: {problem}", file=sys.stderr)
        if found:
            failed = True
        else:
            print(f"{path.name}: accepted")
    if failed:
        raise SystemExit("a wheel fails the checks PyPI makes on upload")


if __name__ == "__main__":
    main()
