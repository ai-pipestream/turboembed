#!/usr/bin/env python3
"""Builds the turboembed_proto Python wheel from server/proto/*.proto (issue #1297),
or with --client the turboembed client library wheel over it (issue #2443)."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import pathlib
import re
import shutil
import tempfile
import zipfile

from grpc_tools import protoc

PACKAGE_NAME = "turboembed_proto"
DIST_NAME = "turboembed_proto"
# The client library over the stubs (issue #2443): one name for the
# distribution, the import package and the wheel file.
CLIENT_PACKAGE = "turboembed"

_SEMVER_RE = re.compile(
    r"^v?(?P<core>[0-9]+\.[0-9]+\.[0-9]+)"
    r"(?:-(?P<pre_tag>alpha|a|beta|b|rc|pre|dev)[.-]?(?P<pre_num>[0-9]+))?$"
)
_GRPC_GENERATED_RE = re.compile(r"^GRPC_GENERATED_VERSION = '([0-9]+\.[0-9]+\.[0-9]+)'$", re.M)
_PROTOBUF_GENCODE_RE = re.compile(
    r"ValidateProtobufRuntimeVersion\(\s*_runtime_version\.Domain\.PUBLIC,"
    r"\s*([0-9]+),\s*([0-9]+),\s*([0-9]+),"
)
# grpcio 1.85 dropped Python 3.9; the release job smoke-tests on this floor.
REQUIRES_PYTHON = ">=3.10"
# Core metadata 2.4 (PEP 639): the licence as an SPDX expression and each
# licence file by its path under the wheel's .dist-info/licenses/. PyPI
# refuses License-File under an older metadata version, and a License-File
# whose path is not there (check_wheel.py holds both wheels to that).
METADATA_VERSION = "2.4"
# The repository's files each wheel carries, at .dist-info/licenses/<name>.
LICENSE_FILES = ("LICENSE", "NOTICE")
SOURCE_URL = "https://github.com/ai-pipestream/turboembed"
# The stub wheel's project description; the client wheel's is README.md.
STUB_DESCRIPTION = f"""# turboembed-proto

The generated Protobuf and gRPC Python stubs for every turbo-kserve
service (`turbo.*.v1`, the Open Inference Protocol and gRPC health),
built from the protos of the turboembed release of the same version.

```python
import grpc
from turboembed_proto import turbo_analysis_pb2, turbo_analysis_pb2_grpc

with grpc.insecure_channel("localhost:8081") as channel:
    stub = turbo_analysis_pb2_grpc.AnalysisServiceStub(channel)
    caps = stub.Capabilities(turbo_analysis_pb2.CapabilitiesRequest())
```

Most callers want `turboembed`, the typed client library over these
stubs, which requires this package of its own version. Both are
described in clients/python/README.md at {SOURCE_URL}.
"""

_PRE_MAP = {
    "alpha": "a",
    "a": "a",
    "beta": "b",
    "b": "b",
    "rc": "rc",
    "pre": "rc",
    "dev": ".dev",
}


def normalize_pep440_version(raw: str) -> str:
    m = _SEMVER_RE.match(raw.strip())
    if not m:
        raise ValueError(
            f"unsupported version {raw!r}: expected X.Y.Z or X.Y.Z-(alpha|beta|rc|dev).N"
        )
    core = m.group("core")
    pre_tag = m.group("pre_tag")
    if not pre_tag:
        return core
    return f"{core}{_PRE_MAP[pre_tag]}{m.group('pre_num')}"


def rewrite_relative_imports(pkg_dir: pathlib.Path, modules: set[str]) -> None:
    for py_file in sorted(pkg_dir.glob("*_pb2*.py*")):
        lines = py_file.read_text(encoding="utf-8").splitlines(keepends=True)
        out: list[str] = []
        for line in lines:
            replaced = line
            for mod in modules:
                if line.startswith(f"import {mod} as "):
                    replaced = f"from . {line}"
                    break
                if line.startswith(f"from {mod} import "):
                    replaced = f"from .{mod} import {line[len(f'from {mod} import '):]}"
                    break
            out.append(replaced)
        py_file.write_text("".join(out), encoding="utf-8")


def _single_version(found: set[str], what: str) -> str:
    if len(found) != 1:
        raise RuntimeError(f"expected one {what} across the generated stubs, found {sorted(found)}")
    return found.pop()


def generated_runtime_floors(pkg_dir: pathlib.Path) -> list[str]:
    """Requires-Dist lines equal to the versions the generated code checks at import.

    The *_grpc.py modules refuse a grpcio older than GRPC_GENERATED_VERSION,
    and the *_pb2.py modules refuse a protobuf runtime older than their
    gencode version or of another major version.
    """
    grpc_found: set[str] = set()
    for py_file in pkg_dir.glob("*_pb2_grpc.py"):
        grpc_found.update(_GRPC_GENERATED_RE.findall(py_file.read_text(encoding="utf-8")))
    pb_found: set[str] = set()
    for py_file in pkg_dir.glob("*_pb2.py"):
        for major, minor, patch in _PROTOBUF_GENCODE_RE.findall(py_file.read_text(encoding="utf-8")):
            pb_found.add(f"{major}.{minor}.{patch}")
    grpc_floor = _single_version(grpc_found, "GRPC_GENERATED_VERSION")
    pb_floor = _single_version(pb_found, "protobuf gencode version")
    pb_next_major = int(pb_floor.split(".")[0]) + 1
    return [f"grpcio>={grpc_floor}", f"protobuf>={pb_floor},<{pb_next_major}"]


def urlsafe_b64_nopad(digest: bytes) -> str:
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def generate_stubs(proto_dir: pathlib.Path, pkg_dir: pathlib.Path) -> list[str]:
    """Generates the stubs of every proto in `proto_dir` into `pkg_dir`
    and returns the Requires-Dist floors the generated code checks."""
    proto_files = sorted(proto_dir.glob("*.proto"))
    if not proto_files:
        raise RuntimeError(f"no .proto files found in {proto_dir}")
    pkg_dir.mkdir(parents=True, exist_ok=True)
    args = [
        "grpc_tools.protoc",
        f"-I{proto_dir}",
        f"--python_out={pkg_dir}",
        f"--pyi_out={pkg_dir}",
        f"--grpc_python_out={pkg_dir}",
        *[str(p) for p in proto_files],
    ]
    rc = protoc.main(args)
    if rc != 0:
        raise RuntimeError(f"grpc_tools.protoc exited with {rc}")
    pb2_modules = {p.stem for p in pkg_dir.glob("*_pb2.py")}
    rewrite_relative_imports(pkg_dir, pb2_modules)
    return generated_runtime_floors(pkg_dir)


def write_dist_info(
    tmp_path: pathlib.Path,
    dist: str,
    name: str,
    pep_version: str,
    summary: str,
    requires: list[str],
    top_level: str,
    description: str,
) -> pathlib.Path:
    dist_info = tmp_path / f"{dist}-{pep_version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    licenses_dir = dist_info / "licenses"
    licenses_dir.mkdir(parents=True, exist_ok=True)
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    for lic_name in LICENSE_FILES:
        lic_src = repo_root / lic_name
        if not lic_src.is_file():
            raise RuntimeError(f"missing repository {lic_name} at {lic_src}")
        shutil.copyfile(lic_src, licenses_dir / lic_name)

    license_files = "".join(f"License-File: {lic_name}\n" for lic_name in LICENSE_FILES)
    requires_dist = "".join(f"Requires-Dist: {req}\n" for req in requires)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: {METADATA_VERSION}\n"
        f"Name: {name}\n"
        f"Version: {pep_version}\n"
        f"Summary: {summary}\n"
        f"License-Expression: Apache-2.0\n"
        f"{license_files}"
        f"Requires-Python: {REQUIRES_PYTHON}\n"
        f"Project-URL: Source, {SOURCE_URL}\n"
        f"{requires_dist}"
        f"Description-Content-Type: text/markdown\n\n{description}",
        encoding="utf-8",
    )
    (dist_info / "WHEEL").write_text(
        "Wheel-Version: 1.0\n"
        "Generator: turboembed-build-wheel\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n",
        encoding="utf-8",
    )
    (dist_info / "top_level.txt").write_text(f"{top_level}\n", encoding="utf-8")
    return dist_info


def write_wheel(tmp_path: pathlib.Path, dist_info: pathlib.Path, wheel_path: pathlib.Path) -> None:
    """Zips the tree at `tmp_path` into `wheel_path` with its RECORD."""
    records: list[tuple[str, str, str]] = []
    all_files = sorted(
        p for p in tmp_path.rglob("*") if p.is_file() and p.name != "RECORD"
    )
    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in all_files:
            rel = file_path.relative_to(tmp_path).as_posix()
            data = file_path.read_bytes()
            digest = urlsafe_b64_nopad(hashlib.sha256(data).digest())
            records.append((rel, f"sha256={digest}", str(len(data))))
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)

        record_rel = f"{dist_info.name}/RECORD"
        records.append((record_rel, "", ""))
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerows(records)
        info = zipfile.ZipInfo(record_rel, date_time=(2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        zf.writestr(info, buf.getvalue().encode("utf-8"))


def build_wheel(proto_dir: pathlib.Path, out_dir: pathlib.Path, version: str) -> pathlib.Path:
    pep_version = normalize_pep440_version(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / f"{DIST_NAME}-{pep_version}-py3-none-any.whl"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        pkg_dir = tmp_path / PACKAGE_NAME
        floors = generate_stubs(proto_dir, pkg_dir)

        init_lines = [
            '"""Generated Protobuf and gRPC Python stubs for turboembed (v1)."""\n',
            f'__version__ = "{pep_version}"\n',
        ]
        (pkg_dir / "__init__.py").write_text("".join(init_lines), encoding="utf-8")

        dist_info = write_dist_info(
            tmp_path,
            DIST_NAME,
            "turboembed-proto",
            pep_version,
            "Generated Protobuf and gRPC Python client stubs for turboembed.",
            floors,
            PACKAGE_NAME,
            STUB_DESCRIPTION,
        )
        write_wheel(tmp_path, dist_info, wheel_path)

    return wheel_path


def client_sources(src_dir: pathlib.Path) -> list[pathlib.Path]:
    """The client package's committed files: its modules and py.typed.
    `_version.py` is written into the wheel, never taken from the tree."""
    files = sorted(
        p for p in src_dir.iterdir()
        if p.is_file() and (p.suffix == ".py" or p.name == "py.typed") and p.name != "_version.py"
    )
    if not any(p.name == "__init__.py" for p in files):
        raise RuntimeError(f"no {CLIENT_PACKAGE} package at {src_dir}")
    return files


def build_client_wheel(proto_dir: pathlib.Path, out_dir: pathlib.Path, version: str) -> pathlib.Path:
    """The `turboembed` client library wheel (#2443): the package in
    clients/python/turboembed, requiring the stub wheel of the same
    version and the gRPC and protobuf floors that stub wheel declares."""
    pep_version = normalize_pep440_version(version)
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel_path = out_dir / f"{CLIENT_PACKAGE}-{pep_version}-py3-none-any.whl"
    here = pathlib.Path(__file__).resolve().parent

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        floors = generate_stubs(proto_dir, tmp_path / "stubs")
        shutil.rmtree(tmp_path / "stubs")

        pkg_dir = tmp_path / CLIENT_PACKAGE
        pkg_dir.mkdir()
        for src in client_sources(here / CLIENT_PACKAGE):
            shutil.copyfile(src, pkg_dir / src.name)
        (pkg_dir / "_version.py").write_text(f'__version__ = "{pep_version}"\n', encoding="utf-8")

        dist_info = write_dist_info(
            tmp_path,
            CLIENT_PACKAGE,
            CLIENT_PACKAGE,
            pep_version,
            "Python client library for turbo-kserve over its gRPC API.",
            [f"turboembed-proto=={pep_version}", *floors],
            CLIENT_PACKAGE,
            (here / "README.md").read_text(encoding="utf-8"),
        )
        write_wheel(tmp_path, dist_info, wheel_path)

    return wheel_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proto-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--version", type=str, default="0.1.0")
    parser.add_argument(
        "--client",
        action="store_true",
        help="build the turboembed client library wheel instead of the stub wheel",
    )
    args = parser.parse_args()
    build = build_client_wheel if args.client else build_wheel
    whl = build(args.proto_dir.resolve(), args.out_dir.resolve(), args.version)
    print(whl)


if __name__ == "__main__":
    main()
