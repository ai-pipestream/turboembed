"""Exercise the extracted release server with the quick start's Potion bundle,
and check that its build info names the source commit."""

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

import grpc
from turboembed_proto import open_inference_grpc_pb2 as kserve
from turboembed_proto import open_inference_grpc_pb2_grpc, turbo_analysis_pb2_grpc

from quickstart_smoke import run_progressive


MODEL = "potion-base-8M"
BUILD_INFO = "turbo_kserve_build_info"


def serving_endpoints(process, log):
    """The gRPC and metrics addresses, once the server is ready."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"archive server exited during startup (code {process.returncode})")
        output = log.read_text(encoding="utf-8", errors="replace")
        address = re.search(r"^turbo-kserve: listening on (127\.0\.0\.1:[1-9][0-9]*)$", output, re.M)
        metrics = re.search(r"^turbo-kserve: metrics on (127\.0\.0\.1:[1-9][0-9]*)$", output, re.M)
        if address and metrics and "turbo-kserve: ready" in output.splitlines():
            return address[1], metrics[1]
        time.sleep(0.1)
    raise TimeoutError("archive server did not become ready within 60 seconds")


def check_build_info(metrics, commit):
    """Exactly one build-info sample, naming `commit`, as
    scripts/check-kserve-build-info.sh requires on Linux and macOS."""
    no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with no_proxy.open(f"http://{metrics}/metrics", timeout=10) as response:
        text = response.read().decode("utf-8")
    samples = [line for line in text.splitlines() if re.match(BUILD_INFO + r"[{ ]", line)]
    expected = re.compile(BUILD_INFO + r'\{version="[^"]+",commit="' + commit + r'"\} 1')
    if len(samples) != 1 or not expected.fullmatch(samples[0]):
        raise AssertionError(f"expected exactly one build-info sample for {commit}, got {samples}")
    print("build info:", samples[0])


def exercise(address):
    with grpc.insecure_channel(address) as channel:
        client = open_inference_grpc_pb2_grpc.GRPCInferenceServiceStub(channel)
        assert client.ModelReady(kserve.ModelReadyRequest(name=MODEL), timeout=10).ready
        request = kserve.ModelInferRequest(model_name=MODEL)
        tensor = request.inputs.add(name="texts", datatype="BYTES", shape=[2])
        tensor.contents.bytes_contents.extend([b"hello", b"world"])
        response = client.ModelInfer(request, timeout=30)
        output, = response.outputs
        raw, = response.raw_output_contents
        assert response.model_name == MODEL and output.name == "vectors"
        assert output.datatype == "FP32" and list(output.shape) == [2, 256]
        values = struct.unpack("<512f", raw)
        assert all(math.isfinite(value) for value in values)
        assert any(values[:256]) and any(values[256:]), "ModelInfer returned an all-zero vector"
        print("ModelInfer returned two finite, nonzero FP32 vectors of 256 values")
        run_progressive(turbo_analysis_pb2_grpc.AnalysisServiceStub(channel), MODEL)


def main(package, bundle, commit):
    if not __debug__:
        raise RuntimeError("archive checks require Python assertions")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"expected a 40-character checkout SHA, got {commit!r}")
    server = (package / "bin" / ("turbo-kserve.exe" if os.name == "nt" else "turbo-kserve")).resolve(strict=True)
    model = f"bundle={bundle.resolve(strict=True)},device=cpu,sessions=1"
    with tempfile.TemporaryDirectory() as work:
        log = Path(work) / "server.log"
        with log.open("wb") as stream:
            process = subprocess.Popen([server, "--listen", "127.0.0.1:0", "--metrics-listen", "127.0.0.1:0",
                                        "--model", model],
                                       cwd=work, stdout=stream, stderr=subprocess.STDOUT)
            try:
                address, metrics = serving_endpoints(process, log)
                subprocess.run([server, "health", "--addr", address, "--service", MODEL],
                               cwd=work, check=True, timeout=10)
                exercise(address)
                check_build_info(metrics, commit)
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                print(log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
