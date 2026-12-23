"""Count the frames a machine encodes each second on its CPU, GPU and NPU, alone and together.

python -m bundle.reference.deberta_together OUTPUT [--seconds 10]
    [--cpu EXPORT SHA256] [--cpu-hint {latency,throughput}] [--cpu-threads N]
    [--gpu EXPORT SHA256] [--gpu-precision {f32,f16}]
    [--npu EXPORT SHA256] [--npu-compiler {plugin,driver}] [--npu-turbo]

Each device named gets a lane: an export of the chain in docs/npu.md with the
SHA-256 of its `cpu.json`, compiled for that device alone. A lane first has
to keep the export's sealed cases inside the row limits of `deberta_rows`,
or the run stops there: a device is not counted for frames it gets wrong.
The NPU lane is compiled and checked as `deberta_device` does it.

Then every lane encodes the longest sealed frame as fast as it can for
`--seconds`, first each lane alone and then all of them at once, after two
seconds that are not counted. A lane with the CPU's throughput hint runs as
many requests side by side as OpenVINO asks for, any other lane one. Every
sixteenth result of each request is held to the limits again, so frames
that go wrong only under load fail the run too.

OUTPUT is the report: each lane's rows and its frames each second alone and
together, and the totals. The devices share one power budget and one memory
bus, so the total together is a measurement and not the sum of the lanes.
"""
import argparse
import json
from pathlib import Path
import platform
import re
import threading
import time

import numpy as np
import openvino as ov

from .deberta_device import F32, measure, on_npu
from .deberta_probe import read_export, timed
from .deberta_rows import differences, failed_cpu_limits

LEAD_IN = 2.0
CHECK_EVERY = 16


def lane(core, kind, root, cpu_sha256, options, record):
    """The export under `root` compiled for one device, its sealed cases checked there."""
    source = {}
    graph, cases = read_export(core, root, cpu_sha256, source)
    record.update(cpu_sha256=cpu_sha256.lower(), xml_sha256=source["xml_sha256"], bin_sha256=source["bin_sha256"])
    if kind == "npu":
        model = on_npu(core, graph, options["compiler"], record, options["turbo"])
    else:
        config = {"INFERENCE_PRECISION_HINT": options["precision"]} if kind == "gpu" else dict(F32)
        if kind == "cpu":
            config["PERFORMANCE_HINT"] = options["hint"].upper()
            if options["threads"]:
                config["INFERENCE_NUM_THREADS"] = options["threads"]
        record["config"] = {key: str(value) for key, value in config.items()}
        model, record["compile_ms"] = timed(lambda: core.compile_model(graph, kind.upper(), config))
        devices = model.get_property("EXECUTION_DEVICES")
        devices = record["devices"] = [devices] if isinstance(devices, str) else list(devices)
        if len(devices) != 1 or not re.fullmatch(kind.upper() + r"(?:\.[0-9]+)?", devices[0]):
            raise ValueError(f"unexpected execution devices {devices}")
    measure(model, cases, record)
    if record["outside"]:
        raise ValueError(f"the {kind} lane has {len(record['outside'])} of {len(cases)} cases outside the limits")
    side_by_side = kind == "cpu" and options["hint"] == "throughput"
    record["requests"] = int(model.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")) if side_by_side else 1
    inputs, expected = max(cases, key=lambda case: len(case[1]))
    return model, inputs, expected


def _worker(model, inputs, expected, stop, counts, slot, faults):
    request = model.create_infer_request()
    done = 0
    try:
        while not stop.is_set():
            request.infer(inputs)
            if done % CHECK_EVERY == 0:
                row = differences(expected, np.asarray(request.get_output_tensor(0).data)[0, :len(expected)])
                if failed_cpu_limits(row):
                    raise ValueError(f"a frame left the limits under load: {row}")
            done += 1
            counts[slot] = done
    except Exception as error:
        # Reported with its lanes by `race`, which then fails the run.
        faults.append(str(error))
        stop.set()


def race(lanes, names, seconds):
    """Frames each second for each named lane while all of them run at once."""
    slots = [name for name in names for _ in range(lanes[name]["requests"])]
    stop, counts, faults = threading.Event(), [0] * len(slots), []
    threads = [threading.Thread(target=_worker, args=(*lanes[name]["run"], stop, counts, slot, faults))
               for slot, name in enumerate(slots)]
    for thread in threads:
        thread.start()
    stop.wait(LEAD_IN)
    before, start = list(counts), time.perf_counter()
    stop.wait(seconds)
    after, took = list(counts), time.perf_counter() - start
    stop.set()
    for thread in threads:
        thread.join()
    if faults:
        raise ValueError(f"{'+'.join(names)}: {faults[0]}")
    rates = {name: sum(b - a for a, b, owner in zip(before, after, slots) if owner == name) / took for name in names}
    if not all(rates.values()):
        raise ValueError(f"{'+'.join(names)}: a lane finished no frame")
    return {"seconds": took, "per_second": rates, "total_per_second": sum(rates.values())}


def run(core, chosen, seconds, report):
    lanes = {}
    for kind, (root, cpu_sha256, options) in chosen.items():
        report["stage"] = f"{kind} lane"
        record = report["lanes"][kind] = {}
        lanes[kind] = {"run": lane(core, kind, root, cpu_sha256, options, record), "requests": record["requests"]}
    report["stage"] = "alone"
    report["alone"] = {kind: race(lanes, [kind], seconds)["per_second"][kind] for kind in lanes}
    if len(lanes) > 1:
        report["stage"] = "together"
        report["together"] = race(lanes, list(lanes), seconds)
    report.update(stage="complete", status="measured")


def together(output, chosen, seconds=10.0):
    if not chosen:
        raise ValueError("expected at least one lane")
    report = {"stage": "verify", "os": platform.system(), "openvino": ov.get_version(), "lanes": {}}
    with output.open("x", encoding="utf-8") as stream:
        try:
            run(ov.Core(), chosen, seconds, report)
        except Exception as error:
            report.update(status="failed", error=str(error))
            raise
        finally:
            json.dump(report, stream, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=10.0)
    for name in ("cpu", "gpu", "npu"):
        parser.add_argument("--" + name, nargs=2, metavar=("EXPORT", "SHA256"))
    parser.add_argument("--cpu-hint", choices=["latency", "throughput"], default="latency")
    parser.add_argument("--cpu-threads", type=int, default=0)
    parser.add_argument("--gpu-precision", choices=["f32", "f16"], default="f32")
    parser.add_argument("--npu-compiler", choices=["plugin", "driver"], default="plugin")
    parser.add_argument("--npu-turbo", action="store_true")
    args = parser.parse_args()
    settings = {"cpu": {"hint": args.cpu_hint, "threads": args.cpu_threads}, "gpu": {"precision": args.gpu_precision},
                "npu": {"compiler": args.npu_compiler, "turbo": args.npu_turbo}}
    lanes_chosen = {name: (Path(getattr(args, name)[0]), getattr(args, name)[1], settings[name])
                    for name in ("cpu", "gpu", "npu") if getattr(args, name)}
    try:
        together(args.output, lanes_chosen, args.seconds)
    finally:
        if args.output.exists():
            written = json.loads(args.output.read_bytes())
            for name, record in written["lanes"].items():
                print(name, {key: record.get(key) for key in ("devices", "compiler", "requests", "inside", "outside",
                                                               "max_abs", "min_cosine", "p50_ms", "p95_ms")})
            print(json.dumps({key: value for key, value in written.items() if key != "lanes"}, indent=2))
