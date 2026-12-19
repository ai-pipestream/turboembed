"""Capture verified encoder states on a Hailo device for GLiNER calibration.

rows.npy is float32 [frames, seq, hidden] in packed GLiNER token order.
mask.npy is [frames, seq], with one for each live token and zero for padding.
"""
import argparse
import json
from pathlib import Path
import os
import shutil
import tempfile
from threading import Event

import numpy as np

from gliner_calibration_binding import capture_receipt, captured_hef, digest, ordered_digest


def run_frame(configured, bindings, output):
    # HailoRT 4 can return from run() after an unsuccessful callback. Surface
    # its exception before reading the buffer even if a previous frame ran.
    completed = Event()
    errors = []

    def done(completion_info):
        errors.append(completion_info.exception)
        completed.set()

    output.fill(np.nan)
    configured.wait_for_async_ready(30_000)
    job = configured.run_async([bindings], callback=done)
    job.wait(30_000)
    if not completed.wait(30):
        raise TimeoutError("Hailo completion callback timed out")
    if errors[0] is not None:
        raise errors[0]
    if not np.isfinite(output).all():
        raise ValueError("incomplete or nonfinite Hailo output")


def capture(hef, rows, mask, destination):
    from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice

    if rows.ndim != 3 or mask.shape != rows.shape[:2] or rows.dtype != np.float32 or not len(rows):
        raise ValueError("expected float32 rows [frames, seq, hidden] and mask [frames, seq]")
    receipt = capture_receipt(destination)
    for path in (destination, receipt):
        if path.exists():
            raise FileExistsError(path)
    count, seq, hidden = rows.shape
    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp, VDevice(params) as device:
        snapshot = Path(tmp) / "encoder.hef"
        shutil.copyfile(hef, snapshot)
        hef_sha256 = digest(snapshot)
        model = device.create_infer_model(str(snapshot))
        names = {n.rsplit("/", 1)[-1]: n for n in model.input_names}
        if set(names) != {"input_layer1", "input_layer2", "input_layer3"} or len(model.output_names) != 1:
            raise ValueError("expected a three-input DeBERTa encoder HEF")
        for n in model.input_names:
            model.input(n).set_format_type(FormatType.FLOAT32)
        out_name, = model.output_names
        model.output(out_name).set_format_type(FormatType.FLOAT32)
        buffers = {n: np.empty(model.input(n).shape, np.float32) for n in model.input_names}
        words, bias, flags = [buffers[names[f"input_layer{i}"]] for i in (1, 2, 3)]
        out = np.empty(model.output(out_name).shape, np.float32)
        if words.shape != (1, seq, hidden) or out.shape != words.shape or bias.shape[:2] != (1, seq):
            raise ValueError("HEF word, bias or output layout differs from calibration data")
        if bias.shape[-1] % seq or flags.shape != (1, seq, max(hidden, bias.shape[-1])):
            raise ValueError("unexpected DeBERTa attention or query-mask width")
        file = Path(tmp) / "states.npy"
        states = np.lib.format.open_memmap(file, "w+", np.float32, rows.shape)
        with model.configure() as configured:
            bindings = configured.create_bindings(input_buffers=buffers, output_buffers={out_name: out})
            configured.activate()
            try:
                for i in range(count):
                    live = mask[i]
                    if not np.isin(live, [0, 1]).all() or not live.any() or not np.isfinite(rows[i]).all():
                        raise ValueError(f"invalid calibration frame {i}")
                    words[0] = rows[i]
                    bias.reshape(seq, -1, seq)[:] = np.where(live, 0., -100.)
                    flags[0] = live[:, None]
                    run_frame(configured, bindings, out)
                    states[i] = out[0]
                    run_frame(configured, bindings, out)
                    if not np.array_equal(states[i], out[0]):
                        raise ValueError(f"Hailo output changed on repeated frame {i}")
            finally:
                configured.deactivate()
        states.flush()
        del states
        metadata = Path(tmp) / "receipt.json"
        metadata.write_text(json.dumps({"hef_sha256": hef_sha256, "states_sha256": digest(file)}))
        os.link(metadata, receipt)
        try:
            os.link(file, destination)
        except OSError:
            receipt.unlink()
            raise


def capture_pair(prefix, suffix, rows, mask, destination):
    """Execute both HEFs with verified replays and preserve the intermediate digest."""
    receipt = capture_receipt(destination)
    for path in (destination, receipt):
        if path.exists():
            raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        mid, end = (Path(stage) / name for name in ("mid.npy", "end.npy"))
        capture(prefix, rows, mask, mid)
        capture(suffix, np.load(mid, mmap_mode="r", allow_pickle=False), mask, end)
        parts = [captured_hef(mid), captured_hef(end)]
        meta = {"component_hef_sha256": parts, "hef_sha256": ordered_digest(parts),
                "intermediate_states_sha256": digest(mid), "states_sha256": digest(end)}
        record = Path(stage) / "pair.json"
        record.write_text(json.dumps(meta))
        os.link(record, receipt)
        try:
            os.link(end, destination)
        except OSError:
            receipt.unlink()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hef", "rows", "mask", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--suffix", type=Path, help="run the remaining six Hailo-8 blocks on the first HEF's states")
    args = parser.parse_args()
    rows = np.load(args.rows, mmap_mode="r", allow_pickle=False)
    mask = np.load(args.mask, mmap_mode="r", allow_pickle=False)
    if args.suffix:
        capture_pair(args.hef, args.suffix, rows, mask, args.output)
    else:
        capture(args.hef, rows, mask, args.output)
