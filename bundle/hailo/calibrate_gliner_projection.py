"""Fit a GLiNER head to a particular HEF using paired device/CPU encoder outputs.

The inputs are [frames, tokens, hidden] .npy arrays from the same packed
examples. The positions JSON is [words, prompts], each a list of per-frame
token indices. Supply only training frames. Select hyperparameters and check
span agreement on separate text before installing the output head.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load, save_file

from gliner_calibration_binding import captured_hef


def calibrate(args):
    hef_sha256 = captured_hef(args.chip)
    chip, teacher = [np.load(p, mmap_mode="r", allow_pickle=False) for p in (args.chip, args.teacher)]
    if chip.shape != teacher.shape or chip.ndim != 3:
        raise ValueError("expected equal [frames, tokens, hidden] encoder outputs")
    words, prompts = json.loads(args.positions.read_text())
    if any(len(group) != len(chip) for group in (words, prompts)):
        raise ValueError("expected word and prompt positions for each frame")
    if not 0 < args.train_frames <= len(chip):
        raise ValueError("invalid training frame count")
    if not all(np.isfinite(v) and v > 0 for v in (args.ridge, args.prompt_weight)):
        raise ValueError("ridge and prompt weight must be positive finite numbers")
    base = args.heads.read_bytes()
    heads_sha256 = hashlib.sha256(base).hexdigest()
    heads = load(base)
    del base
    wk, bk = ("token_rep_layer.projection." + k for k in ("weight", "bias"))
    weight = heads[wk].double()
    hidden = chip.shape[-1]
    if weight.shape[1] != hidden:
        raise ValueError("encoder and projection widths differ")
    # Fit a correction to the existing affine map. Accumulate normal equations
    # by frame so that storing the training corpus does not set the RAM cost.
    gram = torch.eye(hidden + 1, dtype=torch.float64) * args.ridge
    cross = torch.zeros(hidden + 1, len(weight), dtype=torch.float64)
    for i in range(args.train_frames):
        if np.ptp(chip[i]) == 0:
            raise ValueError(f"constant device output at frame {i}")
        for indices, scale in ((words[i], 1.), (prompts[i], args.prompt_weight)):
            if not indices or any(type(k) is not int or not 0 <= k < chip.shape[1] for k in indices):
                raise ValueError(f"missing or invalid live positions in frame {i}")
            x = torch.from_numpy(chip[i, indices]).double()
            y = (torch.from_numpy(teacher[i, indices]).double() - x) @ weight.T
            if not (x.isfinite().all() and y.isfinite().all()):
                raise ValueError(f"nonfinite calibration data at frame {i}")
            x = torch.cat([x, torch.ones_like(x[:, :1])], dim=1)
            gram.addmm_(x.T, x, alpha=scale)
            cross.addmm_(x.T, y, alpha=scale)
    delta = torch.linalg.solve(gram, cross)
    heads[wk] = (weight + delta[:-1].T).to(heads[wk]).contiguous()
    heads[bk] = (heads[bk].double() + delta[-1]).to(heads[bk]).contiguous()
    if not (heads[wk].isfinite().all() and heads[bk].isfinite().all()):
        raise ValueError("nonfinite calibrated parameters")
    save_file(heads, str(args.output), metadata={"hef_sha256": hef_sha256, "source_heads_sha256": heads_sha256})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("heads", "chip", "teacher", "positions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--train-frames", type=int, required=True)
    parser.add_argument("--ridge", type=float, required=True)
    parser.add_argument("--prompt-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    calibrate(args)
