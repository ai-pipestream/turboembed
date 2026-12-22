"""The tensors of a PyTorch checkpoint (pytorch_model.bin) written as a
safetensors file, for a model whose upstream repository ships no
safetensors file. The bundle tool runs it in the reference container,
with no network, on the checkpoint it fetched; the bundle carries the
result and never the checkpoint, which the library does not read.

Every tensor comes out as stored: its dtype, its shape, its values, made
contiguous, under its name. Nothing is renamed, and the only cast is the
one the optional `float32` argument asks for: floating tensors written as
float32, an exact widening of BF16/F16 values, for a checkpoint whose
stored dtype no backend computes in at MODEL precision. Two runs give the
same bytes: the file is deterministic in its tensors.

Tied weights, keys over one storage (a masked-LM decoder over the word
embeddings), are written once per key, each with its own bytes, as the
bundle tool's own writers write them: safetensors refuses tensors that
share memory. A `tied_left_out=<key>` argument leaves that key out
instead, as `turbo-bundle import` leaves out an alias the bundle never
reads. The key must read the same bytes as a key written, and the
settings name the key kept. Nothing else is dropped.

Arguments: the checkpoint, the file to write, the JSON file that says
what ran, optionally `float32`, then any number of `tied_left_out=<key>`.
"""

import json
import sys

import safetensors
import torch
from safetensors.torch import save_file, load_file

LEFT_OUT = "tied_left_out="


def arguments(rest):
    """Whether to cast, and the tied keys to leave out, in order."""
    cast = rest[:1] == ("float32",)
    names = rest[1:] if cast else rest
    left_out = [a[len(LEFT_OUT):] for a in names]
    if any(not a.startswith(LEFT_OUT) or a == LEFT_OUT for a in names) or len(set(left_out)) != len(left_out):
        sys.exit(f"unknown arguments {rest}")
    return cast, left_out


def same_bytes(a, b):
    """Whether two tensors read the same elements of one storage."""
    return (
        a.numel() > 0
        and a.data_ptr() == b.data_ptr()
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
    )


def written(state, cast, left_out):
    """The tensors to write, by name, each over memory of its own, and a
    setting for each tied key left out naming the key kept."""
    settings = []
    kept = sorted(name for name in state if name not in left_out)
    for key in left_out:
        if key not in state:
            sys.exit(f"{LEFT_OUT}{key}: the checkpoint has no tensor {key}")
        twin = next((name for name in kept if same_bytes(state[name], state[key])), None)
        if twin is None:
            sys.exit(f"{LEFT_OUT}{key}: {key} is tied to no tensor written; only a tied alias is left out")
        settings.append(f"tied: {key} left out, {twin} kept")
    out, storages = {}, set()
    for name in kept:
        t = state[name]
        t = (t.float() if cast and t.is_floating_point() else t).contiguous()
        storage = t.untyped_storage().data_ptr()
        if storage in storages:
            # A key tied to one before it: its own copy of the bytes.
            t = t.clone()
        else:
            storages.add(storage)
        out[name] = t
    return out, settings


def main(src, out, produced_by_path, *rest):
    cast, left_out = arguments(rest)
    settings = ["tensors=as stored, contiguous" + (", cast to float32" if cast else ""), "weights_only=True"]
    state = load_file(src, device="cpu") if src.endswith(".safetensors") else torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        sys.exit("the checkpoint is not a flat state dict of tensors")
    tensors, ties = written(state, cast, left_out)
    save_file(tensors, out)
    with open(produced_by_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "tool": "safetensors",
                "tool_version": f"{safetensors.__version__} (torch {torch.__version__})",
                "settings": settings + ties,
            },
            f,
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
