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

A sharded checkpoint is read through its index (`*.index.json`): each
shard its `weight_map` names, a torch.save file or a safetensors file next
to the index, holds exactly the keys the map gives it, and the tensors of
every shard are written as one checkpoint's. A key named twice, a shard
path outside the index's directory, a shard with a key the map does not
give it or without one it does, and a `metadata.total_size` that is
neither the bytes of the storages, each once, nor of every tensor are
refused.

Tied weights, keys over one storage (a masked-LM decoder over the word
embeddings), are written once per key, each with its own bytes, as the
bundle tool's own writers write them: safetensors refuses tensors that
share memory. A `tied_left_out=<key>` argument leaves that key out
instead, as `turbo-bundle import` leaves out an alias the bundle never
reads. The key must read the same bytes as a key written, and the
settings name the key kept. Nothing else is dropped.

Arguments: the checkpoint or its index, the file to write, the JSON file
that says what ran, optionally `float32`, then any number of
`tied_left_out=<key>`.
"""

import json
import os
import string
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
    """Whether two tensors read the same elements of one storage in the
    same order: the same address, dtype and shape, and the same stride
    along every dimension longer than one. A dimension of one element steps
    nowhere, so its stride is no part of the tensor (torch's own
    contiguity check skips it too), and torch::ties, which reads only
    tensors laid out row-major, groups by the same rule."""
    return (
        a.numel() > 0
        and a.data_ptr() == b.data_ptr()
        and a.dtype == b.dtype
        and a.shape == b.shape
        and all(n == 1 or s == t for n, s, t in zip(a.shape, a.stride(), b.stride()))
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


def one_file(path):
    """The tensors of one checkpoint file, by name."""
    if path.endswith(".safetensors"):
        state = load_file(path, device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        sys.exit(f"{path}: the checkpoint is not a flat state dict of tensors")
    return state


def nbytes(t):
    """The bytes a tensor reads."""
    return t.numel() * t.element_size()


def unique_keys(pairs):
    """A JSON object that names no key twice."""
    out = {}
    for key, value in pairs:
        if key in out:
            sys.exit(f"the index names {key!r} twice")
        out[key] = value
    return out


def inside(path):
    """Whether `path` is a relative path inside the index's directory: no
    root, no backslash, no empty, `.` or `..` component, no drive."""
    drive = lambda p: len(p) >= 2 and p[0] in string.ascii_letters and p[1] == ":"
    return (
        path != ""
        and not path.startswith("/")
        and "\\" not in path
        and not any(p in ("", ".", "..") or drive(p) for p in path.split("/"))
    )


def merged(index_path):
    """The tensors of every shard a sharded checkpoint's index names, by
    name, and the number of shards."""
    with open(index_path, encoding="utf-8") as f:
        index = json.load(f, object_pairs_hook=unique_keys)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(v, str) for v in weight_map.values()):
        sys.exit(f"{index_path}: weight_map is not a map of tensor names to shard files")
    metadata = index.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        sys.exit(f"{index_path}: metadata is not an object")
    total = (metadata or {}).get("total_size")
    if total is not None and (isinstance(total, bool) or not isinstance(total, int) or total < 0):
        sys.exit(f"{index_path}: metadata total_size {total!r} is not a byte count")
    by_shard = {}
    for name, shard in weight_map.items():
        if not inside(shard):
            sys.exit(f"{index_path}: {name}: {shard!r} is not a relative path inside the directory")
        by_shard.setdefault(shard, set()).add(name)
    paths = {shard: os.path.join(os.path.dirname(index_path), shard) for shard in sorted(by_shard)}
    for shard, path in paths.items():
        if not os.path.isfile(path):
            sys.exit(f"{index_path}: shard {shard} is not a file next to the index")
    # Every shard stays loaded until the file is written: a tie inside a
    # shard keeps its one storage.
    state, stored = {}, 0
    for shard, path in paths.items():
        tensors = one_file(path)
        # A torch.save storage counts once at its full size, however many
        # keys read it or however little of it one reads; a safetensors
        # file shares no bytes.
        if path.endswith(".safetensors"):
            stored += sum(nbytes(t) for t in tensors.values())
        else:
            storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors.values()}
            stored += sum(storages.values())
        unmapped = sorted(set(tensors) - by_shard[shard])
        if unmapped:
            sys.exit(f"{shard}: tensors not in the sharded index: {unmapped}")
        missing = sorted(by_shard[shard] - set(tensors))
        if missing:
            sys.exit(f"{shard}: tensors the sharded index names are missing: {missing}")
        state.update(tensors)
    if total is not None:
        # huggingface_hub and transformers count each storage once; older
        # writers counted every tensor's own bytes.
        every = sum(nbytes(t) for t in state.values())
        if total not in (stored, every):
            own = "" if stored == every else f" ({every} counting every tensor's own)"
            sys.exit(f"{index_path}: metadata total_size {total} does not match merged tensor bytes {stored}{own}")
    return state, len(by_shard)


def main(src, out, produced_by_path, *rest):
    cast, left_out = arguments(rest)
    settings = ["tensors=as stored, contiguous" + (", cast to float32" if cast else ""), "weights_only=True"]
    if src.endswith(".index.json"):
        state, shards = merged(src)
        settings.append(f"shards={shards}, merged as the index maps them")
    else:
        state = one_file(src)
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
