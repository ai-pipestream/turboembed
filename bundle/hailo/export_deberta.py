"""Export a sealed DeBERTa encoder to fixed-shape ONNX before Hailo compilation.

Run in the GLiNER reference environment:
    python export_deberta.py BUNDLE CALIBRATION.jsonl ENCODER.onnx --seq 32

Calibration lines contain packed "ids" or a "text" field. Export only after comparing the lowered
graph with the upstream encoder on every passage and on boundary masks. The upstream encoder runs at
64 bits: with scores in the thousands, as in the last block of GLiNER multilingual v2.1, it rounds
more at 32 bits than the lowered graph does.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import DebertaV2Config, DebertaV2Model


def verified(bundle, manifest, name):
    root = bundle.resolve()
    file = (root / name).resolve()
    if not file.is_relative_to(root):
        raise ValueError("bundle file outside root")
    entry = next(f for f in manifest["files"] if f["path"] == name)
    with file.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"bad bundle digest for {name}")
    return file


def load_encoder(bundle, manifest):
    arch = manifest["architecture"]
    if (arch["family"] != "FAMILY_DEBERTA_V2" or arch["position_embedding"] != "POSITION_RELATIVE"
            or arch["activation"] != "ACTIVATION_GELU_ERF" or arch["token_types"] != 0):
        raise ValueError("expected a relative-position DeBERTa-v2 GLiNER encoder")
    cfg = DebertaV2Config(
        vocab_size=arch["vocab_size"], hidden_size=arch["hidden"], num_hidden_layers=arch["layers"],
        num_attention_heads=arch["heads"], intermediate_size=arch["intermediate"],
        max_position_embeddings=arch["max_positions"], layer_norm_eps=arch["layer_norm_eps"],
        position_buckets=arch["relative"]["position_buckets"],
        max_relative_positions=arch["relative"]["max_relative_positions"],
        relative_attention=True, pos_att_type=["p2c", "c2p"], share_att_key=True, norm_rel_ebd="layer_norm",
        position_biased_input=False, type_vocab_size=0,
    )
    (artifact,) = [a for a in manifest["artifacts"] if a["format"] == "FORMAT_SAFETENSORS"]
    (name,) = artifact["files"]
    model = DebertaV2Model(cfg).eval()
    model.load_state_dict(load_file(verified(bundle, manifest, name)), strict=True)
    return model


def load(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    model = load_encoder(bundle, manifest)
    tokenizer = Tokenizer.from_file(str(verified(bundle, manifest, manifest["tokenizer"]["file"])))
    return model, tokenizer


# How far a token's state may be from the upstream encoder's, as a share of its
# length. A few channels of a state are a hundred times louder than most, and
# the others carry their rounding, so no single value decides.
STATE_TOLERANCE = 1e-4


def packed(line, tokenizer, seq, vocab):
    """The token IDs of a calibration line."""
    sample = json.loads(line)
    # Native callers may supply the exact packed prompt and document
    # IDs for calibration, including model-specific boundary markers.
    if "ids" not in sample:
        return tokenizer.encode(sample["text"]).ids
    ids = sample["ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= seq or not all(type(i) is int and 0 <= i < vocab for i in ids):
        raise ValueError("expected one to seq in-vocabulary token IDs")
    return ids


@torch.no_grad()
def export(bundle, calibration, out, seq, frames=None, *, fixed_shifts=False, condition_block12=None):
    from deberta import FixedEncoder

    model, tokenizer = load(bundle)
    fixed = FixedEncoder(model, seq, fixed_shifts=fixed_shifts).eval()
    upstream = copy.deepcopy(model).double()
    tokenizer.enable_truncation(seq)

    def inputs(tokens, mask):
        rows = model.embeddings.word_embeddings(tokens)
        bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, model.config.num_attention_heads, seq, seq).contiguous()
        return rows, bias, mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width).contiguous()

    with calibration.open(encoding="utf-8") as samples:
        passages = [packed(line, tokenizer, seq, model.config.vocab_size) for line in samples if line.strip()]
    if not passages:
        raise ValueError("at least one calibration passage is required")
    passages = [(torch.tensor([ids + [0] * (seq - len(ids))]), torch.arange(seq).unsqueeze(0) < len(ids)) for ids in passages]
    if condition_block12:
        if not fixed_shifts or condition_block12 not in ("center", "balance"):
            raise ValueError("block 12 conditioning requires fixed shifts and center or balance")
        states = None
        if condition_block12 == "balance":
            # Fit only on unmodified calibration passages. Boundary masks
            # remain independent checks against the original checkpoint.
            hidden = [model(input_ids=tokens, attention_mask=live.long(), output_hidden_states=True)
                      .hidden_states[11] for tokens, live in passages]
            states = torch.cat(hidden)
        fixed.layers[11] = fixed.layers[11].conditioned(fixed.layers[10].feed_forward.LayerNorm, states)
    # The multilingual trial also keeps its original FP32 component check.
    # Only condition the standard export, whose projections share the model's weights.
    multilingual = len(fixed.layers) == 12 and seq == 32 and model.config.hidden_size == 768
    if not multilingual:
        for block, (before, after) in enumerate(fixed.ready_scores(inputs(*passage) for passage in passages)):
            if after < before:
                print(f"block {block}: keys centred, best attention scores span {after:.1f} and not {before:.1f}")

    captured = {k: [] for k in ("word_rows", "attn_bias", "token_live", "reference")} if frames else None
    largest = 0.
    for i, (tokens, live) in enumerate(passages):
        masks = [live] if i else [live, torch.ones_like(live), torch.zeros_like(live), torch.arange(seq)[None, :] % 2 == 0]
        for mask in masks:
            feed = inputs(tokens, mask)
            reference = upstream(input_ids=tokens, attention_mask=mask.long()).last_hidden_state
            actual = fixed(*feed)
            if multilingual:
                original = model(input_ids=tokens, attention_mask=mask.long()).last_hidden_state
                torch.testing.assert_close(actual, original, rtol=1e-4, atol=1e-4)
            error = ((actual - reference).norm(dim=-1) / reference.norm(dim=-1).clamp(min=1e-30)).max().item()
            if not error <= STATE_TOLERANCE:
                raise ValueError(f"passage {i}: a token's state is {error:.2g} of its length away from the upstream encoder's")
            largest = max(largest, error)
            if captured is not None and mask is live:
                for key, tensor in zip(captured, (*feed, original if multilingual else reference.float())):
                    captured[key].append(tensor.numpy())
    print(f"{len(passages)} passages plus boundary masks, largest error of a token's state {largest:.2g} of its length")
    rows, bias, token_live = inputs(*passages[-1])
    torch.onnx.export(fixed, (rows, bias, token_live), str(out), input_names=["word_rows", "attn_bias", "token_live"],
                      output_names=["hidden_states"], opset_version=17, dynamo=False)
    if captured is not None:
        np.savez_compressed(frames, **{key: np.concatenate(rows) for key, rows in captured.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--frames", type=Path, help="write compiler calibration inputs and reference states (.npz)")
    parser.add_argument("--fixed-shifts", action="store_true",
                        help="experimental multilingual S32 relative scores with fixed shifts")
    parser.add_argument("--condition-block12", choices=("center", "balance"),
                        help="experimental block 12 key and relative score conditioning with --fixed-shifts")
    args = parser.parse_args()
    export(args.bundle, args.calibration, args.out, args.seq, args.frames, fixed_shifts=args.fixed_shifts,
           condition_block12=args.condition_block12)
