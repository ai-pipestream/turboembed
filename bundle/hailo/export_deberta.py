"""Export a sealed DeBERTa encoder to fixed-shape ONNX before Hailo compilation.

Run in the GLiNER reference environment:
    python export_deberta.py BUNDLE CALIBRATION.jsonl ENCODER.onnx --seq 32

Calibration lines contain packed "ids" or a "text" field. Export only after comparing the lowered
graph with the upstream encoder on every passage and on boundary masks.
"""
import argparse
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


@torch.no_grad()
def export(bundle, calibration, out, seq, frames=None, *, gather_relative=False, fixed_shifts=False,
           cut_final_feed_forward=False):
    from deberta import FixedEncoder, GatherEncoder

    model, tokenizer = load(bundle)
    if gather_relative and fixed_shifts:
        raise ValueError("gather and fixed-shift encoders are mutually exclusive")
    if gather_relative:
        fixed = GatherEncoder(model, seq, cut_final_feed_forward=cut_final_feed_forward).eval()
    else:
        if cut_final_feed_forward and not fixed_shifts:
            raise ValueError("cutting the final feed-forward stage requires gather or fixed shifts")
        fixed = FixedEncoder(model, seq, fixed_shifts=fixed_shifts,
                             cut_final_feed_forward=cut_final_feed_forward).eval()
    tokenizer.enable_truncation(seq)
    captured = {k: [] for k in ("word_rows", "attn_bias", "token_live", "reference")} if frames else None
    count = 0
    largest = 0.
    with calibration.open(encoding="utf-8") as samples:
        for line in samples:
            if not line.strip():
                continue
            sample = json.loads(line)
            # Native callers may supply the exact packed prompt and document
            # IDs for calibration, including model-specific boundary markers.
            if "ids" in sample:
                ids = sample["ids"]
                if not isinstance(ids, list) or not 1 <= len(ids) <= seq or not all(
                    type(i) is int and 0 <= i < model.config.vocab_size for i in ids
                ):
                    raise ValueError("expected one to seq in-vocabulary token IDs")
            else:
                ids = tokenizer.encode(sample["text"]).ids
            length = len(ids)
            tokens = torch.tensor([ids + [0] * (seq - length)], dtype=torch.long)
            live = torch.arange(seq).unsqueeze(0) < length
            rows = model.embeddings.word_embeddings(tokens)
            masks = [live]
            if not count:
                masks.extend([torch.ones_like(live), torch.zeros_like(live), torch.arange(seq)[None, :] % 2 == 0])
            for i, mask in enumerate(masks):
                bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, model.config.num_attention_heads, seq, seq).contiguous()
                if cut_final_feed_forward:
                    attention = []
                    handle = model.encoder.layer[-1].attention.register_forward_hook(
                        lambda module, args, output: attention.append(output[0]),
                    )
                    try:
                        model(input_ids=tokens, attention_mask=mask.long())
                    finally:
                        handle.remove()
                    reference = attention[0]
                else:
                    reference = model(input_ids=tokens, attention_mask=mask.long()).last_hidden_state
                token_live = mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width).contiguous()
                actual = fixed(rows, bias, token_live)
                torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
                largest = max(largest, (actual - reference).abs().max().item())
                if captured is not None and i == 0:
                    for key, tensor in zip(captured, (rows, bias, token_live, reference)):
                        captured[key].append(tensor.numpy())
            count += 1
    if not count:
        raise ValueError("at least one calibration passage is required")
    print(f"{count} passages plus boundary masks, max absolute hidden-state error {largest:g}")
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
    parser.add_argument("--gather-relative", action="store_true",
                        help="use constant relative-position gathers instead of Fourier projections")
    parser.add_argument("--fixed-shifts", action="store_true",
                        help="use fixed conditional shifts for the S32 relative-position lookup")
    parser.add_argument("--cut-final-feed-forward", action="store_true",
                        help="end after the final attention output and leave the last feed-forward stage on the host")
    args = parser.parse_args()
    export(args.bundle, args.calibration, args.out, args.seq, args.frames, gather_relative=args.gather_relative,
           fixed_shifts=args.fixed_shifts, cut_final_feed_forward=args.cut_final_feed_forward)
