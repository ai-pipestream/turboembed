"""Write an experimental S32 multilingual graph and double-precision reference frames.

This records component failures of the production FP32 gate. It does not
bypass that gate in export_deberta.py or qualify a package for selection.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from deberta import FixedEncoder
from deberta_segments import record_export
from export_deberta import load


@torch.no_grad()
def export(bundle, calibration, directory):
    model, _ = load(bundle)
    if (model.config.num_hidden_layers, model.config.hidden_size, model.config.num_attention_heads) != (12, 768, 12):
        raise ValueError("expected the twelve-block multilingual DeBERTa encoder")
    fixed = FixedEncoder(model, 32).eval()
    reference = deepcopy(model).double()
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        precise = FixedEncoder(reference, 32).eval()
    finally:
        torch.set_default_dtype(dtype)
    captured = {name: [] for name in ("word_rows", "attn_bias", "token_live", "reference")}
    failures = []
    for line in calibration.read_text().splitlines():
        if not line.strip():
            continue
        ids = json.loads(line)["ids"]
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 32 or
                any(type(i) is not int or not 0 <= i < model.config.vocab_size for i in ids)):
            raise ValueError("expected one to 32 valid packed token ids per frame")
        tokens = torch.tensor([ids + [0] * (32-len(ids))])
        live = torch.arange(32)[None, :] < len(ids)
        bias = ((live.float()-1)*100)[:,None,None,:].expand(1,12,32,32).contiguous()
        flags = live.float().unsqueeze(-1).expand(-1,-1,768).contiguous()
        rows = model.embeddings.word_embeddings(tokens)
        high = reference(input_ids=tokens, attention_mask=live.long()).last_hidden_state
        full = precise(rows.double(), bias.double(), flags.double())
        torch.testing.assert_close(full, high, rtol=1e-5, atol=1e-5)
        ordinary = model(input_ids=tokens, attention_mask=live.long()).last_hidden_state
        delta = (fixed(rows,bias,flags)-ordinary).abs()
        failures.append({"double_max_abs": float((full-high).abs().max()),
                         "float_max_abs": float(delta.max()),
                         "float_components_outside_gate": int((delta > 1e-4+ordinary.abs()*1e-4).sum())})
        for key, tensor in zip(captured, (rows, bias, flags, high.float())):
            captured[key].append(tensor.numpy())
    if not failures:
        raise ValueError("expected at least one packed calibration frame")
    directory.mkdir(exist_ok=False)
    torch.onnx.export(fixed, (rows,bias,flags), str(directory/"encoder.onnx"),
                      input_names=["word_rows","attn_bias","token_live"], output_names=["hidden_states"],
                      opset_version=17, dynamo=False)
    np.savez_compressed(directory/"precise.npz", **{k: np.concatenate(v) for k,v in captured.items()})
    record_export(bundle, directory)
    (directory/"component-errors.json").write_text(json.dumps(failures, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle","calibration","directory"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    export(args.bundle, args.calibration, args.directory)
