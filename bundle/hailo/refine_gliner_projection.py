"""Refine a GLiNER small v2.1 or v2.5 Hailo projection using the frozen CPU span scorer.

Run offline with torch, safetensors and gliner==0.2.21. Frames before
--train-end fit the projection. Exact span agreement on the following frames
selects the original projection, the fitted projection or a trained epoch.
Frames from --validation-end onward are evaluated once.
"""
import argparse
import hashlib
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import torch
from gliner.decoding.decoder import SpanDecoder
from gliner.modeling.layers import LstmSeq2SeqEncoder, create_projection_layer
from gliner.modeling.span_rep import SpanMarkerV0
from safetensors import safe_open
from safetensors.torch import load, save_file
from torch.nn import functional as F

from gliner_calibration_binding import captured_hef, check_fit


def score(projection, states, words, prompts, heads):
    rnn, span, prompt = heads
    rows = projection(states)
    n = len(words)
    word_states = rnn(rows[words][None], torch.ones((1, n), dtype=torch.bool))
    start = torch.arange(n)[:, None]
    end = (start + torch.arange(12)).clamp(max=n - 1)
    pairs = torch.stack([start.expand_as(end), end], dim=-1).view(1, -1, 2)
    return torch.einsum('blkd,bcd->blkc', span(word_states, pairs), prompt(rows[prompts][None]))


def refine(args):
    torch.manual_seed(710)
    torch.set_num_threads(3)
    hef_sha256 = captured_hef(args.chip)
    base = args.base.read_bytes()
    heads_sha256 = hashlib.sha256(base).hexdigest()
    weights = load(base)
    del base
    prefix = 'token_rep_layer.projection.'
    with safe_open(args.fitted, framework="pt") as fitted:
        check_fit(fitted.metadata() or {}, hef_sha256, heads_sha256)
        initial = {k: fitted.get_tensor(k) for k in fitted.keys() if k.startswith(prefix)}

    def part(state, name):
        return {k[len(name):]: v for k, v in state.items() if k.startswith(name)}

    head_width, encoder_width = weights[prefix + 'weight'].shape
    teacher = torch.nn.Linear(encoder_width, head_width)
    student = torch.nn.Linear(encoder_width, head_width)
    teacher.load_state_dict(part(weights, prefix))
    student.load_state_dict(part(initial, prefix))
    modules = (LstmSeq2SeqEncoder(SimpleNamespace(hidden_size=head_width)), SpanMarkerV0(head_width, 12),
               create_projection_layer(head_width, 0.4))
    for module, name in zip(modules, ['rnn.', 'span_rep_layer.span_rep_layer.', 'prompt_rep_layer.']):
        module.load_state_dict(part(weights, name))
        module.eval().requires_grad_(False)
    teacher.requires_grad_(False)

    chip, cpu = (torch.from_numpy(np.load(p, allow_pickle=False)) for p in (args.chip, args.teacher))
    words, prompts = json.loads(args.positions.read_text())
    if (chip.shape != cpu.shape or chip.ndim != 3 or chip.shape[-1] != encoder_width
            or chip.dtype != cpu.dtype or cpu.dtype != torch.float32):
        raise ValueError(f'expected paired float32 [frames, tokens, {encoder_width}] states')
    if not 0 < args.train_end < args.validation_end < len(chip) or len(chip) != len(words) or len(words) != len(prompts):
        raise ValueError('expected disjoint, nonempty training, validation and test ranges')
    for i, (w, p) in enumerate(zip(words, prompts)):
        if not w or not p or any(type(j) is not int or not 0 <= j < chip.shape[1] for j in w + p):
            raise ValueError(f'invalid live positions at frame {i}')
        if not (cpu[i].isfinite().all() and chip[i].isfinite().all()) or chip[i].max() == chip[i].min():
            raise ValueError(f'invalid states at frame {i}')

    def logits(i):
        return score(student, chip[i], words[i], prompts[i], modules)

    with torch.no_grad():
        targets = [score(teacher, state, w, p, modules) for state, w, p in zip(cpu, words, prompts)]
    decoder = SpanDecoder(None)

    @torch.no_grad()
    def agreement(lo, hi):
        common = found = reference = 0
        for i in range(lo, hi):
            labels = {j + 1: str(j) for j in range(len(prompts[i]))}
            def spans(scores):
                rows = decoder.decode([['w'] * len(words[i])], labels, scores, flat_ner=True, threshold=0.5)
                return {(a, b, k) for a, b, k, _ in rows[0]}
            a, b = spans(logits(i)), spans(targets[i])
            common += len(a & b)
            found += len(a)
            reference += len(b)
        return dict(common=common, found=found, reference=reference, f1=2 * common / max(1, found + reference))

    student.load_state_dict(teacher.state_dict())
    original = agreement(args.train_end, args.validation_end)
    selected = deepcopy(student.state_dict())
    best, selected_from = original, 'original'
    student.load_state_dict(part(initial, prefix))
    fitted = agreement(args.train_end, args.validation_end)
    history = [fitted]
    if fitted['f1'] > best['f1']:
        best, selected, selected_from = fitted, deepcopy(student.state_dict()), 'fitted'
    optimizer = torch.optim.AdamW(student.parameters(), lr=1.5e-5, weight_decay=0)
    for epoch in range(4):
        order = list(range(args.train_end))
        Random(113 + epoch).shuffle(order)
        for first in range(0, len(order), 8):
            batch = order[first:first + 8]
            optimizer.zero_grad()
            for i in batch:
                ref = targets[i]
                n = len(words[i])
                valid = (torch.arange(n)[:, None] + torch.arange(12) < n)[None, :, :, None].expand_as(ref)
                want = ref[valid]
                weight = want.sigmoid() + (-want.abs() / 2).exp() + 0.01
                loss = F.smooth_l1_loss(logits(i)[valid], want, reduction='none')
                ((loss * weight).sum() / weight.sum() / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.)
            optimizer.step()
        current = agreement(args.train_end, args.validation_end)
        history.append(current)
        if current['f1'] > best['f1']:
            best, selected, selected_from = current, deepcopy(student.state_dict()), f'epoch-{epoch + 1}'
    student.load_state_dict(selected)
    test = agreement(args.validation_end, len(chip))
    for key, value in selected.items():
        weights[prefix + key] = value
    save_file(weights, str(args.output), metadata={"hef_sha256": hef_sha256, "source_heads_sha256": heads_sha256})
    print(json.dumps(dict(original=original, validation=history, selected_from=selected_from, selected=best, test=test)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'fitted', 'chip', 'teacher', 'positions', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--train-end', type=int, required=True)
    parser.add_argument('--validation-end', type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('choose a new output file')
    refine(args)
