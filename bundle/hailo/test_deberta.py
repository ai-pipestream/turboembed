"""Regression for positional attention, including masked queries and asymmetric offsets."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from torch import nn
from transformers import DebertaV2Config, DebertaV2Model

import export_deberta
from deberta import FixedEncoder


def small_model():
    torch.manual_seed(403)
    return DebertaV2Model(DebertaV2Config(
        vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, relative_attention=True,
        position_buckets=16, max_relative_positions=32, pos_att_type=["p2c", "c2p"],
        share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
    )).eval()


@torch.no_grad()
def with_a_number_per_query(model):
    """What the last block of GLiNER multilingual v2.1 has: every query adds a
    number in the thousands to all of its scores, through a vector that its
    keys share, words and distances alike. No softmax sees it."""
    model.encoder.LayerNorm.weight[0] = model.encoder.LayerNorm.bias[0] = 0
    attention = model.encoder.layer[-1].attention.self
    query, key = attention.query_proj, attention.key_proj
    for lanes in torch.arange(32).split(8):
        shared = nn.functional.normalize(torch.randn(8), dim=0)
        for tensor in (query.weight, query.bias, key.weight, key.bias):
            tensor[lanes] -= torch.tensordot(shared, shared @ tensor[lanes], dims=0)
        query.weight[lanes, 0] = 30 * shared
        key.bias[lanes] += 300 * shared
    return model


def inputs(model, fixed, ids, mask):
    length = ids.shape[1]
    bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, 4, length, length)
    return model.embeddings.word_embeddings(ids), bias, mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width)


class FixedEncoderTest(unittest.TestCase):
    @torch.inference_mode()
    def test_each_block_matches_transformers_with_holes_and_padding(self):
        model = small_model()
        for length in (6, 12):
            fixed = FixedEncoder(model, length).eval()
            ids = torch.randint(64, (1, length))
            for mask in (torch.ones_like(ids), ids.remainder(3).ne(0).long(), torch.zeros_like(ids)):
                expected = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
                rows, bias, live = inputs(model, fixed, ids, mask)
                state = fixed.embedding_norm(rows) * live[:, :, :32]
                for block, reference in zip(fixed.layers, expected[1:], strict=True):
                    state = block(state, bias, live)
                    torch.testing.assert_close(state, reference, rtol=1e-4, atol=1e-4)

    @torch.no_grad()
    def test_what_c2p_adds_to_all_scores_of_a_query_is_left_out(self):
        rows = torch.randn(1, 12, 32)
        for block in FixedEncoder(small_model(), 12).eval().layers:
            shared, others = block.c2p.cos_coeff(rows).reshape(12, 4, 12).abs().split([1, 11], dim=2)
            self.assertEqual(shared.max().item(), 0)
            self.assertGreater(others.max().item(), 0)
            # In p2c the same coefficient is a number per key, which counts.
            self.assertGreater(block.p2c.cos_coeff(rows).reshape(12, 4, 12)[:, :, 0].abs().max().item(), 0)

    @torch.no_grad()
    def test_a_vector_all_keys_share_moves_out_of_the_scores(self):
        model = with_a_number_per_query(small_model())
        before = copy.deepcopy(model.state_dict())
        upstream = copy.deepcopy(model).double()
        fixed = FixedEncoder(model, 12).eval()
        ids = torch.randint(64, (8, 12))
        masks = (torch.arange(12)[None, :] < torch.arange(5, 13)[:, None]).long()
        passages = [(i[None], m[None], inputs(model, fixed, i[None], m[None])) for i, m in zip(ids, masks)]
        spans = fixed.center_keys(feed for _, _, feed in passages)
        # The blocks without such a vector keep their keys.
        self.assertEqual([after < span for span, after in spans], [False, False, True])
        self.assertGreater(spans[2][0], 1000)
        self.assertLess(spans[2][1], 10)
        for i, mask, feed in passages:
            reference = upstream(input_ids=i, attention_mask=mask).last_hidden_state
            torch.testing.assert_close(fixed(*feed).double(), reference, rtol=1e-4, atol=1e-4)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[name]), name)


class ExportTest(unittest.TestCase):
    def export(self, lines, seq=12):
        model = with_a_number_per_query(small_model())
        self.upstream = copy.deepcopy(model).double()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(export_deberta, "load", return_value=(model, mock.Mock())):
            folder = Path(folder)
            (folder / "calibration.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
            export_deberta.export(Path("bundle"), folder / "calibration.jsonl", folder / "encoder.onnx", seq, folder / "frames.npz")
            with np.load(folder / "frames.npz") as frames:
                return onnx.load(folder / "encoder.onnx"), dict(frames)

    @torch.no_grad()
    def test_the_graph_gives_the_upstream_states_of_every_passage(self):
        passages = [torch.randint(64, (length,)).tolist() for length in range(3, 13)]
        graph, frames = self.export([{"ids": ids} for ids in passages])
        run = ReferenceEvaluator(graph).run
        names = [i.name for i in graph.graph.input]
        self.assertEqual(names, ["word_rows", "attn_bias", "token_live"])
        for i, ids in enumerate(passages):
            padded = torch.tensor([ids + [0] * (12 - len(ids))])
            reference = self.upstream(input_ids=padded, attention_mask=(torch.arange(12)[None] < len(ids)).long()).last_hidden_state
            np.testing.assert_allclose(frames["reference"][i:i + 1], reference, rtol=1e-6, atol=1e-6)
            states, = run(None, {name: frames[name][i:i + 1] for name in names})
            np.testing.assert_allclose(states, reference, rtol=1e-4, atol=1e-4)

    def test_ids_outside_the_vocabulary_or_the_length_are_refused(self):
        for ids in ([], [64], [-1], [1.0], [1] * 13):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "in-vocabulary"):
                self.export([{"ids": ids}])
        with self.assertRaisesRegex(ValueError, "at least one calibration passage"):
            self.export([])


if __name__ == "__main__":
    unittest.main()
