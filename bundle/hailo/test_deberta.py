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
from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position

import export_deberta
from deberta import FixedEncoder, ShiftedAttention, ShiftedScores


@torch.no_grad()
def small_model():
    torch.manual_seed(403)
    model = DebertaV2Model(DebertaV2Config(
        vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=32, relative_attention=True,
        position_buckets=16, max_relative_positions=32, pos_att_type=["p2c", "c2p"],
        share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
    )).eval()
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.bias.normal_(std=0.1)  # zero in a new model, and in no checkpoint
    return model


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


@torch.no_grad()
def queries_and_keys(fixed, feeds):
    """The queries and the keys of every block, [heads, count, width] each,
    for the words of these feeds."""
    blocks = [([], []) for _ in fixed.layers]
    for rows, bias, live in feeds:
        words = live[0, :, 0] > 0
        x = fixed.embedding_norm(rows) * live[:, :, :rows.shape[-1]]
        for block, (queries, keys) in zip(fixed.layers, blocks):
            q, k, _ = block.scores(x, bias, live[..., :block.heads * x.shape[1]])
            queries.append(q[0][:, words])
            keys.append(k[0][:, words])
            x = block(x, bias, live)
    return [[torch.cat(rows, 1).double() for rows in block] for block in blocks]


def loudness(rows):
    """The root mean square of each channel of each head."""
    return rows.square().mean(1).sqrt()


def scores_from_8_bits(queries, keys):
    """What 8-bit queries and keys, one range each for all heads, cost their
    products: the error as a share of what tells the scores of a query apart."""
    def rounded(x):
        step = (x.max() - x.min()) / 255
        return (x / step).round() * step

    def apart(scores):
        return scores - scores.mean(-1, keepdim=True)

    exact, rough = (apart(q @ k.transpose(1, 2)) for q, k in ((queries, keys), (rounded(queries), rounded(keys))))
    return ((rough - exact).norm() / exact.norm()).item()


class FixedEncoderTest(unittest.TestCase):
    @torch.inference_mode()
    def test_shifted_scores_select_every_offset_in_each_head(self):
        # Small integers make this exact. Reversing the shift or mixing heads
        # changes the expected values even at the two extreme displacements.
        table = torch.arange(63 * 3 * 2, dtype=torch.float32).reshape(63, 3, 2)
        rows = torch.arange(32 * 6, dtype=torch.float32).reshape(1, 32, 6)
        actual = ShiftedScores(table)(rows)
        i = torch.arange(32)
        relative = table[31 - i[:, None] + i[None, :]]
        expected = torch.einsum("ihd,ijhd->hij", rows.view(32, 3, 2), relative)
        self.assertTrue(torch.equal(actual, expected.unsqueeze(0)))

    @torch.inference_mode()
    def test_shifted_attention_keeps_both_directions_and_masked_queries(self):
        # Make the relative terms large enough to catch an omitted p2c transpose.
        torch.manual_seed(404)
        model = DebertaV2Model(DebertaV2Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, initializer_range=0.12,
            intermediate_size=64, max_position_embeddings=64, relative_attention=True,
            position_buckets=16, max_relative_positions=64, pos_att_type=["p2c", "c2p"],
            share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
        )).eval()
        with self.assertRaisesRegex(ValueError, "S32 multilingual"):
            FixedEncoder(model, 32, fixed_shifts=True)

        ids = torch.randint(64, (1, 32))
        rows = model.embeddings.word_embeddings(ids)
        buckets = build_relative_position(rows, rows, bucket_size=16, max_position=64).squeeze(0)
        offsets = torch.cat((buckets[1:, 0].flip(0), buckets[0]))
        encoder = model.encoder
        layer = ShiftedAttention(encoder.layer[0], encoder.get_rel_embedding(), offsets).eval()
        for mask in (torch.ones_like(ids), torch.arange(32)[None, :].remainder(3), torch.zeros_like(ids)):
            mask = mask.ne(0)
            expected = model(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            flags = mask.float().unsqueeze(-1).expand(-1, -1, 128)
            bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, 4, 32, 32)
            actual = layer(model.embeddings.LayerNorm(rows) * flags[:, :, :32], bias, flags)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    @torch.inference_mode()
    def test_conditioning_removes_rounding_direction_and_restores_position_scores(self):
        torch.manual_seed(454)
        model = DebertaV2Model(DebertaV2Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=64, relative_attention=True,
            initializer_range=0.12, position_buckets=16, max_relative_positions=64,
            pos_att_type=["p2c", "c2p"], share_att_key=True, position_biased_input=False,
            type_vocab_size=0, norm_rel_ebd="layer_norm",
        )).eval()
        rows = torch.randn(1, 32, 32, dtype=torch.double)
        buckets = build_relative_position(rows, rows, bucket_size=16, max_position=64).squeeze(0)
        offsets = torch.cat((buckets[1:, 0].flip(0), buckets[0]))
        encoder = model.encoder
        norm = encoder.layer[0].output.LayerNorm.double()
        norm.weight.copy_(torch.linspace(0.25, 1.5, 32))
        norm.bias.uniform_(-2, 2)
        layer = ShiftedAttention(encoder.layer[1], encoder.get_rel_embedding(), offsets).eval().double()
        source = {name: tensor.clone() for name, tensor in layer.state_dict().items()}
        variant = layer.conditioned(norm)
        for name, tensor in source.items():
            self.assertTrue(torch.equal(tensor, layer.state_dict()[name]))
        self.assertIsNone(layer.p2c.offset)
        x = norm(rows)
        shifted = x + torch.randn(1, 32, 1) / norm.weight
        self.assertGreater((layer.key(x) - layer.key(shifted)).abs().max().item(), 0.1)
        torch.testing.assert_close(variant.key(x), variant.key(shifted), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(variant.p2c(variant.key(x)), layer.p2c(layer.key(x)), rtol=1e-12, atol=1e-12)
        balanced = layer.conditioned(norm, x)
        self.assertFalse(torch.equal(balanced.query.weight, layer.query.weight))
        torch.testing.assert_close(balanced.key(x).mean(1), torch.zeros_like(x[:, 0]), rtol=0, atol=1e-12)
        positions = balanced.c2p.weight.view(4, 64, -1)
        torch.testing.assert_close(positions[:, :-1].mean(1), torch.zeros_like(positions[:, 0]), rtol=0, atol=1e-12)
        self.assertTrue(torch.equal(positions[:, -1], torch.zeros_like(positions[:, -1])))
        with self.assertRaisesRegex(ValueError, "finite block 11"):
            layer.conditioned(norm, torch.full_like(x, float("nan")))
        with self.assertRaisesRegex(ValueError, "finite block 11"):
            layer.conditioned(norm, x[:, :-1])
        for mask in (torch.ones(32), torch.arange(32) % 2, torch.zeros(32)):
            flags = mask.double().view(1, 32, 1).expand(-1, -1, 128)
            bias = ((mask.double() - 1) * 100).view(1, 1, 1, 32).expand(1, 4, 32, -1)
            # Use different rows to check the transform outside calibration.
            held_out = norm(torch.randn_like(rows))
            expected = layer(held_out, bias, flags)
            for candidate in (variant, balanced):
                torch.testing.assert_close(candidate(held_out, bias, flags), expected, rtol=1e-11, atol=1e-11)
        with self.assertRaisesRegex(ValueError, "already conditioned"):
            variant.conditioned(norm)
        for invalid in (0., float("nan"), float("inf")):
            norm.weight[0] = invalid
            with self.assertRaisesRegex(ValueError, "nonzero scale"):
                layer.conditioned(norm)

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
        spans = fixed.ready_scores(feed for _, _, feed in passages)
        # The blocks without such a vector keep their keys.
        self.assertEqual([after < span for span, after in spans], [False, False, True])
        self.assertGreater(spans[2][0], 1000)
        self.assertLess(spans[2][1], 10)
        for i, mask, feed in passages:
            reference = upstream(input_ids=i, attention_mask=mask).last_hidden_state
            torch.testing.assert_close(fixed(*feed).double(), reference, rtol=1e-4, atol=1e-4)
        self.assert_even(fixed, [feed for _, _, feed in passages])
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[name]), name)

    def assert_even(self, fixed, feeds):
        """All channels of a head are about as loud as each other, and the
        sum over them, which a zero point multiplies, not much louder. With
        the strongest direction in every channel's plus it would be sqrt(8)
        times as loud or more."""
        for block, both in enumerate(queries_and_keys(fixed, feeds)):
            for name, rows in zip(("queries", "keys"), both):
                with self.subTest(block=block, rows=name):
                    channels = loudness(rows)
                    self.assertLess((channels.amax(1) / channels.amin(1)).max().item(), 1.5)
                    self.assertLess((loudness(rows.sum(2, keepdim=True))[:, 0] / channels.amin(1)).max().item(), 2)

    @torch.no_grad()
    def test_the_channels_of_a_head_become_equally_loud(self):
        """Without it one loud channel of the queries and another of the keys
        leave all others a few of the 255 steps."""
        model = small_model()
        for layer, louder in zip(model.encoder.layer, (1, 40, 40)):
            attention = layer.attention.self
            for projection, channel in ((attention.query_proj, 9), (attention.key_proj, 14)):
                for values in (projection.weight, projection.bias):
                    values[channel] *= louder
        before = copy.deepcopy(model.state_dict())
        fixed = FixedEncoder(model, 12).eval()
        ids = torch.randint(64, (16, 12))
        masks = (torch.arange(12)[None, :] < torch.arange(5, 13).repeat(2)[:, None]).long()
        feeds = [inputs(model, fixed, i[None], m[None]) for i, m in zip(ids, masks)]
        old = queries_and_keys(fixed, feeds)
        states = [fixed(*feed) for feed in feeds]
        spans = fixed.ready_scores(feeds)
        self.assertEqual([after < span for span, after in spans], [False] * 3)  # only the basis is new
        for state, feed in zip(states, feeds):
            torch.testing.assert_close(fixed(*feed), state, rtol=1e-4, atol=1e-4)
        for block, (was, now) in enumerate(zip(old, queries_and_keys(fixed, feeds))):
            with self.subTest(block=block):
                torch.testing.assert_close(now[0] @ now[1].transpose(1, 2), was[0] @ was[1].transpose(1, 2), rtol=1e-4, atol=1e-4)
                self.assertLess(scores_from_8_bits(*now), scores_from_8_bits(*was) / (1 if block == 0 else 10))
        self.assert_even(fixed, feeds)
        for name, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, before[name]), name)

    @torch.no_grad()
    def test_fewer_words_than_channels_are_enough(self):
        model = small_model()
        fixed = FixedEncoder(model, 12).eval()
        ids = torch.randint(64, (1, 12))
        few, all_words = (inputs(model, fixed, ids, (torch.arange(12)[None] < n).long()) for n in (3, 12))
        state = fixed(*all_words)
        fixed.ready_scores([few])
        torch.testing.assert_close(fixed(*all_words), state, rtol=1e-4, atol=1e-4)

    def test_a_head_width_without_an_even_mix_is_refused(self):
        model = small_model()
        model.encoder.layer[0].attention.self.attention_head_size = 12
        with self.assertRaisesRegex(ValueError, "power of two"):
            FixedEncoder(model, 12)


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
