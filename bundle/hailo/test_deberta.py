"""Regression for positional attention, including masked queries and asymmetric offsets."""
import unittest

import torch
from transformers import DebertaV2Config, DebertaV2Model
from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position

from deberta import FixedEncoder, ShiftedAttention, ShiftedScores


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
        torch.manual_seed(403)
        model = DebertaV2Model(DebertaV2Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=32, relative_attention=True,
            position_buckets=16, max_relative_positions=32, pos_att_type=["p2c", "c2p"],
            share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
        )).eval()
        for length in (6, 12):
            fixed = FixedEncoder(model, length).eval()
            ids = torch.randint(64, (1, length))
            rows = model.embeddings.word_embeddings(ids)
            for mask in (torch.ones_like(ids), ids.remainder(3).ne(0).long(), torch.zeros_like(ids)):
                expected = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
                live = mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width)
                bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, 4, length, length)
                state = fixed.embedding_norm(rows) * live[:, :, :32]
                for block, reference in zip(fixed.layers, expected[1:], strict=True):
                    state = block(state, bias, live)
                    torch.testing.assert_close(state, reference, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
