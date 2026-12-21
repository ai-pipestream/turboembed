"""Regression for positional attention, including masked queries and asymmetric offsets."""
import unittest

import torch
from transformers import DebertaV2Config, DebertaV2Model

from deberta import FixedEncoder, GatherEncoder


class FixedEncoderTest(unittest.TestCase):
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

    @torch.inference_mode()
    def test_gather_matches_transformers_exactly(self):
        torch.manual_seed(403)
        model = DebertaV2Model(DebertaV2Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=32, relative_attention=True,
            position_buckets=16, max_relative_positions=32, pos_att_type=["p2c", "c2p"],
            share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
        )).eval()
        for length in (6, 12):
            fixed = GatherEncoder(model, length).eval()
            ids = torch.randint(64, (1, length))
            rows = model.embeddings.word_embeddings(ids)
            for mask in (torch.ones_like(ids), ids.remainder(3).ne(0).long(), torch.zeros_like(ids)):
                expected = model(input_ids=ids, attention_mask=mask).last_hidden_state
                live = mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width)
                bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, 4, length, length)
                actual = fixed(rows, bias, live)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_gather_cut_matches_final_attention_exactly(self):
        torch.manual_seed(403)
        model = DebertaV2Model(DebertaV2Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=32, relative_attention=True,
            position_buckets=16, max_relative_positions=32, pos_att_type=["p2c", "c2p"],
            share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
        )).eval()
        for length in (6, 12):
            fixed = GatherEncoder(model, length, cut_final_feed_forward=True).eval()
            ids = torch.randint(64, (1, length))
            rows = model.embeddings.word_embeddings(ids)
            for mask in (torch.ones_like(ids), ids.remainder(3).ne(0).long(), torch.zeros_like(ids)):
                captured = []
                handle = model.encoder.layer[-1].attention.register_forward_hook(
                    lambda module, args, output: captured.append(output[0]),
                )
                expected = model(input_ids=ids, attention_mask=mask).last_hidden_state
                handle.remove()
                live = mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width)
                bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, 4, length, length)
                actual = fixed(rows, bias, live)
                torch.testing.assert_close(actual, captured[0], rtol=0, atol=0)
                layer = model.encoder.layer[-1]
                restored = layer.output(layer.intermediate(actual), actual)
                torch.testing.assert_close(restored, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_fixed_shift_cut_matches_final_attention_exactly(self):
        torch.manual_seed(403)
        model = DebertaV2Model(DebertaV2Config(
            vocab_size=64, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
            intermediate_size=64, max_position_embeddings=32, relative_attention=True,
            position_buckets=16, max_relative_positions=32, pos_att_type=["p2c", "c2p"],
            share_att_key=True, position_biased_input=False, type_vocab_size=0, norm_rel_ebd="layer_norm",
        )).eval()
        length = 32
        fixed = FixedEncoder(model, length, fixed_shifts=True, cut_final_feed_forward=True).eval()
        ids = torch.randint(64, (1, length))
        rows = model.embeddings.word_embeddings(ids)
        for mask in (torch.ones_like(ids), ids.remainder(3).ne(0).long(), torch.zeros_like(ids)):
            captured = []
            handle = model.encoder.layer[-1].attention.register_forward_hook(
                lambda module, args, output: captured.append(output[0]),
            )
            expected = model(input_ids=ids, attention_mask=mask).last_hidden_state
            handle.remove()
            live = mask.float().unsqueeze(-1).expand(-1, -1, fixed.live_width)
            bias = ((mask.float() - 1) * 100)[:, None, None, :].expand(1, 4, length, length)
            actual = fixed(rows, bias, live)
            torch.testing.assert_close(actual, captured[0], rtol=0, atol=0)
            layer = model.encoder.layer[-1]
            restored = layer.output(layer.intermediate(actual), actual)
            torch.testing.assert_close(restored, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
