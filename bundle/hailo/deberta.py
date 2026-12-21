"""Fixed-length DeBERTa-v2 encoder for a Hailo compiler input graph.

The inputs are gathered word rows, an additive key mask repeated for each
query and head (0 or -100), and a live-token flag (1 or 0) repeated across feature lanes.
The checkpoint's host reference supplies the weights. Only shared-key
disentangled attention with both relative terms is implemented.
"""
import math

import torch
from torch import nn
from transformers.models.deberta_v2.modeling_deberta_v2 import build_relative_position


class RelativeScore(nn.Module):
    """Score at (i,j) reads offset S-1-i+j from a table of 2*S-1 entries.

    The real Fourier series of this finite table evaluates every offset
    exactly. Shifting the phase for row i leaves a fixed output projection
    over j. This avoids a gather or a cascade of per-row tensor slices.
    """
    def __init__(self, weight, bias, transposed):
        super().__init__()
        heads, offsets, hidden = weight.shape
        self.length = (offsets + 1) // 2
        self.heads = heads
        self.transposed = transposed
        position = torch.arange(offsets, dtype=torch.float64)[:, None]
        frequency = torch.arange(self.length)
        phase = 2 * torch.pi * position * frequency / offsets
        cosine, sine = phase.cos(), phase.sin()
        basis = torch.cat([cosine, sine], dim=1) * (2.0 / offsets)
        basis[:, 0] *= 0.5  # DC occurs once in the real Fourier series.
        basis = basis.float()

        def projection(table):
            linear = nn.Linear(hidden, heads * self.length)
            linear.weight.copy_((table.T @ weight).reshape(heads * self.length, hidden))
            linear.bias.copy_((table.T @ bias).reshape(heads * self.length))
            return linear

        self.cos_coeff = projection(basis[:, :self.length])
        self.sin_coeff = projection(basis[:, self.length:])
        for name, values in (("cos", cosine), ("sin", sine)):
            at_key = values[:self.length].float()
            self.register_buffer(name + "_shift", at_key.flip(0).repeat(1, heads)[None, :, :])
            if transposed:
                self.register_buffer(name + "_phase", at_key.repeat(1, heads)[None, :, :])
            else:
                width = heads * self.length
                output = nn.Linear(width, width, bias=False)
                output.weight.copy_(torch.block_diag(*[at_key] * heads))
                setattr(self, name + "_output", output)

    def by_head(self, rows):
        return rows.reshape(1, self.length, self.heads, self.length).transpose(1, 2)

    def forward(self, x, live):
        cosine = self.cos_coeff(x)
        sine = self.sin_coeff(x)
        shifted_cosine = cosine * self.cos_shift + sine * self.sin_shift
        shifted_sine = sine * self.cos_shift - cosine * self.sin_shift
        if self.transposed:
            # DFC can fold a standalone transpose of square scores into Add
            # without transposing its data. Form the scores directly in
            # query-key order. Excluded queries are masked by Attention.
            query_cosine = self.by_head(live * self.cos_phase)
            query_sine = self.by_head(live * self.sin_phase)
            return (query_cosine @ self.by_head(shifted_cosine).transpose(-2, -1)
                    + query_sine @ self.by_head(shifted_sine).transpose(-2, -1))
        scores = self.cos_output(shifted_cosine) + self.sin_output(shifted_sine)
        return self.by_head(scores)


class Attention(nn.Module):
    fixed_shifts = False

    def __init__(self, block, rel_embeddings, offsets):
        super().__init__()
        attention = block.attention.self
        self.heads = attention.num_attention_heads
        self.width = attention.attention_head_size
        self.query = attention.query_proj
        self.key = attention.key_proj
        self.value = attention.value_proj
        if self.fixed_shifts:
            identity = torch.eye(32).expand(1, self.heads, -1, -1).contiguous()
            self.register_buffer("identity", identity)
        # Relative position projections are constants for a fixed checkpoint.
        # c2p uses (i-j); p2c uses (j-i) and transposes the resulting scores.
        center = attention.pos_ebd_size
        for name, proj, source, direction in (("c2p", self.key, self.query, 1),
                                              ("p2c", self.query, self.key, -1)):
            indices = (center + direction * offsets).clamp(0, 2 * center - 1)
            if self.fixed_shifts:
                table = proj(rel_embeddings[:2 * center].unsqueeze(0))[0][indices]
                setattr(self, name, ShiftedScores(table.reshape(-1, self.heads, self.width)))
                continue
            vectors = proj(rel_embeddings[indices]).reshape(-1, self.heads, self.width)
            # Fuse the per-head constant dot into the content projection. The
            # compiler recognizes a 2D Linear weight, unlike a batched MatMul
            # whose second input is a 3D initializer.
            table = vectors.permute(1, 0, 2)
            weight = table @ source.weight.reshape(self.heads, self.width, -1)
            bias = table @ source.bias.reshape(self.heads, self.width, 1)
            setattr(self, name, RelativeScore(weight, bias, transposed=name == "p2c"))
        self.output = block.attention.output
        self.intermediate = block.intermediate
        self.feed_forward = block.output

    def heads_of(self, x):
        return x.reshape(1, -1, self.heads, self.width).transpose(1, 2)

    def attention_only(self, x, bias, live):
        q, k, v = (self.heads_of(proj(x)) for proj in (self.query, self.key, self.value))
        scale = math.sqrt(3 * self.width)
        length = x.shape[1]
        live = live[..., :self.heads * length]
        query_live = live.reshape(1, length, self.heads, length).transpose(1, 2)
        c2p = self.c2p(x, live) / scale
        p2c = self.p2c(x, live) / scale
        scores = torch.matmul(q, k.transpose(-2, -1) / scale) + (c2p + p2c)
        # An excluded query has uniform attention in the upstream encoder.
        prob = torch.softmax((scores + bias) * query_live, dim=-1)
        context = torch.matmul(prob, v).transpose(1, 2).reshape_as(x)
        return self.output(context, x)

    def forward(self, x, bias, live):
        attention = self.attention_only(x, bias, live)
        return self.feed_forward(self.intermediate(attention), attention)


class FixedShift(nn.Module):
    """Select one bit of the per-query displacement without a dynamic gather."""

    def __init__(self, heads, length, bit):
        super().__init__()
        distance = 1 << bit
        move = ((length - 1 - torch.arange(length)) & distance).bool()
        self.register_buffer("move", move.float().view(1, length, 1).repeat(1, 1, heads * length * 2))
        self.register_buffer("stay", 1 - self.move)
        permutation = torch.eye(2 * length).roll(-distance, 0)
        self.register_buffer("shifter", torch.block_diag(*([permutation] * heads)))

    def forward(self, scores):
        shifted = nn.functional.linear(scores, self.shifter)
        return self.stay * scores + self.move * shifted


class ShiftedScores(nn.Module):
    """Read a fixed relative-position table with conditional shifts."""

    def __init__(self, vectors):
        super().__init__()
        self.length = (len(vectors) + 1) // 2
        self.heads = vectors.shape[1]
        if len(vectors) != 63:
            raise ValueError("fixed shifts require a 32-token relative-position table")
        padded = nn.functional.pad(vectors.transpose(0, 1), (0, 0, 0, 1))
        self.register_buffer("weight", torch.block_diag(*padded.unbind(0)))
        self.register_buffer("offset", None)
        self.shifts = nn.ModuleList(FixedShift(self.heads, self.length, bit) for bit in range(5))
        select = torch.eye(2 * self.length)[:self.length]
        self.register_buffer("select", torch.block_diag(*([select] * self.heads)))

    def forward(self, projected):
        scores = nn.functional.linear(projected, self.weight, self.offset)
        for shift in self.shifts:
            scores = shift(scores)
        sliced = nn.functional.linear(scores, self.select)
        return sliced.view(1, self.length, self.heads, self.length).transpose(1, 2)


class ShiftedAttention(Attention):
    fixed_shifts = True

    def attention_only(self, x, bias, live):
        q, k, v = (proj(x) for proj in (self.query, self.key, self.value))
        flags = live[:, :, :self.heads * 32].reshape(1, 32, self.heads, 32).transpose(1, 2)
        scale = math.sqrt(3 * self.width)
        c2p = self.c2p(q)
        p2c = torch.matmul(flags * self.identity, self.p2c(k).transpose(-1, -2))
        scores = torch.matmul(self.heads_of(q), self.heads_of(k).transpose(-2, -1) / scale)
        scores = scores + (c2p / scale + p2c / scale)
        prob = torch.softmax((scores + bias) * flags, dim=-1)
        context = torch.matmul(prob, self.heads_of(v)).transpose(1, 2).reshape_as(x)
        return self.output(context, x)


def validated_config(model, length):
    cfg = model.config
    if not 2 <= length <= cfg.max_position_embeddings:
        raise ValueError("fixed length must be at least two and within the checkpoint position limit")
    if (not cfg.relative_attention or not cfg.share_att_key or set(cfg.pos_att_type) != {"p2c", "c2p"}
            or cfg.position_biased_input or cfg.type_vocab_size or getattr(cfg, "conv_kernel_size", 0)
            or getattr(cfg, "embedding_size", cfg.hidden_size) != cfg.hidden_size):
        raise ValueError("unsupported DeBERTa encoder configuration")
    return cfg


class FixedEncoder(nn.Module):
    @torch.no_grad()
    def __init__(self, model, length, *, fixed_shifts=False, cut_final_feed_forward=False):
        super().__init__()
        cfg = validated_config(model, length)
        if fixed_shifts and length != 32:
            raise ValueError("fixed shifts require a 32-token encoder")
        self.cut_final_feed_forward = cut_final_feed_forward
        self.live_width = max(cfg.hidden_size, cfg.num_attention_heads * length)
        self.embedding_norm = model.embeddings.LayerNorm
        positions = torch.empty(1, length, 1)
        buckets = build_relative_position(positions, positions, bucket_size=cfg.position_buckets,
                                          max_position=model.encoder.max_relative_positions).squeeze(0)
        offsets = torch.cat((buckets[1:, 0].flip(0), buckets[0]))
        relative = model.encoder.get_rel_embedding()
        attention = ShiftedAttention if fixed_shifts else Attention
        self.layers = nn.ModuleList(attention(block, relative, offsets) for block in model.encoder.layer)

    def forward(self, word_rows, attn_bias, live):
        x = self.embedding_norm(word_rows) * live[..., :word_rows.shape[-1]]
        for layer in self.layers[:-1] if self.cut_final_feed_forward else self.layers:
            x = layer(x, attn_bias, live)
        if self.cut_final_feed_forward:
            return self.layers[-1].attention_only(x, attn_bias, live)
        return x


class GatherEncoder(nn.Module):
    """Run the checkpoint encoder with constant relative positions and mask semantics."""

    @torch.no_grad()
    def __init__(self, model, length, cut_final_feed_forward=False):
        super().__init__()
        cfg = validated_config(model, length)
        self.model = model
        self.cut_final_feed_forward = cut_final_feed_forward
        self.live_width = max(cfg.hidden_size, cfg.num_attention_heads * length)
        positions = torch.empty(1, length, 1)
        buckets = build_relative_position(positions, positions, bucket_size=cfg.position_buckets,
                                          max_position=model.encoder.max_relative_positions)
        self.register_buffer("buckets", buckets)

    def forward(self, word_rows, attn_bias, live):
        x = self.model.embeddings.LayerNorm(word_rows) * live[..., :word_rows.shape[-1]]
        length = word_rows.shape[1]
        heads = self.model.config.num_attention_heads
        query_live = live[..., :heads * length].reshape(1, length, heads, length).transpose(1, 2)
        attention_mask = (attn_bias == 0).to(word_rows.dtype) * query_live
        if self.cut_final_feed_forward:
            encoder = self.model.encoder
            rel_embeddings = encoder.get_rel_embedding()
            for layer in encoder.layer[:-1]:
                x, _ = layer(x, attention_mask, relative_pos=self.buckets, rel_embeddings=rel_embeddings,
                             output_attentions=False)
            return encoder.layer[-1].attention(x, attention_mask, relative_pos=self.buckets,
                                               rel_embeddings=rel_embeddings, output_attentions=False)[0]
        return self.model.encoder(x, attention_mask, relative_pos=self.buckets,
                                  output_hidden_states=False).last_hidden_state
