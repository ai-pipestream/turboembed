"""Fixed-length DeBERTa-v2 encoder for a Hailo compiler input graph.

The inputs are gathered word rows, an additive key mask repeated for each
query and head (0 or -100), and a live-token flag (1 or 0) repeated across feature lanes.
The checkpoint's host reference supplies the weights. Only shared-key
disentangled attention with both relative terms is implemented.
"""
import copy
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
        if not transposed:
            # Frequency 0 adds one number to every score of a query, which the
            # softmax does not see. It is also the largest coefficient, in the
            # last block of GLiNER multilingual v2.1 4857 where no other
            # passes 84, so it would set the 8-bit range of all of them.
            self.cos_coeff.weight[::self.length] = 0
            self.cos_coeff.bias[::self.length] = 0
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
    def __init__(self, block, rel_embeddings, offsets):
        super().__init__()
        attention = block.attention.self
        self.heads = attention.num_attention_heads
        self.width = attention.attention_head_size
        self.query = attention.query_proj
        self.key = attention.key_proj
        self.value = attention.value_proj
        # Relative position projections are constants for a fixed checkpoint.
        # c2p uses (i-j); p2c uses (j-i) and transposes the resulting scores.
        center = attention.pos_ebd_size
        for name, proj, source, direction in (("c2p", self.key, self.query, 1),
                                              ("p2c", self.query, self.key, -1)):
            indices = (center + direction * offsets).clamp(0, 2 * center - 1)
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

    def scores(self, x, bias, live):
        q, k = self.heads_of(self.query(x)), self.heads_of(self.key(x))
        scale = math.sqrt(3 * self.width)
        c2p = self.c2p(x, live) / scale
        p2c = self.p2c(x, live) / scale
        return q, torch.matmul(q, k.transpose(-2, -1) / scale) + (c2p + p2c) + bias

    def center_keys(self, queries, best):
        """Takes one vector a head from all of its keys: the one whose product
        with a query comes closest to that query's best score. queries is
        [heads, count, width], best the largest score of each. All scores of
        a query move by the same, so no share changes. Returns the span of the
        best scores before and after, and keeps the keys as they are when the
        span would not at least halve."""
        q, best = queries.double(), best.double()
        square = q.transpose(1, 2) @ q
        # A little ridge: a head's queries need not span all of its width.
        ridge = 1e-3 * square.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(self.width, dtype=q.dtype)
        shared = torch.linalg.solve(square + ridge, q.transpose(1, 2) @ best[:, :, None])[:, :, 0]
        moved = best - torch.einsum("hnd,hd->hn", q, shared)
        before, after = ((x.max() - x.min()).item() for x in (best, moved))
        if after > before / 2:
            return before, before
        # The content product divides by the scale after the key's bias. The
        # p2c term has the key projection in its own table and keeps it, and
        # so does the checkpoint's module, which this block was made from.
        self.key = copy.deepcopy(self.key)
        self.key.bias -= (shared * math.sqrt(3 * self.width)).reshape(-1).to(self.key.bias.dtype)
        return before, after

    def forward(self, x, bias, live):
        length = x.shape[1]
        live = live[..., :self.heads * length]
        query_live = live.reshape(1, length, self.heads, length).transpose(1, 2)
        # An excluded query has uniform attention in the upstream encoder.
        prob = torch.softmax(self.scores(x, bias, live)[1] * query_live, dim=-1)
        context = torch.matmul(prob, self.heads_of(self.value(x))).transpose(1, 2).reshape_as(x)
        attention = self.output(context, x)
        return self.feed_forward(self.intermediate(attention), attention)


class FixedEncoder(nn.Module):
    @torch.no_grad()
    def __init__(self, model, length):
        super().__init__()
        cfg = model.config
        if not 2 <= length <= cfg.max_position_embeddings:
            raise ValueError("fixed length must be at least two and within the checkpoint position limit")
        if (not cfg.relative_attention or not cfg.share_att_key or set(cfg.pos_att_type) != {"p2c", "c2p"}
                or cfg.position_biased_input or cfg.type_vocab_size or getattr(cfg, "conv_kernel_size", 0)
                or getattr(cfg, "embedding_size", cfg.hidden_size) != cfg.hidden_size):
            raise ValueError("unsupported DeBERTa encoder configuration")
        self.live_width = max(cfg.hidden_size, cfg.num_attention_heads * length)
        self.embedding_norm = model.embeddings.LayerNorm
        positions = torch.empty(1, length, 1)
        buckets = build_relative_position(positions, positions, bucket_size=cfg.position_buckets,
                                          max_position=model.encoder.max_relative_positions).squeeze(0)
        offsets = torch.cat((buckets[1:, 0].flip(0), buckets[0]))
        relative = model.encoder.get_rel_embedding()
        self.layers = nn.ModuleList(Attention(block, relative, offsets) for block in model.encoder.layer)

    @torch.no_grad()
    def center_keys(self, passages):
        """Attention.center_keys in every block, over the queries of these
        passages: (word_rows, attn_bias, live) of each. Returns the spans."""
        seen = [([], []) for _ in self.layers]
        for word_rows, attn_bias, live in passages:
            kept = live[0, :, 0] > 0
            x = self.embedding_norm(word_rows) * live[..., :word_rows.shape[-1]]
            for layer, (queries, best) in zip(self.layers, seen):
                q, scores = layer.scores(x, attn_bias, live[..., :layer.heads * x.shape[1]])
                queries.append(q[0][:, kept])
                best.append(scores[0].amax(-1)[:, kept])
                x = layer(x, attn_bias, live)
        return [layer.center_keys(torch.cat(q, 1), torch.cat(b, 1)) for layer, (q, b) in zip(self.layers, seen)]

    def forward(self, word_rows, attn_bias, live):
        x = self.embedding_norm(word_rows) * live[..., :word_rows.shape[-1]]
        for layer in self.layers:
            x = layer(x, attn_bias, live)
        return x
