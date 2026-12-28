"""Fixed-length DeBERTa-v2 encoder for a Hailo compiler input graph.

The inputs are gathered word rows, an additive key mask repeated for each
query and head (0 or -100), and a live-token flag (1 or 0) repeated across feature lanes.
The checkpoint's host reference supplies the weights. Only shared-key
disentangled attention with both relative terms is implemented.
"""
import copy
import math
from copy import deepcopy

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
        basis = basis.to(weight.dtype)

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
            at_key = values[:self.length].to(weight.dtype)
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
    """Keep the upstream dot product separate from the relative-position lookup.

    Each head has 63 offsets and a padding lane. After five conditional shifts,
    query i reads columns 31-i through 62-i. No selected column wraps around.
    DFC accepts fixed 2D projections in place of a batched constant MatMul.
    """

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


class Attention(nn.Module):
    fixed_shifts = False

    def __init__(self, block, rel_embeddings, offsets):
        super().__init__()
        attention = block.attention.self
        self.heads = attention.num_attention_heads
        self.width = attention.attention_head_size
        if self.width & (self.width - 1):
            raise ValueError("expected a head width that is a power of two")
        self.query = attention.query_proj
        self.key = attention.key_proj
        self.value = attention.value_proj
        # Relative position projections are constants for a fixed checkpoint.
        # c2p uses (i-j); p2c uses (j-i) and transposes the resulting scores.
        if self.fixed_shifts:
            identity = torch.eye(32).expand(1, self.heads, -1, -1).contiguous()
            self.register_buffer("identity", identity)
        center = attention.pos_ebd_size
        for name, proj, source, direction in (("c2p", self.key, self.query, 1),
                                              ("p2c", self.query, self.key, -1)):
            indices = (center + direction * offsets).clamp(0, 2 * center - 1)
            if self.fixed_shifts:
                # Project the full table before indexing, in the same order as Transformers.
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

    def scores(self, x, bias, live):
        q, k = self.heads_of(self.query(x)), self.heads_of(self.key(x))
        scale = math.sqrt(3 * self.width)
        c2p = self.c2p(x, live) / scale
        p2c = self.p2c(x, live) / scale
        return q, k, torch.matmul(q, k.transpose(-2, -1) / scale) + (c2p + p2c) + bias

    def center_keys(self, queries, keys, best):
        """Takes one vector a head from all of its keys: the one whose product
        with a query comes closest to that query's best score. queries and
        keys are [heads, count, width], best the largest score of each query.
        All scores of a query move by the same, so no share changes. Returns
        the keys then, and the span of the best scores before and after. Keeps
        the keys as they are when the span would not at least halve."""
        q, best = queries.double(), best.double()
        square = q.transpose(1, 2) @ q
        # A little ridge: a head's queries need not span all of its width.
        ridge = 1e-3 * square.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(self.width, dtype=q.dtype)
        shared = torch.linalg.solve(square + ridge, q.transpose(1, 2) @ best[:, :, None])[:, :, 0]
        moved = best - torch.einsum("hnd,hd->hn", q, shared)
        before, after = ((x.max() - x.min()).item() for x in (best, moved))
        if after > before / 2:
            return keys, (before, before)
        # The content product divides by the scale after the key's bias. The
        # p2c term has the key projection in its own table and keeps it, and
        # so does the checkpoint's module, which this block was made from.
        shared = (shared * math.sqrt(3 * self.width)).to(self.key.bias.dtype)
        self.key = copy.deepcopy(self.key)
        self.key.bias -= shared.reshape(-1)
        return keys - shared[:, None], (before, after)

    def even_out(self, queries, keys):
        """Gives every head another basis for its queries and its keys. Their
        products stay the same, and all channels of both become about equally
        loud. queries and keys are [heads, count, width].

        The chip has one 8-bit range for all queries of a block and one for
        all keys, so that a few loud channels leave the others few steps. In
        the last block of GLiNER multilingual v2.1 that rounding was a fifth
        of what tells the scores of a query apart, and is a hundredth now."""
        def factor(x):
            square = x.transpose(1, 2) @ x / x.shape[1]
            # A little ridge: a head need not use all of its width.
            ridge = 1e-3 * square.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
            return torch.linalg.cholesky(square + ridge * torch.eye(self.width, dtype=x.dtype))

        query, key = factor(queries.double()).transpose(1, 2), factor(keys.double())
        # In the basis of the singular vectors no channel goes with another,
        # and a channel is as loud in the queries as in the keys. A Hadamard
        # matrix then puts an equal part of each into every channel. All of
        # its signs are plus for the first, so the weakest one goes there: the
        # sum over the channels stays small, which a zero point multiplies.
        directions, loudness, _ = torch.linalg.svd(query @ key)
        mix = torch.ones(1, 1, dtype=torch.float64)
        while len(mix) < self.width:
            mix = torch.cat((torch.cat((mix, mix), 1), torch.cat((mix, -mix), 1))) / math.sqrt(2)
        basis = torch.linalg.solve(query, directions.flip(2)) * loudness.flip(1).sqrt()[:, None] @ mix
        # The tables of both position terms keep the checkpoint's projections.
        self.query = self.turned(self.query, basis.transpose(1, 2))
        self.key = self.turned(self.key, torch.linalg.inv(basis))

    def turned(self, projection, by):
        """The projection with the outputs of every head multiplied by its matrix."""
        linear = copy.deepcopy(projection)
        for name in ("weight", "bias"):
            values = getattr(projection, name)
            by_head = values.double().reshape(self.heads, self.width, -1)
            getattr(linear, name).copy_((by @ by_head).reshape(values.shape))
        return linear

    def forward(self, x, bias, live):
        length = x.shape[1]
        live = live[..., :self.heads * length]
        query_live = live.reshape(1, length, self.heads, length).transpose(1, 2)
        # An excluded query has uniform attention in the upstream encoder.
        prob = torch.softmax(self.scores(x, bias, live)[2] * query_live, dim=-1)
        context = torch.matmul(prob, self.heads_of(self.value(x))).transpose(1, 2).reshape_as(x)
        attention = self.output(context, x)
        return self.feed_forward(self.intermediate(attention), attention)


def balanced_basis(q, k):
    """Balance per-head second moments without changing the dot product."""
    width = q.shape[-1]
    if width & (width - 1):
        raise ValueError("balancing requires a power-of-two head width")
    eye = torch.eye(width, dtype=q.dtype, device=q.device)

    def root(x):
        # Regularize rank-deficient heads, including constant calibration rows.
        return torch.linalg.cholesky(x.mT @ x / x.shape[1] + 1e-7 * eye)

    left, right = root(q), root(k)
    u, s, _ = torch.linalg.svd(left.mT @ right)
    basis = torch.linalg.solve(left.mT, u) * s.sqrt().unsqueeze(1)
    # Spread dominant singular directions over the lanes with an orthogonal
    # Hadamard matrix. The stored projections absorb the entire transform.
    h = eye[:1, :1]
    while len(h) < width:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0) / math.sqrt(2)
    return basis @ h


def change_basis(projection, positions, transform):
    heads, width, _ = transform.shape
    weight = projection.weight
    weight.copy_((transform @ weight.view(heads, width, -1)).reshape_as(weight))
    bias = projection.bias
    bias.copy_((transform @ bias.view(heads, width, 1)).flatten())
    # Relative scores must consume the inverse transform in the same head.
    table = positions.weight.view(heads, -1, heads, width)
    for i, inverse in enumerate(torch.linalg.inv(transform)):
        table[i, :, i].copy_(table[i, :, i] @ inverse)


class ShiftedAttention(Attention):
    fixed_shifts = True

    @torch.no_grad()
    def conditioned(self, previous_norm, calibration=None):
        """Return a copy for the block immediately following this LayerNorm.

        In exact arithmetic x = beta + gamma * z, where sum(z) = 0.
        Rounding x restores a spurious component in the 1/gamma direction.
        Remove that direction from the key weights before quantization.
        """
        if self.p2c.offset is not None:
            raise ValueError("attention already conditioned")
        gamma = previous_norm.weight.double()
        beta = previous_norm.bias.double()
        if (gamma == 0).any() or not torch.isfinite(gamma).all() or not torch.isfinite(beta).all():
            raise ValueError("expected finite LayerNorm parameters and nonzero scale")
        normal = gamma.reciprocal()
        normal = normal / normal.norm()
        result = deepcopy(self).double()
        key = result.key
        along = key.weight @ normal
        key.weight.sub_(torch.outer(along, normal))
        key.bias.add_(along * (normal @ beta))

        # Subtract a constant from all keys. QK changes by a row constant,
        # but the position-to-content term needs that constant at each offset.
        if calibration is None:
            center = key(beta)
        else:
            if (calibration.ndim != 3 or calibration.shape[1:] != (32, self.heads * self.width)
                    or not len(calibration) or not torch.isfinite(calibration).all()):
                raise ValueError("expected finite block 11 states for S32 calibration")
            rows = calibration.double()
            q, k = (p(rows).reshape(-1, self.heads, self.width).transpose(0, 1)
                    for p in (result.query, key))
            center = k.mean(1, keepdim=True)
            basis = balanced_basis(q, k - center)
            center = center.flatten()
        key.bias.sub_(center)
        result.p2c.offset = result.p2c.weight @ center

        # Skip each head's unused padding lane. Centering the other rows
        # removes another per-query constant before softmax.
        table = result.c2p.weight.view(self.heads, 2 * self.c2p.length, -1)
        table[:, :-1].sub_(table[:, :-1].mean(1, keepdim=True))
        if calibration is not None:
            # Q M and K M^-T have the original product for any input.
            change_basis(result.query, result.c2p, basis.mT)
            change_basis(key, result.p2c, torch.linalg.inv(basis))
        return result.to(self.key.weight.dtype)

    def heads_of(self, x):
        return x.reshape(1, 32, self.heads, self.width).transpose(1, 2)

    def forward(self, x, bias, live):
        q, k, v = (proj(x) for proj in (self.query, self.key, self.value))
        flags = live[:, :, :self.heads * 32].reshape(1, 32, self.heads, 32).transpose(1, 2)
        scale = math.sqrt(3 * self.width)
        c2p = self.c2p(q)
        # An explicit identity product keeps DFC from dropping the square transpose.
        p2c = torch.matmul(flags * self.identity, self.p2c(k).transpose(-1, -2))
        scores = torch.matmul(self.heads_of(q), self.heads_of(k).transpose(-2, -1) / scale)
        scores = scores + (c2p / scale + p2c / scale)
        prob = torch.softmax((scores + bias) * flags, dim=-1)
        context = torch.matmul(prob, self.heads_of(v)).transpose(1, 2).reshape_as(x)
        attention = self.output(context, x)
        return self.feed_forward(self.intermediate(attention), attention)


class FixedEncoder(nn.Module):
    @torch.no_grad()
    def __init__(self, model, length, *, fixed_shifts=False):
        super().__init__()
        cfg = model.config
        if not 2 <= length <= cfg.max_position_embeddings:
            raise ValueError("fixed length must be at least two and within the checkpoint position limit")
        if (not cfg.relative_attention or not cfg.share_att_key or set(cfg.pos_att_type) != {"p2c", "c2p"}
                or cfg.position_biased_input or cfg.type_vocab_size or getattr(cfg, "conv_kernel_size", 0)
                or getattr(cfg, "embedding_size", cfg.hidden_size) != cfg.hidden_size):
            raise ValueError("unsupported DeBERTa encoder configuration")
        if fixed_shifts and (length, cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads) != (32, 12, 768, 12):
            raise ValueError("fixed shifts require the S32 multilingual encoder")
        self.live_width = max(cfg.hidden_size, cfg.num_attention_heads * length)
        self.embedding_norm = model.embeddings.LayerNorm
        positions = torch.empty(1, length, 1)
        buckets = build_relative_position(positions, positions, bucket_size=cfg.position_buckets,
                                          max_position=model.encoder.max_relative_positions).squeeze(0)
        offsets = torch.cat((buckets[1:, 0].flip(0), buckets[0]))
        relative = model.encoder.get_rel_embedding()
        attention = ShiftedAttention if fixed_shifts else Attention
        self.layers = nn.ModuleList(attention(block, relative, offsets) for block in model.encoder.layer)

    @torch.no_grad()
    def ready_scores(self, passages):
        """Attention.center_keys and then Attention.even_out in every block,
        over the words of these passages: (word_rows, attn_bias, live) of
        each. No state changes. Returns the spans of center_keys."""
        seen = [([], [], []) for _ in self.layers]
        for word_rows, attn_bias, live in passages:
            kept = live[0, :, 0] > 0
            x = self.embedding_norm(word_rows) * live[..., :word_rows.shape[-1]]
            for layer, lists in zip(self.layers, seen):
                q, k, scores = layer.scores(x, attn_bias, live[..., :layer.heads * x.shape[1]])
                for rows, values in zip(lists, (q[0], k[0], scores[0].amax(-1))):
                    rows.append(values[:, kept])
                x = layer(x, attn_bias, live)
        spans = []
        for layer, lists in zip(self.layers, seen):
            queries, keys, best = (torch.cat(rows, 1) for rows in lists)
            keys, span = layer.center_keys(queries, keys, best)
            layer.even_out(queries, keys)
            spans.append(span)
        return spans

    def forward(self, word_rows, attn_bias, live):
        x = self.embedding_norm(word_rows) * live[..., :word_rows.shape[-1]]
        for layer in self.layers:
            x = layer(x, attn_bias, live)
        return x
