/* SPDX-License-Identifier: Apache-2.0
 *
 * The host's side of a session's frames (embed.h): a frame's memory, the
 * rows and the bias written into it, and the vectors pooled from the hidden
 * states it comes back with. The attention bias is the HEF's own
 * convention and never leaves this file: 0 for a key the mask keeps and
 * MASKED for one it drops, the same value for every head and every query,
 * laid out [query, head * key] as the HEF takes it. A HEF compiled with
 * one row of keys, [head * key], has the device repeat it over the
 * queries; an older one takes every query's row.
 */

#include "embed.h"
#include "frame_reservations.h"
#include "quantize.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace turbo_hailo {

namespace {

/* The bias for a dropped key: the value the HEF was calibrated with.
 * exp(-100) underflows to 0 in the softmax, as the upstream model's
 * dtype minimum does. */
constexpr float MASKED = -100.f;

} // namespace

bool Frame::resize(size_t bytes, size_t allocation) {
    p.reset(static_cast<uint8_t *>(std::aligned_alloc(FRAME_ALIGN, allocation)));
    if (!p) return false;
    std::memset(p.get(), 0, allocation);
    allocated = allocation;
    n = bytes;
    return true;
}

/* Row row's frame: each token's word row, quantized as it is written, and
 * the bias from the mask. Past the row's last kept token the frame repeats
 * its first word row, never the ids that pad the row to the batch's longest:
 * a dropped key can keep a small share of an 8-bit softmax, so a text's
 * vector would depend on what it is batched with. hef_compile.py calibrates
 * on the same rows. */
void Session::fill(Slot &slot, uint32_t row, const float *previous) {
    auto &frames = *slot.buffers;
    const ModelDesc &d = model_->desc();
    const Stream &rs = model_->rows(), &bs = model_->bias();
    const int32_t *ids = &ids_[(size_t)row * max_seq_];
    const int32_t *mask = &mask_[(size_t)row * max_seq_];
    // The suffix consumes every prefix state, including the padding.
    uint32_t end = previous ? d.seq : rows_.seq;
    while (!previous && end > 1 && !mask[end - 1]) end--;
    for (uint32_t t = 0; t < end; t++) {
        const float *w = previous ? previous + (size_t)t * d.hidden : d.word_table + (size_t)ids[t] * d.hidden;
        for (uint32_t h = 0; h < d.hidden; h++) put(rs, frames.rows.data(), (size_t)t * d.hidden + h, w[h]);
    }
    // Copy the first row's quantized bytes, as a short text can leave most
    // of a fixed window unused.
    const size_t row_bytes = (size_t)d.hidden * rs.element_bytes;
    for (uint32_t t = end; t < d.seq; ++t)
        std::memcpy(frames.rows.data() + t * row_bytes, frames.rows.data(), row_bytes);
    if (d.token_live) {
        const Stream &ls = model_->live();
        const size_t lanes = std::max<size_t>(d.hidden, (size_t)d.heads * d.seq);
        const uint16_t flag[] = {quantize(ls, 0.f), quantize(ls, 1.f)};
        for (uint32_t t = 0; t < d.seq; ++t) {
            const auto value = flag[t < rows_.seq && mask[t]];
            uint8_t *dst = frames.live.data() + t * lanes * ls.element_bytes;
            if (ls.element_bytes == 1) std::memset(dst, static_cast<uint8_t>(value), lanes);
            else std::fill_n(reinterpret_cast<uint16_t *>(dst), lanes, value);
        }
    }
    const size_t keys = (size_t)d.heads * d.seq;
    for (uint32_t k = 0; k < d.seq; k++) {
        const float v = (k < rows_.seq && mask[k]) ? 0.f : MASKED;
        put(bs, frames.bias.data(), k, v);
    }
    const size_t head_bytes = (size_t)d.seq * bs.element_bytes;
    for (uint32_t head = 1; head < d.heads; ++head)
        std::memcpy(frames.bias.data() + head * head_bytes, frames.bias.data(), head_bytes);
    // Every query sees the same keys: the first query's bias, copied as
    // many times as the HEF's frame holds a row (once, or once a query).
    const size_t line = keys * bs.element_bytes;
    const size_t queries = bs.frame_bytes / line;
    for (size_t q = 1; q < queries; q++) std::memcpy(frames.bias.data() + q * line, frames.bias.data(), line);
    slot.row = row;
}

/* The vectors the slot's frame holds, pooled from its hidden states, cut to
 * output_dim, and normalized, into out. After write, the frame's row's
 * vector at the row's index. After write_ranges, the vector of every range
 * of the frame's row at the range's index: frames come back in any order,
 * so a range's place in the output is its place in the list, never its
 * row. */
void Session::pool(const Slot &slot, float *out) {
    const ModelDesc &d = model_->desc();
    const Stream &hs = model_->hidden();
    const int32_t *mask = &mask_[(size_t)slot.row * max_seq_];
    const uint32_t dim = rows_.output_dim;
    if (by_ranges_) {
        for (size_t i = 0; i < ranges_.size(); i++) {
            const turbo_token_range &g = ranges_[i];
            if (g.row != slot.row) continue;
            mean(slot, mask, g.start, g.end);
            put_vector(out + i * dim);
        }
        return;
    }
    if (rows_.pooling == TURBO_POOLING_MEAN) {
        mean(slot, mask, 0, rows_.seq);
    } else {
        uint32_t t = 0;
        if (rows_.pooling == TURBO_POOLING_LAST)
            for (uint32_t i = 0; i < rows_.seq; i++)
                if (mask[i]) t = i;
        for (uint32_t h = 0; h < d.hidden; h++) sum_[h] = get(hs, slot.buffers->hidden.data(), (size_t)t * d.hidden + h);
    }
    put_vector(out + (size_t)slot.row * dim);
}

/* The mean of the frame's hidden states over the columns [start, end) whose
 * mask is 1, into sum_. The tokens are summed in column order, so a row and
 * a range over the same columns give the same bits. */
void Session::mean(const Slot &slot, const int32_t *mask, uint32_t start, uint32_t end) {
    const ModelDesc &d = model_->desc();
    const Stream &hs = model_->hidden();
    std::fill(sum_.begin(), sum_.end(), 0.0);
    uint32_t live = 0;
    for (uint32_t t = start; t < end; t++) {
        if (!mask[t]) continue;
        live++;
        for (uint32_t h = 0; h < d.hidden; h++) sum_[h] += get(hs, slot.buffers->hidden.data(), (size_t)t * d.hidden + h);
    }
    for (double &v : sum_) v /= live;
}

/* sum_ cut to output_dim and normalized as the rows say, into dst as F32. */
void Session::put_vector(float *dst) {
    const uint32_t dim = rows_.output_dim;
    double scale = 1.0;
    if (rows_.normalize == TURBO_NORMALIZE_L2) {
        double n = 0;
        for (uint32_t h = 0; h < dim; h++) n += sum_[h] * sum_[h];
        scale = 1.0 / std::fmax(std::sqrt(n), 1e-12);
    }
    for (uint32_t h = 0; h < dim; h++) dst[h] = (float)(sum_[h] * scale);
}

} // namespace turbo_hailo
