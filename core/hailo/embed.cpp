/* SPDX-License-Identifier: Apache-2.0
 *
 * embed.h's model and session. The attention bias is the HEF's own
 * convention and never leaves this file: 0 for a key the mask keeps and
 * MASKED for one it drops, the same value for every head and every query,
 * laid out [query, head * key] as the HEF takes it. A HEF compiled with
 * one row of keys, [head * key], has the device repeat it over the
 * queries; an older one takes every query's row.
 */

#include "embed.h"
#include "callback_image.h"
#include "frame_reservations.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cerrno>

namespace turbo_hailo {

namespace {

/* The bias for a dropped key: the value the HEF was calibrated with.
 * exp(-100) underflows to 0 in the softmax, as the upstream model's
 * dtype minimum does. */
constexpr float MASKED = -100.f;

/* The batch the model is configured with: on a HEF of several contexts the
 * device runs up to this many frames through each context before it loads
 * the next, so the cost of a switch is shared by the burst. With HailoRT's
 * scheduler it is the most frames run at once, not a number a run waits
 * for: a single frame runs alone. 32 is the largest HailoRT configures
 * all-MiniLM-L6-v2's HEF with on the Hailo-10H; docs/hailo.md has what
 * each burst gives. */
constexpr uint16_t BURST = 32;

/* How long a frame may take before the run gives up on the device. */
constexpr std::chrono::milliseconds FRAME_TIMEOUT{10000};

Failure fail(int32_t code, std::string message, uint32_t field = 0) {
    Failure f;
    f.code = code;
    f.message = std::move(message);
    f.field = field;
    return f;
}

Failure hailort_failed(hailo_status s, const std::string &what) {
    const char *m = hailo_get_status_message(s);
    return fail(TURBO_E_RUNTIME, what + ": " + (m ? m : "unknown status") + " (" + std::to_string((int)s) + ")");
}

/* Whether a completion with this status means HailoRT no longer touches the
 * frame's buffers. HAILO_STREAM_ABORT is delivered only after the frame's vDMA
 * channels were disabled and its pending transfers canceled; on Hailo-10H the
 * server has read the inputs before it runs the frame and sends outputs only
 * on success. HAILO_STREAM_NOT_ACTIVATED is a transfer refused before launch.
 * Other failures, such as HAILO_COMMUNICATION_CLOSED from a lost connection,
 * can come while a transfer is still queued. */
bool frame_released(hailo_status s) {
    return s == HAILO_SUCCESS || s == HAILO_STREAM_ABORT || s == HAILO_STREAM_NOT_ACTIVATED;
}

/* The longest frame timeout TURBO_HAILO_FRAME_TIMEOUT_MS may set: ten
 * minutes, far inside what a deadline on the steady clock can hold. */
constexpr unsigned long MAX_FRAME_TIMEOUT_MS = 600000;

/* FRAME_TIMEOUT, or TURBO_HAILO_FRAME_TIMEOUT_MS, read when a session is
 * made: a whole number of ms from 0 to MAX_FRAME_TIMEOUT_MS, and anything
 * else refuses the session. A test sets 0, so a frame genuinely does not
 * come back in time on a device that answers, to reach what a device that
 * stopped answering leaves (core/tests/hailo_release.rs). */
Failure frame_timeout(std::chrono::milliseconds &out) {
    const char *v = std::getenv("TURBO_HAILO_FRAME_TIMEOUT_MS");
    out = FRAME_TIMEOUT;
    if (!v) return {};
    bool digits = *v != '\0';
    for (const char *c = v; *c; c++) digits = digits && *c >= '0' && *c <= '9';
    errno = 0;
    char *end = nullptr;
    const unsigned long ms = digits ? std::strtoul(v, &end, 10) : 0;
    if (!digits || errno == ERANGE || *end || ms > MAX_FRAME_TIMEOUT_MS)
        return fail(TURBO_E_INVALID_ARGUMENT, std::string("TURBO_HAILO_FRAME_TIMEOUT_MS is ") + v +
                                                  ": a whole number of ms from 0 to " +
                                                  std::to_string(MAX_FRAME_TIMEOUT_MS));
    out = std::chrono::milliseconds{(long long)ms};
    return {};
}

/* A stream's layout and its one quantization, or why the HEF's stream is
 * not one this model can use. */
template <typename S> Failure describe(S &stream, const std::string &name, size_t elements, Stream &out, uint32_t fixed_seq = 0) {
    if (elements == 0) return fail(TURBO_E_BUNDLE_INVALID, "empty hef stream " + name);
    if (fixed_seq) {
        const auto shape = stream.shape();
        if (shape.height != 1 || shape.width != fixed_seq || shape.features != elements / fixed_seq)
            return fail(TURBO_E_BUNDLE_INVALID, "unexpected DeBERTa stream layout for " + name);
    }
    out.name = name;
    out.frame_bytes = stream.get_frame_size();
    if (out.frame_bytes != elements && out.frame_bytes != 2 * elements)
        return fail(TURBO_E_BUNDLE_INVALID, "hef stream " + name + ": " + std::to_string(out.frame_bytes) +
                                                " bytes a frame, not " + std::to_string(elements) +
                                                " elements of 8 or 16 bits");
    out.element_bytes = out.frame_bytes / elements;
    const auto q = stream.get_quant_infos();
    if (q.size() != 1)
        return fail(TURBO_E_BUNDLE_INVALID,
                    "hef stream " + name + ": " + std::to_string(q.size()) + " quantizations, not one per stream");
    out.scale = q[0].qp_scale;
    out.zero_point = q[0].qp_zp;
    if (!(out.scale > 0.f))
        return fail(TURBO_E_BUNDLE_INVALID, "hef stream " + name + ": quantization scale " + std::to_string(out.scale));
    return {};
}

/* x in the stream's integer type, rounded to nearest and held to its range. */
inline uint16_t quantize(const Stream &s, float x) {
    const float hi = s.element_bytes == 2 ? 65535.f : 255.f;
    return static_cast<uint16_t>(std::fmin(hi, std::fmax(0.f, std::nearbyint(x / s.scale + s.zero_point))));
}

inline void put(const Stream &s, uint8_t *frame, size_t i, float x) {
    const uint16_t v = quantize(s, x);
    if (s.element_bytes == 2) {
        std::memcpy(frame + 2 * i, &v, 2);
    } else {
        frame[i] = (uint8_t)v;
    }
}

inline float get(const Stream &s, const uint8_t *frame, size_t i) {
    float q;
    if (s.element_bytes == 2) {
        uint16_t u;
        std::memcpy(&u, frame + 2 * i, 2);
        q = u;
    } else {
        q = frame[i];
    }
    return (q - s.zero_point) * s.scale;
}

} // namespace

std::optional<Execution> execution_mode(bool hailo10h, const char *scheduler_burst) {
    if (!hailo10h) return Execution::Standard;
    if (!scheduler_burst) return Execution::Scheduled10H32;
    if (std::strcmp(scheduler_burst, "direct") == 0) return Execution::Direct10H;
    if (std::strcmp(scheduler_burst, "1") == 0) return Execution::Scheduled10H1;
    if (std::strcmp(scheduler_burst, "32") == 0) return Execution::Scheduled10H32;
    return std::nullopt;
}

const char *execution_name(Execution mode) {
    switch (mode) {
    case Execution::Standard: return "";
    case Execution::Direct10H: return "verified-direct";
    case Execution::Scheduled10H1: return "verified-burst-1";
    case Execution::Scheduled10H32: return "verified-burst-32";
    }
    return "";
}

uint16_t execution_burst(Execution mode) {
    return (mode == Execution::Direct10H || mode == Execution::Scheduled10H1) ? 1 : BURST;
}

Failure Model::load(hailort::VDevice &vdevice, const ModelDesc &desc, std::recursive_mutex &runs,
                    FrameReservations &frames, Execution mode, bool reclaims_refusals, std::unique_ptr<Model> &out) {
    std::lock_guard<std::recursive_mutex> g(runs);
    std::unique_ptr<Model> m(new Model(runs, frames));
    m->desc_ = desc;
    m->mode_ = mode;
    m->reclaims_refusals_ = reclaims_refusals && mode == Execution::Standard;
    auto infer = vdevice.create_infer_model(hailort::MemoryView::create_const(desc.hef, desc.hef_bytes));
    if (!infer) return hailort_failed(infer.status(), "create_infer_model");
    m->infer_ = infer.release();
    const auto &inputs = m->infer_->get_input_names();
    const auto &outputs = m->infer_->get_output_names();
    if (inputs.size() != (desc.token_live ? 3u : 2u) || outputs.size() != 1)
        return fail(TURBO_E_BUNDLE_INVALID, "the hef has " + std::to_string(inputs.size()) + " inputs and " +
                                                std::to_string(outputs.size()) +
                                                " outputs for this encoder family");
    const size_t rows = (size_t)desc.seq * desc.hidden, bias = (size_t)desc.seq * desc.heads * desc.seq;
    // The inputs are told apart by the names the compiler gives them in the
    // order the graph declares them (bundle/hailo/hef_compile.py): the rows
    // [seq, hidden] first, then the bias [seq, heads * seq] or one row of it. Their sizes
    // alone do not tell them apart when heads * seq is hidden (MiniLM at 32
    // tokens), so each is checked against the size its name implies.
    for (const auto &name : inputs) {
        const auto ends = [&](const std::string &tail) {
            return name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
        };
        const bool is_rows = ends("/input_layer1"), is_bias = ends("/input_layer2");
        const bool is_live = desc.token_live && ends("/input_layer3");
        if (!is_rows && !is_bias && !is_live)
            return fail(TURBO_E_BUNDLE_INVALID, "unexpected HEF input " + name);
        auto in = m->infer_->input(name);
        if (!in) return hailort_failed(in.status(), "input " + name);
        // One live flag per token, repeated across the lanes used by the
        // embedding mask and the [heads, query, key] relative attention mask.
        size_t elements = is_live ? std::max(rows, bias) : (is_rows ? rows : bias);
        // A BERT HEF takes the bias for every query, or one row of keys the
        // device repeats over the queries (bundle/hailo/hef_compile.py).
        // The frame's size says which, at 8 or 16 bits an element.
        const size_t row_bias = (size_t)desc.heads * desc.seq;
        if (is_bias && !desc.token_live && desc.seq > 2) {
            const size_t frame = in->get_frame_size();
            if (frame == row_bias || frame == 2 * row_bias) elements = row_bias;
        }
        Failure e = describe(*in, name, elements, is_live ? m->live_ : (is_rows ? m->rows_ : m->bias_),
                             desc.token_live ? desc.seq : 0);
        if (e) return e;
    }
    if (m->rows_.name.empty() || m->bias_.name.empty() || (desc.token_live && m->live_.name.empty()))
        return fail(TURBO_E_BUNDLE_INVALID, "missing a required encoder HEF input");
    auto o = m->infer_->output(outputs[0]);
    if (!o) return hailort_failed(o.status(), "output " + outputs[0]);
    Failure e = describe(*o, outputs[0], rows, m->hidden_, desc.token_live ? desc.seq : 0);
    if (e) return e;
    m->burst_ = configure_burst(*m->infer_, mode);
    auto configured = m->infer_->configure();
    if (!configured) return hailort_failed(configured.status(), "configure");
    m->configured_.reset(new hailort::ConfiguredInferModel(configured.release()));
    auto queue = m->configured_->get_async_queue_size();
    if (!queue) return hailort_failed(queue.status(), "get_async_queue_size");
    m->queue_ = (uint32_t)*queue;
    out = std::move(m);
    return {};
}

Model::~Model() {
    std::lock_guard<std::recursive_mutex> g(runs_);
    configured_.reset();
    infer_.reset();
}

bool Frame::resize(size_t bytes, size_t allocation) {
    p.reset(static_cast<uint8_t *>(std::aligned_alloc(FRAME_ALIGN, allocation)));
    if (!p) return false;
    std::memset(p.get(), 0, allocation);
    allocated = allocation;
    n = bytes;
    return true;
}

Failure Session::create(Model &model, uint32_t max_batch, uint32_t max_seq, uint32_t max_ranges,
                        std::unique_ptr<Session> &out) {
    std::lock_guard<std::recursive_mutex> g(model.runs());
    if (model.hidden().frame_bytes == 0) return fail(TURBO_E_BUNDLE_INVALID, "empty Hailo output frame");
    if (max_seq > model.desc().seq)
        return fail(TURBO_E_UNSUPPORTED_OPTION,
                    "max_seq " + std::to_string(max_seq) + " is over the hef's " + std::to_string(model.desc().seq),
                    2);
    std::unique_ptr<Session> s(new Session());
    // Even a partially constructed session releases its bindings under the device lock.
    s->model_ = &model;
    if (Failure f = frame_timeout(s->frame_timeout_)) return f;
    static char image_anchor;
    static const bool resident = keep_callback_image(&image_anchor);
    if (!resident) return fail(TURBO_E_RUNTIME, "cannot retain the Hailo callback library");
    // Up to two bursts, capped by the SDK queue and the session batch.
    const uint32_t slots = std::max(1u, std::min({2 * model.burst(), model.queue(), std::max(max_batch, 2u)}));
    const std::array<size_t, 4> sizes{model.rows().frame_bytes, model.bias().frame_bytes,
                                     model.desc().token_live ? model.live().frame_bytes : size_t{0}, model.hidden().frame_bytes};
    std::array<size_t, 4> allocations{};
    // The window grows with max_batch, field 1. A model without the live
    // stream allocates no buffer for it, so it charges no window block.
    bool fits;
    if (model.desc().token_live) {
        fits = model.frames().window_allocations(slots, sizes, allocations);
    } else {
        std::array<size_t, 3> three;
        fits = model.frames().window_allocations(
            slots, std::array<size_t, 3>{sizes[0], sizes[1], sizes[3]}, three);
        if (fits) allocations = {three[0], three[1], 0, three[2]};
    }
    if (!fits)
        return fail(TURBO_E_UNSUPPORTED_OPTION,
                    "Hailo session window of " + std::to_string(slots) + " frame sets (streams of " +
                        std::to_string(sizes[0]) + ", " + std::to_string(sizes[1]) + ", " + std::to_string(sizes[2]) +
                        ", " + std::to_string(sizes[3]) +
                        " bytes, each aligned to " + std::to_string(FRAME_ALIGN) + ") exceeds the limit of " +
                        std::to_string(FRAME_LIMIT) + " frame sets and " + std::to_string(FRAME_BYTE_LIMIT) + " bytes",
                    1);
    s->max_batch_ = max_batch;
    s->max_seq_ = max_seq;
    s->max_ranges_ = max_ranges;
    s->ranges_.reserve(max_ranges);
    s->ids_.resize((size_t)max_batch * max_seq);
    s->mask_.resize((size_t)max_batch * max_seq);
    s->sum_.resize(model.desc().hidden);
    if (model.verify()) s->first_frame_.resize(model.hidden().frame_bytes);
    for (uint32_t i = 0; i < slots; i++) {
        s->slots_.emplace_back(new Slot());
        Slot &slot = *s->slots_.back();
        auto &frames = *slot.buffers;
        if (!frames.rows.resize(sizes[0], allocations[0]) || !frames.bias.resize(sizes[1], allocations[1]) ||
            (model.desc().token_live && !frames.live.resize(sizes[2], allocations[2])) ||
            !frames.hidden.resize(sizes[3], allocations[3]))
            return fail(TURBO_E_OUT_OF_MEMORY, "a frame's memory", 0);
        auto b = model.configured().create_bindings();
        if (!b) return hailort_failed(b.status(), "create_bindings");
        slot.bindings.emplace(b.release());
        hailo_status st = slot.bindings->input(model.rows().name)->set_buffer(
            hailort::MemoryView(frames.rows.data(), frames.rows.size()));
        if (st == HAILO_SUCCESS)
            st = slot.bindings->input(model.bias().name)->set_buffer(
                hailort::MemoryView(frames.bias.data(), frames.bias.size()));
        if (st == HAILO_SUCCESS && model.desc().token_live)
            st = slot.bindings->input(model.live().name)->set_buffer(
                hailort::MemoryView(frames.live.data(), frames.live.size()));
        if (st == HAILO_SUCCESS)
            st = slot.bindings->output(model.hidden().name)->set_buffer(
                hailort::MemoryView(frames.hidden.data(), frames.hidden.size()));
        if (st != HAILO_SUCCESS) return hailort_failed(st, "set_buffer");
    }
    out = std::move(s);
    return {};
}

Failure Session::write(const Rows &r) {
    if (unusable_)
        return fail(TURBO_E_INVALID_STATE, broken_.empty() ? "a Hailo run failed; release the session" : broken_);
    written_ = false;
    by_ranges_ = false;
    ranges_.clear();
    if (r.types) {
        for (uint32_t b = 0; b < r.batch; b++)
            for (uint32_t t = 0; t < r.seq; t++)
                if (r.types[(size_t)b * r.row_stride + t] != 0)
                    return fail(TURBO_E_UNSUPPORTED_OPTION,
                                "token type " + std::to_string(r.types[(size_t)b * r.row_stride + t]) + " in row " +
                                    std::to_string(b) + ": this hef computes token type 0 only");
    }
    rows_ = r;
    for (uint32_t b = 0; b < r.batch; b++) {
        std::memcpy(&ids_[(size_t)b * max_seq_], r.ids + (size_t)b * r.row_stride, (size_t)r.seq * 4);
        std::memcpy(&mask_[(size_t)b * max_seq_], r.mask + (size_t)b * r.row_stride, (size_t)r.seq * 4);
    }
    rows_.ids = rows_.mask = rows_.types = nullptr;   // the copies are read from here on
    written_ = true;
    return {};
}

Failure Session::write_ranges(const Rows &r, const turbo_token_range *ranges, uint32_t count) {
    Failure f = write(r);
    if (f) return f;
    // The rows are kept; the write stands only once the ranges are.
    written_ = false;
    if (r.pooling != TURBO_POOLING_MEAN)
        return fail(TURBO_E_UNSUPPORTED_OPTION,
                    "pooling " + std::to_string(r.pooling) + ": a range is pooled by the mean alone", 5);
    if (count == 0) return fail(TURBO_E_INVALID_ARGUMENT, "a write of ranges holds at least one");
    if (count > max_ranges_)
        return fail(TURBO_E_CAPACITY, std::to_string(count) + " ranges are over the session's max_ranges " +
                                          std::to_string(max_ranges_));
    // The core checks each range as turbo.h says. They are checked again
    // here because pooling indexes the session's rows by them, and a range
    // without a live token would be a mean over nothing.
    for (uint32_t i = 0; i < count; i++) {
        const turbo_token_range &g = ranges[i];
        if (g.row >= r.batch || g.start >= g.end || g.end > r.seq)
            return fail(TURBO_E_INVALID_ARGUMENT, "range " + std::to_string(i) + " is row " + std::to_string(g.row) +
                                                      " columns [" + std::to_string(g.start) + ", " +
                                                      std::to_string(g.end) + "), outside " +
                                                      std::to_string(r.batch) + " rows of " + std::to_string(r.seq) +
                                                      " tokens");
        const int32_t *mask = &mask_[(size_t)g.row * max_seq_];
        if (std::find(mask + g.start, mask + g.end, 1) == mask + g.end)
            return fail(TURBO_E_INVALID_ARGUMENT, "range " + std::to_string(i) + " has no token with mask 1");
    }
    ranges_.assign(ranges, ranges + count);
    by_ranges_ = true;
    written_ = true;
    return {};
}

/* Row row's frame: each token's word row, quantized as it is written, the
 * pad id's row past the written length, and the bias from the mask. */
void Session::fill(Slot &slot, uint32_t row) {
    auto &frames = *slot.buffers;
    const ModelDesc &d = model_->desc();
    const Stream &rs = model_->rows(), &bs = model_->bias();
    const int32_t *ids = &ids_[(size_t)row * max_seq_];
    const int32_t *mask = &mask_[(size_t)row * max_seq_];
    for (uint32_t t = 0; t < rows_.seq; t++) {
        const float *w = d.word_table + (size_t)ids[t] * d.hidden;
        for (uint32_t h = 0; h < d.hidden; h++) put(rs, frames.rows.data(), (size_t)t * d.hidden + h, w[h]);
    }
    // Padding repeats the first word row. Copy its quantized bytes, as a
    // short request can leave most of a fixed window unused.
    const size_t row_bytes = (size_t)d.hidden * rs.element_bytes;
    for (uint32_t t = rows_.seq; t < d.seq; ++t)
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

Session::~Session() {
    std::lock_guard<std::recursive_mutex> g(model_->runs());
    for (auto &slot : slots_) {
        if (!slot) continue;
        if (slot->ticket) model_->frames().retire(slot->ticket);
        slot->job.detach();
    }
    slots_.clear();
}

Failure Session::run(float *out, uint64_t &h2d, uint64_t &d2h) {
    std::lock_guard<std::recursive_mutex> g(model_->runs());
    if (unusable_)
        return fail(TURBO_E_INVALID_STATE, broken_.empty() ? "a Hailo run failed; release the session" : broken_);
    if (!written_) return fail(TURBO_E_INVALID_STATE, "the hailo session has no rows written since its last run");
    written_ = false;
    h2d = d2h = 0;
    auto &cm = model_->configured();
    auto cleanup = [](hailort::ConfiguredInferModel *active) noexcept {
        try {
            (void)active->deactivate();
        } catch (...) {
            // Preserve the primary failure if deactivation also throws.
        }
    };
    std::unique_ptr<hailort::ConfiguredInferModel, decltype(cleanup)> activation(nullptr, cleanup);
    if (model_->direct()) {
        const hailo_status st = cm.activate();
        if (st != HAILO_SUCCESS) return hailort_failed(st, "activate");
        activation.reset(&cm);
    }
    // Arm before submitting work so an exception cannot leave a live slot
    // in a session that accepts another run.
    unusable_ = true;
    // Up to slots_.size() frames in flight: each slot is filled again as
    // soon as its frame comes back.
    Failure failed;
    auto fault = [&](Failure f) {
        if (!failed) failed = f;
        broken_ = "a frame failed on the device (" + f.message + "); release the session";
    };
    // On Hailo-10H even a successful callback can deliver a changed frame.
    // Submit identical pairs and consume in submission order, including the
    // tail of the ring. One saved frame suffices even with a one-slot queue.
    const uint32_t copies = model_->verify() ? 2 : 1;
    auto finish = [&](uint64_t frame) {
        Slot &s = *slots_[frame % slots_.size()];
        if (!s.busy) return;
        const hailo_status st = s.job.wait(frame_timeout_);
        if (st != HAILO_SUCCESS) {
            // The device may still own this slot's memory: it stays busy,
            // and the session is not used again.
            fault(hailort_failed(st, "frame " + std::to_string(s.row)));
            return;
        }
        // Waiting confirms callback delivery. The callback carries the inference result.
        const hailo_status completion = s.completion->load();
        if (completion != HAILO_SUCCESS) {
            fault(hailort_failed(completion, "frame " + std::to_string(s.row)));
            return;
        }
        s.ticket = 0;
        s.busy = false;
        const auto &hidden = s.buffers->hidden;
        d2h += hidden.size();
        if (copies == 2) {
            if (hidden.size() != first_frame_.size()) {
                fault(fail(TURBO_E_RUNTIME, "Hailo-10H output frame size changed"));
                return;
            }
            if (frame % 2 == 0) {
                std::memcpy(first_frame_.data(), hidden.data(), hidden.size());
                return;
            }
            if (std::memcmp(first_frame_.data(), hidden.data(), hidden.size()) != 0 ||
                std::all_of(first_frame_.begin(), first_frame_.end(), [](uint8_t x) { return x == 0; })) {
                fault(fail(TURBO_E_RUNTIME, "Hailo-10H output verification failed for row " + std::to_string(s.row)));
                return;
            }
        }
        pool(s, out);
    };
    const uint64_t frames = uint64_t(rows_.batch) * copies;
    uint64_t completed = 0;
    for (uint64_t frame = 0; frame < frames && !failed; frame++) {
        Slot &s = *slots_[frame % slots_.size()];
        if (s.busy) finish(completed++);
        if (failed) break;
        fill(s, static_cast<uint32_t>(frame / copies));
        // Different initial bytes expose untouched output on repeated transfers.
        if (copies == 2)
            std::memset(s.buffers->hidden.data(), frame % 2 ? 0x55 : 0xaa, s.buffers->hidden.size());
        hailo_status st = cm.wait_for_async_ready(FRAME_TIMEOUT);
        if (st != HAILO_SUCCESS) {
            fault(hailort_failed(st, "wait_for_async_ready"));
            break;
        }
        const auto &buffers = s.buffers;
        s.ticket = model_->frames().reserve(
            buffers, {buffers->rows.allocated, buffers->bias.allocated, buffers->live.allocated, buffers->hidden.allocated});
        if (!s.ticket) {
            fault(fail(TURBO_E_RUNTIME, "the Hailo device frame budget is full; release the session"));
            break;
        }
        // The callback gives the frame's buffers back to the device budget
        // when HailoRT is done with them: on success, and on a frame canceled
        // after its channels stopped (HAILO_STREAM_ABORT) or refused before
        // transfer (HAILO_STREAM_NOT_ACTIVATED). Any other status, or no
        // callback, may leave a transfer live, so the buffers stay charged.
        s.completion->store(HAILO_UNINITIALIZED);
        auto job = cm.run_async(*s.bindings, [frames = &model_->frames(), ticket = s.ticket, completion = s.completion](
                                   const hailort::AsyncInferCompletionInfo &info) {
            if (frame_released(info.status)) frames->complete(ticket);
            completion->store(info.status);
        });
        if (!job) {
            // A local scheduled Hailo-8 reports queue full before retaining
            // the frame. Other errors can leave its output queued if
            // notification fails. Behind HailoRT's server (Hailo-10H, a
            // Hailo-15, an ethernet device) even queue full can follow a
            // partial transfer, so only reclaims_refusals gives it back.
            if (model_->reclaims_refusals() && job.status() == HAILO_QUEUE_IS_FULL) {
                model_->frames().complete(s.ticket);
                s.ticket = 0;
            }
            fault(hailort_failed(job.status(), "run_async"));
            break;
        }
        s.job = job.release();
        s.busy = true;
        h2d += s.buffers->rows.size() + s.buffers->bias.size() + s.buffers->live.size();
    }
    // Stop waiting after the first failure. Session release detaches the
    // remaining jobs while their buffers stay reserved for completion.
    while (!failed && completed < frames) finish(completed++);
    if (activation && !failed) {
        const hailo_status st = activation.release()->deactivate();
        if (st != HAILO_SUCCESS) fault(hailort_failed(st, "deactivate"));
    }
    if (!failed) unusable_ = false;
    return failed;
}

} // namespace turbo_hailo
