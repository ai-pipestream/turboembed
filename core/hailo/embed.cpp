/* SPDX-License-Identifier: Apache-2.0
 *
 * embed.h's model and session: the HEF configured and checked, and the
 * session's window of frames, its writes and its run. The host's work on
 * each frame, the fill and the pooling, is frames.cpp.
 */

#include "embed.h"
#include "callback_image.h"
#include "frame_reservations.h"
#include "quantize.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <functional>
#include <system_error>

namespace turbo_hailo {

namespace {

/* The batch the model is configured with: on a HEF of several contexts the
 * device runs up to this many frames through each context before it loads
 * the next, so the cost of a switch is shared by the burst. With HailoRT's
 * scheduler it is the most frames in one pass, and a run says how many to wait
 * for (Model::gather). 32 is the largest HailoRT configures
 * all-MiniLM-L6-v2's HEF with on the Hailo-10H; docs/hailo.md has what
 * each burst gives. */
constexpr uint16_t BURST = 32;

/* How long a frame may take before the run gives up on the device. */
constexpr std::chrono::milliseconds FRAME_TIMEOUT{10000};

/* The heap allocations made here on this thread, for a run's host_allocs. */
thread_local uint32_t host_allocs;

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

/* Has count threads at the same moment, and ends them. Throws
 * std::system_error if the process cannot have as many. */
void try_threads(size_t count) {
    struct Held {
        std::mutex gate;
        std::vector<std::thread> threads;
        Held() { gate.lock(); }
        ~Held() {
            gate.unlock();
            for (auto &t : threads) t.join();
        }
    } held;
    held.threads.reserve(count);
    while (held.threads.size() < count)
        held.threads.emplace_back([&held] { std::lock_guard<std::mutex> wait(held.gate); });
    host_allocs += 1 + count;
}

} // namespace

void FrameReservations::keep(std::unique_ptr<Configured> model) {
    std::lock_guard<std::mutex> lock(mutex_);
    model->next = std::move(kept_);
    kept_ = std::move(model);
}

Release::Release(FrameReservations &frames, hailort::Device *chip)
    : frames_(frames), chip_(chip), thread_([this] { work(); }) {}

Release::~Release() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ended_ = true;
    }
    news_.notify_all();
    thread_.join();
}

hailo_status Release::ask() noexcept {
    try {
        return chip_->core_identify().status();
    } catch (...) {
        return HAILO_INTERNAL_FAILURE;
    }
}

bool Release::settle(std::unique_lock<std::mutex> &lock) {
    news_.wait_for(lock, wait_, [this] { return state_ == State::Done || state_ == State::Silent; });
    return state_ == State::Done;
}

void Release::start(std::unique_ptr<Configured> first) {
    std::unique_lock<std::mutex> lock(mutex_);
    going_ = std::move(first);
    state_ = chip_ ? State::Asks : State::Releases;
    news_.notify_all();
    (void)settle(lock);
}

void Release::add(std::unique_ptr<Configured> &model) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!model || (state_ != State::Asks && state_ != State::Silent)) return;
    model->next = std::move(going_);
    going_ = std::move(model);
}

Failure Release::over() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (state_ == State::Silent) {
        const hailo_status answer = ask();
        if (answer != HAILO_SUCCESS) return hailort_failed(answer, "the device does not answer");
        state_ = State::Releases;
        news_.notify_all();
    }
    if (!settle(lock)) return fail(TURBO_E_RUNTIME, "the device still holds the frames of a run that failed");
    return {};
}

void Release::work() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        news_.wait(lock, [this] { return state_ != State::Done || ended_; });
        if (state_ == State::Done) return;
        if (state_ == State::Asks) {
            // HailoRT 4.23.0 asks the chip only once to stop a model, and takes
            // it for stopped whether or not there is an answer. Without one the
            // chip keeps the failed run's state, for which the driver refuses
            // the next frames, and HailoRT waits minutes for the last ones. So
            // ask the processor that would stop it something harmless first.
            lock.unlock();
            const bool answers = ask() == HAILO_SUCCESS;
            lock.lock();
            state_ = answers ? State::Releases : State::Silent;
            news_.notify_all();
        }
        news_.wait(lock, [this] { return state_ == State::Releases || ended_; });
        std::unique_ptr<Configured> m = std::move(going_);
        lock.unlock();
        while (m) {
            std::unique_ptr<Configured> next = std::move(m->next);
            // HailoRT 4.23.0 gives up on frames that do not come back after 10 s
            // for each place of its queue. If the device answers after that, it
            // still calls them back, and on the model. So that model stays.
            try {
                if (chip_) (void)m->model.shutdown();
            } catch (...) {
                // Its frames say whether it can go.
            }
            if (chip_ && *m->frames > 0) frames_.keep(std::move(m));
            m = std::move(next);
        }
        lock.lock();
        state_ = State::Done;
        news_.notify_all();
    }
}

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

Copy copy_of(uint64_t frame, uint32_t rows, uint32_t apart) {
    const auto row = [](uint64_t n) { return static_cast<uint32_t>(n); };
    if (frame < apart) return {row(frame), false};
    if (frame >= 2 * uint64_t(rows) - apart) return {row(frame - rows), true};
    const uint64_t n = frame - apart;
    return n % 2 ? Copy{row(apart + n / 2), false} : Copy{row(n / 2), true};
}

uint16_t execution_burst(Execution mode) {
    return (mode == Execution::Direct10H || mode == Execution::Scheduled10H1) ? 1 : BURST;
}

Failure Model::load(hailort::VDevice &vdevice, const ModelDesc &desc, std::recursive_mutex &runs,
                    std::vector<Model *> &loaded, FrameReservations &frames, Release &release, Execution mode,
                    bool reclaims_refusals, std::unique_ptr<Model> &out) {
    std::lock_guard<std::recursive_mutex> g(runs);
    // As for a run and a new session: HailoRT gets no call for the device before
    // its last failed run is over.
    if (Failure f = release.over()) return f;
    std::unique_ptr<Model> m(new Model(runs, loaded, frames, release));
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
    if (Failure f = m->ready()) return f;
    auto queue = m->configured_->model.get_async_queue_size();
    if (!queue) return hailort_failed(queue.status(), "get_async_queue_size");
    m->queue_ = (uint32_t)*queue;
    for (Model *other : loaded)
        if (m->shares(*other)) ++m->twins_, ++other->twins_;
    loaded.push_back(m.get());
    out = std::move(m);
    return {};
}

Model::~Model() {
    std::lock_guard<std::recursive_mutex> g(runs_);
    loaded_.erase(std::remove(loaded_.begin(), loaded_.end(), this), loaded_.end());
    for (Model *other : loaded_)
        if (twins_ && shares(*other)) --other->twins_;
    configured_.reset();
    infer_.reset();
}

Failure Model::ready() {
    if (Failure f = release_.over()) return f;
    if (configured_) return {};
    if (reclaims_refusals_) {
        // HailoRT 4 starts threads for the model, two for each stream at most,
        // and is built without exceptions. If it cannot start one, the half-made
        // model is never destroyed. Its scheduler goes on counting it, and no
        // model of the HEF is ever the last one again (Release::start).
        try {
            try_threads(2 * (infer_->get_input_names().size() + infer_->get_output_names().size()));
        } catch (const std::system_error &e) {
            return fail(TURBO_E_RUNTIME, std::string("a thread for HailoRT: ") + e.what());
        }
    }
    auto configured = infer_->configure();
    if (!configured) return hailort_failed(configured.status(), "configure");
    configured_.reset(new Configured{infer_, configured.release()});
    gathered_ = 0;
    host_allocs += 2;
    return {};
}

bool Model::shares(const Model &other) const {
    return &other == this || (!direct() && desc_.hef_bytes == other.desc_.hef_bytes &&
                              std::memcmp(desc_.hef, other.desc_.hef, desc_.hef_bytes) == 0);
}

void Model::drop() noexcept {
    // The others have no frame in flight: a run ends with its frames or drops
    // them.
    std::unique_ptr<Configured> first = std::move(configured_);
    for (Model *m : loaded_)
        if (m->configured_ && shares(*m)) {
            m->configured_->next = std::move(first);
            first = std::move(m->configured_);
        }
    release_.start(std::move(first));
    // HailoRT may have closed the streams of a model of another HEF to make room
    // for this one on a silent device, and would not open them again. So those go
    // too.
    for (Model *m : loaded_) release_.add(m->configured_);
}

uint32_t Model::together(uint32_t rows) const {
    return twins_ || (verify() && rows >= burst_) ? 1 : std::min(burst_, rows);
}

Failure Model::gather(uint32_t frames) {
    if (frames == gathered_ || direct()) return {};
    if (!gathered_) {
        // HailoRT heeds the number only with a time to wait, and that is
        // endless. After any other time without a run its scheduler's thread
        // no longer sleeps, and HailoRT 4 leaves a later run's frames waiting
        // for that time. Set later than here, before the first frame, it could
        // lose the wake-up of a frame that was just queued.
        const hailo_status st = configured_->model.set_scheduler_timeout(std::chrono::milliseconds{HAILO_INFINITE});
        if (st != HAILO_SUCCESS) return hailort_failed(st, "set_scheduler_timeout");
    }
    const hailo_status st = configured_->model.set_scheduler_threshold(frames);
    if (st != HAILO_SUCCESS) return hailort_failed(st, "set_scheduler_threshold");
    gathered_ = frames;
    return {};
}

Failure Session::create(Model &model, uint32_t max_batch, uint32_t max_seq, uint32_t max_ranges,
                        std::unique_ptr<Session> &out) {
    std::lock_guard<std::recursive_mutex> g(model.runs());
    if (Failure f = model.ready()) return f;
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
    // Up to two bursts, capped by the SDK queue and the frames of the session's largest run.
    const uint64_t most = std::max<uint64_t>(uint64_t(max_batch) * model.copies(), 2);
    const auto slots = static_cast<uint32_t>(
        std::max<uint64_t>(1, std::min<uint64_t>({2 * model.burst(), model.queue(), most})));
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
    s->sizes_ = sizes;
    s->allocations_ = allocations;
    s->max_batch_ = max_batch;
    s->max_seq_ = max_seq;
    s->max_ranges_ = max_ranges;
    s->ranges_.reserve(max_ranges);
    s->ids_.resize((size_t)max_batch * max_seq);
    s->mask_.resize((size_t)max_batch * max_seq);
    s->sum_.resize(model.desc().hidden);
    if (model.verify())
        s->first_frames_.resize(std::min<size_t>(model.burst(), max_batch) * model.hidden().frame_bytes);
    for (uint32_t i = 0; i < slots; i++) {
        std::unique_ptr<Slot> slot;
        if (Failure f = s->open(slot)) return f;
        s->slots_.push_back(std::move(slot));
    }
    out = std::move(s);
    return {};
}

Failure Session::open(std::unique_ptr<Slot> &out) {
    std::unique_ptr<Slot> slot(new Slot());
    Model &model = *model_;
    auto &frames = *slot->buffers;
    if (!frames.rows.resize(sizes_[0], allocations_[0]) || !frames.bias.resize(sizes_[1], allocations_[1]) ||
        (model.desc().token_live && !frames.live.resize(sizes_[2], allocations_[2])) ||
        !frames.hidden.resize(sizes_[3], allocations_[3]))
        return fail(TURBO_E_OUT_OF_MEMORY, "a frame's memory", 0);
    // The slot, its cell, its buffers and the memory of each.
    host_allocs += model.desc().token_live ? 7 : 6;
    auto b = model.configured().model.create_bindings();
    if (!b) return hailort_failed(b.status(), "create_bindings");
    slot->bindings.emplace(b.release());
    hailo_status st = slot->bindings->input(model.rows().name)->set_buffer(
        hailort::MemoryView(frames.rows.data(), frames.rows.size()));
    if (st == HAILO_SUCCESS)
        st = slot->bindings->input(model.bias().name)->set_buffer(
            hailort::MemoryView(frames.bias.data(), frames.bias.size()));
    if (st == HAILO_SUCCESS && model.desc().token_live)
        st = slot->bindings->input(model.live().name)->set_buffer(
            hailort::MemoryView(frames.live.data(), frames.live.size()));
    if (st == HAILO_SUCCESS)
        st = slot->bindings->output(model.hidden().name)->set_buffer(
            hailort::MemoryView(frames.hidden.data(), frames.hidden.size()));
    if (st != HAILO_SUCCESS) return hailort_failed(st, "set_buffer");
    out = std::move(slot);
    return {};
}

void Session::give_up(Slot &slot) {
    if (slot.ticket) model_->frames().retire(slot.ticket);
    slot.job.detach();
}

Failure Session::write(const Rows &r) {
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

Session::~Session() {
    std::lock_guard<std::recursive_mutex> g(model_->runs());
    for (auto &slot : slots_) give_up(*slot);
    slots_.clear();
}

Failure Session::run(float *out, uint64_t &h2d, uint64_t &d2h, const float *previous, bool all_states) {
    std::lock_guard<std::recursive_mutex> g(model_->runs());
    if (!written_) return fail(TURBO_E_INVALID_STATE, "the hailo session has no rows written since its last run");
    written_ = false;
    h2d = d2h = 0;
    host_allocs = 0;
    if (Failure f = model_->ready()) return f;
    // The slots a failed run left busy get new memory: a callback can still
    // write to the old, if the device did not give the frame back.
    for (auto &slot : slots_) {
        if (!slot->busy) continue;
        std::unique_ptr<Slot> next;
        if (Failure f = open(next)) return f;
        give_up(*slot);
        slot = std::move(next);
    }
    allocs_ = host_allocs;
    auto &cm = model_->configured().model;
    const auto &with_device = model_->configured().frames;
    // Armed before any use, so that an exception leaves nothing behind either.
    auto drop = [](Model *model) noexcept { model->drop(); };
    std::unique_ptr<Model, decltype(drop)> unfinished(model_, drop);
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
    // Up to slots_.size() frames in flight: each slot is filled again as
    // soon as its frame comes back.
    Failure failed;
    auto fault = [&](Failure f) {
        if (!failed) failed = f;
    };
    // On Hailo-10H even a successful callback can deliver a changed frame.
    // Submit every row twice, a pass apart (copy_of), consume in submission
    // order, and keep a row's first output until its second is back.
    const uint32_t copies = model_->copies();
    const uint32_t apart = std::min(model_->burst(), rows_.batch);
    auto finish = [&](uint64_t frame) {
        Slot &s = *slots_[frame % slots_.size()];
        if (!s.busy) return;
        const hailo_status st = s.job.wait(frame_timeout_);
        if (st != HAILO_SUCCESS) {
            // The device may still own this slot's memory: it stays busy,
            // and the next run gives it up.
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
            uint8_t *first = first_frames_.data() + (s.row % apart) * hidden.size();
            if (!s.second) {
                std::memcpy(first, hidden.data(), hidden.size());
                return;
            }
            if (std::memcmp(first, hidden.data(), hidden.size()) != 0 ||
                std::all_of(first, first + hidden.size(), [](uint8_t x) { return x == 0; })) {
                fault(fail(TURBO_E_RUNTIME, "Hailo-10H output verification failed for row " + std::to_string(s.row)));
                return;
            }
        }
        if (all_states) {
            const auto &d = model_->desc();
            const auto &stream = model_->hidden();
            for (size_t j = 0; j < (size_t)d.seq * d.hidden; ++j) out[j] = get(stream, hidden.data(), j);
        } else {
            pool(s, out);
        }
    };
    const uint64_t frames = uint64_t(rows_.batch) * copies;
    // The frames of a pass, no more than the window holds or it would not fill.
    const uint64_t pass = std::min<uint64_t>(model_->together(rows_.batch), slots_.size());
    uint64_t completed = 0;
    for (uint64_t frame = 0; frame < frames && !failed; frame++) {
        Slot &s = *slots_[frame % slots_.size()];
        if (s.busy) finish(completed++);
        if (failed) break;
        const Copy copy = copies == 2 ? copy_of(frame, rows_.batch, apart) : Copy{static_cast<uint32_t>(frame), false};
        fill(s, copy.row, previous);
        s.second = copy.second;
        // Different initial bytes expose untouched output on repeated transfers.
        if (copies == 2) std::memset(s.buffers->hidden.data(), copy.second ? 0x55 : 0xaa, s.buffers->hidden.size());
        hailo_status st = cm.wait_for_async_ready(FRAME_TIMEOUT);
        if (st != HAILO_SUCCESS) {
            fault(hailort_failed(st, "wait_for_async_ready"));
            break;
        }
        // A pass waits for its frames, and the last frame starts whatever is queued.
        const uint64_t left = frames - frame;
        if (left == 1 || frame % pass == 0) {
            if (Failure f = model_->gather(left == 1 ? 1 : static_cast<uint32_t>(std::min(pass, left)))) {
                fault(f);
                break;
            }
        }
        const auto &buffers = s.buffers;
        s.ticket = model_->frames().reserve(
            buffers, {buffers->rows.allocated, buffers->bias.allocated, buffers->live.allocated, buffers->hidden.allocated});
        if (!s.ticket) {
            fault(fail(TURBO_E_RUNTIME, "the Hailo device frame budget is full: frames of earlier runs have not come back"));
            break;
        }
        // The callback gives the frame's buffers back to the device budget
        // when HailoRT is done with them: on success, and on a frame canceled
        // after its channels stopped (HAILO_STREAM_ABORT) or refused before
        // transfer (HAILO_STREAM_NOT_ACTIVATED). Any other status, or no
        // callback, may leave a transfer live, so the buffers stay charged.
        s.busy = true;
        s.completion->store(HAILO_UNINITIALIZED);
        std::function<void(const hailort::AsyncInferCompletionInfo &)> callback =
            [frames = &model_->frames(), ticket = s.ticket, completion = s.completion,
             with_device](const hailort::AsyncInferCompletionInfo &info) {
                if (frame_released(info.status)) frames->complete(ticket);
                completion->store(info.status);
                --*with_device;
            };
        ++*with_device;
        auto job = cm.run_async(*s.bindings, std::move(callback));
        if (!job) {
            // HailoRT does not call a frame back that it refused.
            --*with_device;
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
        h2d += s.buffers->rows.size() + s.buffers->bias.size() + s.buffers->live.size();
    }
    // Stop waiting after the first failure: dropping the model ends the rest.
    while (!failed && completed < frames) finish(completed++);
    if (activation && !failed) {
        const hailo_status st = activation.release()->deactivate();
        if (st != HAILO_SUCCESS) fault(hailort_failed(st, "deactivate"));
    }
    if (!failed) (void)unfinished.release();
    return failed;
}

} // namespace turbo_hailo
