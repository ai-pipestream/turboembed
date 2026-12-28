/* SPDX-License-Identifier: Apache-2.0
 * A host fixture for the real Session::create/write/run/release path.
 * The SDK job's callback is delivered at a point chosen by the test. */
#include "backend.cpp"
#include "frame_reservations.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <deque>
#include <functional>
#include <future>
#include <string_view>
#include <tuple>
#include <utility>

using Callback = std::function<void(const hailort::AsyncInferCompletionInfo &)>;
static Callback outstanding;
static bool finish_in_run;
enum class Output { good, changed, zero, untouched };
static Output payload = Output::good;
struct Completion {
    std::array<uint8_t, 2> bytes;
    hailo_status status = HAILO_SUCCESS;
};
static std::vector<Completion> script;
static size_t script_index;
static bool throw_on_ready_error;
static std::recursive_mutex runs;
struct StatusFormattingError {};
static unsigned activates, deactivates, dispatches;
static hailo_status next_completion = HAILO_SUCCESS;
// A status run_async refuses the submission with, and whether the callback
// runs before the refusal (HailoRT runs it from the buffers it drops).
static hailo_status refuse_with = HAILO_SUCCESS;
static bool callback_before_refusal;
static void finish_job() {
    assert(outstanding);
    std::exchange(outstanding, {})(hailort::AsyncInferCompletionInfo(HAILO_SUCCESS));
}

extern "C" const char *hailo_get_status_message(hailo_status status) {
    if (throw_on_ready_error && status == HAILO_TIMEOUT) throw StatusFormattingError{};
    return "host fixture";
}

// The runs mutex is recursive, so only a different thread can witness its ownership.
static bool observer_can_lock_runs() {
    auto result = std::async(std::launch::async, [] {
        std::unique_lock<std::recursive_mutex> lock(runs, std::try_to_lock);
        return lock.owns_lock();
    });
    assert(result.wait_for(std::chrono::seconds{5}) == std::future_status::ready);
    return result.get();
}

// What the runs asked HailoRT's scheduler to wait for: the frames submitted before, and the number.
using Gathers = std::vector<std::pair<unsigned, uint32_t>>;
static Gathers gathers;
static std::vector<std::chrono::milliseconds> gather_times;

// A device that runs frames in passes, as HailoRT's scheduler starts them:
// once as many are queued as it was asked to wait for, and then all of them,
// up to a burst. A busy one starts the next pass only when the run waits for a
// frame, so frames pile up. Every frame of the pass `broken` comes back changed
// in the same way. The release of the configured model cancels what is queued.
struct Passes {
    struct Frame {
        uint8_t *out;
        Callback done;
    };
    bool busy = false;
    size_t broken = SIZE_MAX, begun = 0, back = 0, waited = 0;
    std::deque<Frame> queued;

    bool ready() const { return queued.size() >= gathers.back().second; }
    void finish(uint8_t value, hailo_status status) {
        *queued.front().out = value;
        queued.front().done(hailort::AsyncInferCompletionInfo(status));
        queued.pop_front();
    }
    void begin() {
        for (size_t n = std::min<size_t>(queued.size(), 32); n; --n, ++back) finish(begun == broken ? 9 : 7, HAILO_SUCCESS);
        ++begun;
    }
    void submit(uint8_t *out, Callback done) {
        queued.push_back({out, std::move(done)});
        if (!busy && ready()) begin();
    }
    // Frames are waited for in the order they were submitted.
    void wait() {
        for (; back <= waited; begin()) assert(ready() && "the device would never start");
        ++waited;
    }
    void cancel() {
        while (!queued.empty()) finish(0, HAILO_STREAM_ABORT);
    }
};
static Passes *passes;

static int bindings_left = -1;
static bool watch_lock;
static unsigned released_outputs;

namespace hailort {
MemoryView::MemoryView(void *data, size_t size) noexcept : m_data(data), m_size(size) {}
ConfiguredInferModel::Bindings::Bindings(const Bindings &) = default;
class ConfiguredInferModel::Bindings::InferStream::Impl {
public:
    ~Impl() {
        if (watch_lock) {
            assert(!observer_can_lock_runs());
            ++released_outputs;
        }
    }
    uint8_t *data = nullptr;
    size_t size = 0;
};
ConfiguredInferModel::Bindings::InferStream::InferStream(std::shared_ptr<Impl> impl) : m_pimpl(std::move(impl)) {}
Expected<ConfiguredInferModel::Bindings> ConfiguredInferModel::create_bindings() {
    if (watch_lock) assert(!observer_can_lock_runs());
    if (bindings_left == 0) return make_unexpected(HAILO_OUT_OF_HOST_MEMORY);
    if (bindings_left > 0) --bindings_left;
    return Bindings{};
}
Expected<ConfiguredInferModel::Bindings::InferStream> ConfiguredInferModel::Bindings::input(const std::string &) {
    return InferStream(nullptr);
}
Expected<ConfiguredInferModel::Bindings::InferStream> ConfiguredInferModel::Bindings::output(const std::string &name) {
    auto stream = m_outputs.emplace(name, InferStream(std::make_shared<InferStream::Impl>()));
    return InferStream(stream.first->second.m_pimpl);
}
hailo_status ConfiguredInferModel::Bindings::InferStream::set_buffer(MemoryView view) {
    if (m_pimpl) {
        m_pimpl->data = static_cast<uint8_t *>(view.m_data);
        m_pimpl->size = view.m_size;
    }
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::activate() { ++activates; return HAILO_SUCCESS; }
hailo_status ConfiguredInferModel::deactivate() {
    ++deactivates;
    if (throw_on_ready_error) assert(!observer_can_lock_runs());
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::set_scheduler_timeout(const std::chrono::milliseconds &time) {
    gather_times.push_back(time);
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::set_scheduler_threshold(uint32_t frames) {
    gathers.emplace_back(dispatches, frames);
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::shutdown() {
    if (watch_lock) assert(!observer_can_lock_runs());
    if (passes) passes->cancel();
    return HAILO_SUCCESS;
}
// The Hailo-8 whose runs fail here answers each time.
alignas(Device) static unsigned char chip[sizeof(Device)];
Expected<hailo_core_information_t> Device::core_identify() { return hailo_core_information_t{}; }
hailo_status ConfiguredInferModel::wait_for_async_ready(std::chrono::milliseconds, uint32_t) {
    return throw_on_ready_error ? HAILO_TIMEOUT : HAILO_SUCCESS;
}
Expected<AsyncInferJob> ConfiguredInferModel::run_async(const Bindings &bindings, Callback callback) {
    if (watch_lock) assert(!observer_can_lock_runs());
    ++dispatches;
    if (refuse_with != HAILO_SUCCESS) {
        if (callback_before_refusal) callback(AsyncInferCompletionInfo(HAILO_SUCCESS));
        if (refuse_with == HAILO_INTERNAL_FAILURE) {
            // The output queue can hold the binding when signaling fails.
            assert(!outstanding);
            outstanding = [bindings, callback = std::move(callback)](const AsyncInferCompletionInfo &info) {
                callback(info);
            };
        }
        return make_unexpected(refuse_with);
    }
    if (passes) {
        passes->submit(bindings.m_outputs.begin()->second.m_pimpl->data, std::move(callback));
    } else if (finish_in_run) {
        const auto &output = *bindings.m_outputs.begin()->second.m_pimpl;
        if (!script.empty()) {
            assert(script_index < script.size());
            const auto &result = script[script_index++];
            assert(output.size == result.bytes.size());
            std::copy(result.bytes.begin(), result.bytes.end(), output.data);
            callback(AsyncInferCompletionInfo(result.status));
            return AsyncInferJob{};
        }
        assert(output.size == 1);
        auto *output_byte = output.data;
        if (payload == Output::good) *output_byte = 7;
        if (payload == Output::changed) *output_byte = 7 + dispatches % 2;
        if (payload == Output::zero) *output_byte = 0;
        callback(AsyncInferCompletionInfo(next_completion));
    } else {
        assert(!outstanding);
        outstanding = std::move(callback);
    }
    return AsyncInferJob{};
}
AsyncInferJob::~AsyncInferJob() = default;
AsyncInferJob::AsyncInferJob(AsyncInferJob &&) = default;
AsyncInferJob &AsyncInferJob::operator=(AsyncInferJob &&) = default;
void AsyncInferJob::detach() { m_should_wait_in_dtor = false; }
hailo_status AsyncInferJob::wait(std::chrono::milliseconds timeout) {
    assert(timeout.count() == 0);
    if (passes) passes->wait();
    return finish_in_run || passes ? HAILO_SUCCESS : HAILO_TIMEOUT;
}
} // namespace hailort

// Where a model comes from, for the runs after one that failed: configured
// once more, it takes frames again. The session asks for nothing else but how
// many streams it has.
struct Source final : hailort::InferModel {
    using Stream = hailort::Expected<InferStream>;
    using Names = std::vector<std::string>;
    using Sizes = std::unordered_map<std::string, size_t>;
    const Names names = {"stream"};
    hailort::Expected<hailort::ConfiguredInferModel> configure() override {
        if (watch_lock) assert(!observer_can_lock_runs());
        return hailort::ConfiguredInferModel{};
    }
    const Names &get_input_names() const override { return names; }
    const Names &get_output_names() const override { return names; }
    const hailort::Hef &hef() const override { std::abort(); }
    void set_batch_size(uint16_t) override { std::abort(); }
    void set_power_mode(hailo_power_mode_t) override { std::abort(); }
    void set_hw_latency_measurement_flags(hailo_latency_measurement_flags_t) override { std::abort(); }
    Stream input() override { std::abort(); }
    Stream output() override { std::abort(); }
    Stream input(const std::string &) override { std::abort(); }
    Stream output(const std::string &) override { std::abort(); }
    const std::vector<InferStream> &inputs() const override { std::abort(); }
    const std::vector<InferStream> &outputs() const override { std::abort(); }
    hailort::Expected<hailort::ConfiguredInferModel> configure_for_ut(std::shared_ptr<hailort::AsyncInferRunnerImpl>, const Names &,
                                                                      const Names &, const Sizes, const Sizes,
                                                                      std::shared_ptr<hailort::ConfiguredNetworkGroup>) override {
        std::abort();
    }
    virtual void set_enable_kv_cache(bool) { std::abort(); } // HailoRT 5 has it, HailoRT 4 does not
};

namespace fixture {
using namespace turbo_hailo;
using turbo_hailo::Model;
using turbo_hailo::Session;
static FrameReservations device_frames(128, size_t{96} << 20);
static std::vector<Model *> loaded;
// Where a Hailo-8 runs in this process, and where not.
static Release hailo8(device_frames, reinterpret_cast<hailort::Device *>(hailort::chip)), served(device_frames, nullptr);

static std::unique_ptr<Model> open_model(bool direct, bool finish_at_shutdown,
                                         FrameReservations &frames = device_frames,
                                         std::recursive_mutex &lock = runs, bool reclaims = true) {
    // Set up just the SDK model boundary, without a VDevice or a HEF.
    auto model = std::unique_ptr<Model>(new Model(lock, loaded, frames, !direct && reclaims ? hailo8 : served));
    model->mode_ = direct ? Execution::Direct10H : Execution::Standard;
    model->reclaims_refusals_ = !direct && reclaims;
    model->burst_ = model->queue_ = 1;
    model->infer_ = std::make_shared<Source>();
    model->configured_ = std::make_unique<Configured>();
    model->configured_->model.m_pimpl = std::shared_ptr<hailort::ConfiguredInferModelBase>(nullptr, [finish_at_shutdown](hailort::ConfiguredInferModelBase *) {
        if (watch_lock) assert(!observer_can_lock_runs());
        if (passes) passes->cancel();
        if (finish_at_shutdown) {
            auto done = std::async(std::launch::async, finish_job);
            assert(done.wait_for(std::chrono::seconds{5}) == std::future_status::ready);
            done.get();
        }
    });
    static const float word = 1.f;
    model->desc_.word_table = &word;
    model->desc_.seq = model->desc_.hidden = model->desc_.heads = model->desc_.vocab = 1;
    for (auto *stream : {&model->rows_, &model->bias_, &model->hidden_}) {
        stream->element_bytes = stream->frame_bytes = 1;
    }
    return model;
}

static Rows one_row() {
    static const int32_t token = 0, mask = 1;
    Rows row;
    row.ids = &token;
    row.mask = &mask;
    row.batch = row.seq = row.row_stride = row.output_dim = 1;
    return row;
}

static void direct_run_unwinds() {
    auto model = open_model(true, false);
    std::unique_ptr<Session> session;
    assert(!Session::create(*model, 1, 1, 0, session));
    const auto row = one_row();
    assert(!session->write(row));
    const auto active_before = activates, inactive_before = deactivates;
    float out = -1;
    uint64_t h2d = 0, d2h = 0;
    throw_on_ready_error = true;
    try {
        session->run(&out, h2d, d2h);
        assert(false && "expected the status-formatting exception");
    } catch (const StatusFormattingError &) {
        assert(activates == active_before + 1 && deactivates == inactive_before + 1);
    }
    throw_on_ready_error = false;
    assert(observer_can_lock_runs() && !model->configured_);
    finish_in_run = true;
    assert(!session->write(row) && !session->run(&out, h2d, d2h) && out == 7);
    finish_in_run = false;
}

static std::weak_ptr<FrameBuffers> run_row(Model &model, bool immediate, const char *expected_error = nullptr) {
    finish_in_run = immediate;
    std::unique_ptr<Session> session;
    assert(!Session::create(model, 1, 1, 0, session));
    std::weak_ptr<FrameBuffers> lifetime = session->slots_.front()->buffers;
    const Rows row = one_row();
    assert(!session->write(row));
    float out = -1;
    uint64_t h2d = 0, d2h = 0;
    auto status = session->run(&out, h2d, d2h);
    if (immediate && next_completion == HAILO_SUCCESS && !expected_error) {
        const unsigned copies = model.verify() ? 2 : 1;
        assert(!status && out == 7 && h2d == 2 * copies && d2h == copies);
    } else {
        assert(status.code == TURBO_E_RUNTIME);
        assert(out == -1 && d2h == (payload == Output::good ? 0u : 2u));
        if (expected_error) assert(status.message.find(expected_error) != std::string::npos);
        // The run took its rows and the configured model with it. The session takes other rows.
        assert(!model.configured_ && session->run(&out, h2d, d2h).code == TURBO_E_INVALID_STATE && !session->write(row));
    }
    return lifetime;
}

static uint16_t checked_burst(Execution mode, uint16_t expected) {
    struct Batch {
        uint16_t size = 0;
        void set_batch_size(uint16_t n) { size = n; }
    } sdk;
    const auto burst = configure_burst(sdk, mode);
    assert(burst == expected && sdk.size == expected);
    return burst;
}

// The outputs of three rows that all go well, in the order their six frames
// are submitted: single frames go in pairs, with bursts every row goes once and
// then again. Two slots leave the last two frames to the final drain.
static std::vector<Completion> good_frames(Execution mode) {
    if (mode == Execution::Scheduled10H32) return {{{2, 4}}, {{6, 8}}, {{10, 12}}, {{2, 4}}, {{6, 8}}, {{10, 12}}};
    return {{{2, 4}}, {{2, 4}}, {{6, 8}}, {{6, 8}}, {{10, 12}}, {{10, 12}}};
}

static void run_pairs(Execution mode, std::vector<Completion> frames, const char *error = nullptr) {
    auto model = open_model(true, false);
    model->mode_ = mode;
    model->burst_ = checked_burst(mode, mode == Execution::Scheduled10H32 ? 32 : 1);
    model->hidden_.frame_bytes = 0;
    std::unique_ptr<Session> empty;
    assert(Session::create(*model, 1, 1, 0, empty).code == TURBO_E_BUNDLE_INVALID);
    assert(!empty);
    model->queue_ = 2;
    model->desc_.seq = 2;
    model->rows_.frame_bytes = model->hidden_.frame_bytes = 2;
    model->bias_.frame_bytes = 4;
    std::unique_ptr<Session> session;
    assert(!Session::create(*model, 3, 2, 0, session));
    assert(session->slots_.size() == 2);

    // Reject a changed byte even in the masked token that pooling ignores.
    const int32_t tokens[] = {0, 0, 0, 0, 0, 0}, mask[] = {1, 1, 1, 1, 1, 0};
    Rows rows = one_row();
    rows.ids = tokens;
    rows.mask = mask;
    rows.batch = 3;
    rows.seq = rows.row_stride = 2;
    rows.pooling = TURBO_POOLING_MEAN;
    assert(!session->write(rows));
    finish_in_run = true;
    script = std::move(frames);
    script_index = 0;
    std::array<float, 3> out = {-1, -1, -1};
    uint64_t h2d = 0, d2h = 0;
    const auto status = session->run(out.data(), h2d, d2h);
    assert(script_index == 6 && h2d == 36);
    script.clear();
    assert(out[0] == 3 && out[1] == 7);
    if (error) {
        assert(status.code == TURBO_E_RUNTIME && status.message.find(error) != std::string::npos);
        assert(out[2] == -1);
        // The same session, after the one failure.
        script = good_frames(mode);
        script_index = 0;
        assert(!session->write(rows) && !session->run(out.data(), h2d, d2h) && script_index == 6);
        script.clear();
        assert(out[0] == 3 && out[1] == 7);
    } else {
        assert(!status);
    }
    assert(out[2] == 10 && d2h == 12);
    session.reset();
    assert(device_frames.retired() == 0);
}

// An SDK stream supplies its logical size. Each of the three allocations
// is rounded separately before charging the shared frame budget.
static void session_window_capacity() {
    auto model = open_model(false, false);
    model->burst_ = 32;
    model->queue_ = 64;
    constexpr size_t half_mib = 512 * 1024;
    model->rows_.frame_bytes = model->hidden_.frame_bytes = half_mib - 1;
    model->bias_.frame_bytes = half_mib;
    std::unique_ptr<Session> session;
    assert(!Session::create(*model, 64, 1, 0, session));
    assert(session->slots_.size() == 64);
    for (const auto &slot : session->slots_) {
        const auto &b = *slot->buffers;
        assert(b.rows.allocated == half_mib && b.bias.allocated == half_mib && b.hidden.allocated == half_mib);
    }
    session.reset();

    // One more logical byte still fits before alignment, but the full
    // window now needs 97 MiB. A smaller batch using the same model fits.
    ++model->bias_.frame_bytes;
    bindings_left = 1;
    const auto refusal = Session::create(*model, 64, 1, 0, session);
    // The window grows with max_batch, so the refusal names that field.
    assert(refusal.code == TURBO_E_UNSUPPORTED_OPTION && refusal.field == 1 && !session);
    assert(refusal.message.find("64 frame sets") != std::string::npos);
    assert(refusal.message.find("100663296 bytes") != std::string::npos);
    assert(bindings_left == 1);
    bindings_left = -1;
    assert(!Session::create(*model, 2, 1, 0, session));
    assert(session->slots_.size() == 2);
}

static std::unique_ptr<Model> open_scheduled(Execution mode, uint32_t queue) {
    auto model = open_model(false, false);
    model->mode_ = mode;
    model->burst_ = checked_burst(mode, mode == Execution::Standard || mode == Execution::Scheduled10H32 ? 32 : 1);
    model->queue_ = queue;
    gathers.clear();
    gather_times.clear();
    return model;
}

// What runs of these many rows, one after another on one session, ask the
// scheduler to wait for, with the frames submitted before each call.
static Gathers asked(Execution mode, uint32_t queue, uint32_t max_batch, size_t slots, std::vector<uint32_t> runs) {
    auto model = open_scheduled(mode, queue);
    std::unique_ptr<Session> session;
    assert(!Session::create(*model, max_batch, 1, 0, session));
    assert(session->slots_.size() == slots);
    const std::vector<int32_t> tokens(max_batch, 0), mask(max_batch, 1);
    std::vector<float> out(max_batch);
    finish_in_run = true;
    const auto before = dispatches;
    for (const uint32_t rows : runs) {
        auto r = one_row();
        r.ids = tokens.data();
        r.mask = mask.data();
        r.batch = rows;
        assert(!session->write(r));
        uint64_t h2d = 0, d2h = 0;
        assert(!session->run(out.data(), h2d, d2h) && d2h == uint64_t(rows) * model->copies());
        assert(gathers.empty() || gathers.back().second == 1);
    }
    // The time is asked for once, and it is endless.
    assert(gather_times.size() == (gathers.empty() ? 0u : 1u));
    if (!gather_times.empty()) assert(gather_times.front().count() == HAILO_INFINITE);
    for (auto &g : gathers) g.first -= before;
    return gathers;
}

// The device waits for the frames of a pass, and the run's last frame starts
// whatever is queued.
static void runs_gather_their_frames() {
    using E = Execution;
    // A Hailo-8 waits for a burst at a time, the last for what is left.
    assert(asked(E::Standard, 64, 8, 8, {4, 4, 1, 8}) ==
           (Gathers{{0, 4}, {3, 1}, {4, 4}, {7, 1}, {9, 8}, {16, 1}}));
    assert(asked(E::Standard, 64, 33, 33, {33}) == (Gathers{{0, 32}, {32, 1}}));
    assert(asked(E::Standard, 64, 70, 64, {70}) == (Gathers{{0, 32}, {64, 6}, {69, 1}}));
    // A Hailo-10H waits for a run's rows, and then for their second copies,
    // which the window holds too. With a burst of rows or more it starts at once.
    assert(asked(E::Scheduled10H32, 64, 8, 16, {1, 2, 8}) == (Gathers{{0, 1}, {2, 2}, {5, 1}, {6, 8}, {21, 1}}));
    assert(asked(E::Scheduled10H32, 64, 31, 62, {31}) == (Gathers{{0, 31}, {61, 1}}));
    for (uint32_t rows : {32u, 33u, 70u}) assert(asked(E::Scheduled10H32, 64, rows, 64, {rows}) == (Gathers{{0, 1}}));
    // Never for more than the window holds, or the pass would not fill.
    assert(asked(E::Scheduled10H32, 10, 12, 10, {12}) == (Gathers{{0, 10}, {20, 4}, {23, 1}}));
    // Single frames start at once, and without a scheduler there is none to ask.
    assert(asked(E::Scheduled10H1, 64, 8, 2, {8, 1}) == (Gathers{{0, 1}}));
    assert(asked(E::Direct10H, 64, 8, 2, {8, 1}).empty());
}

// Every row goes twice, its second copy a burst of frames after the first or,
// in a run of fewer rows, all of them later, and the place its first output is
// kept in is free by the time the output comes back.
static void copies_go_apart() {
    for (uint32_t burst : {1u, 32u}) {
        for (uint32_t rows = 1; rows <= 200; ++rows) {
            const uint32_t apart = std::min(burst, rows);
            std::vector<uint64_t> first(rows, UINT64_MAX), second(rows, UINT64_MAX), kept(apart, UINT64_MAX);
            for (uint64_t frame = 0; frame < 2 * uint64_t(rows); ++frame) {
                const auto [row, again] = copy_of(frame, rows, apart);
                auto &at = again ? second : first;
                assert(row < rows && at[row] == UINT64_MAX);
                at[row] = frame;
                auto &place = kept[row % apart];
                if (again) {
                    assert(first[row] != UINT64_MAX && frame - first[row] >= apart && place == row);
                    place = UINT64_MAX;
                } else {
                    assert(place == UINT64_MAX);
                    place = row;
                }
            }
        }
    }
}

// A pass whose frames are all changed alike fails the run, whichever it is: no
// pass holds both copies of a row. The device starts on a run's frames as soon
// as it has those it was asked to wait for, and it can be busy with the
// frames of a longer run while the others pile up.
static void every_pass_is_checked() {
    for (const auto &[rows, busy, count] : std::vector<std::tuple<uint32_t, bool, size_t>>{
             {1, false, 2}, {2, false, 2}, {8, false, 2}, {31, false, 2}, {32, false, 64}, {32, true, 2}, {33, true, 3},
             {48, true, 3}, {64, true, 4}, {70, true, 5}}) {
        for (size_t broken = 0; broken <= count; ++broken) {
            auto model = open_scheduled(Execution::Scheduled10H32, 64);
            std::unique_ptr<Session> session;
            assert(!Session::create(*model, rows, 1, 0, session));
            assert(session->first_frames_.size() == std::min(rows, 32u));
            const std::vector<int32_t> tokens(rows, 0), mask(rows, 1);
            auto r = one_row();
            r.ids = tokens.data();
            r.mask = mask.data();
            r.batch = rows;
            assert(!session->write(r));
            Passes device;
            device.busy = busy;
            device.broken = broken;
            passes = &device;
            std::vector<float> out(rows);
            uint64_t h2d = 0, d2h = 0;
            const auto status = session->run(out.data(), h2d, d2h);
            // Without a broken pass, all of them have run.
            if (broken == count) assert(!status && device.begun == count);
            else assert(status.message.find("output verification failed") != std::string::npos);
            passes = nullptr;
            session.reset();
            assert(device_frames.retired() == 0);
        }
    }
}

static void shared_teardown() {
    watch_lock = true;
    auto first = open_model(true, false);
    auto second = open_model(true, false);
    second->queue_ = 2;
    bindings_left = 1;
    std::unique_ptr<Session> partial;
    assert(Session::create(*second, 2, 1, 0, partial));
    assert(!partial && released_outputs == 1);
    bindings_left = -1;
    assert(run_row(*first, true).expired());
    assert(run_row(*second, true).expired());
    second.reset();
    assert(run_row(*first, true).expired());
    first.reset();
    watch_lock = false;
    assert(observer_can_lock_runs());
}

static void deberta_query_mask() {
    for (unsigned bytes : {1u, 2u}) {
        auto m = open_model(false, false);
        m->desc_.seq = 4;
        m->desc_.token_live = true;
        m->rows_.frame_bytes = m->hidden_.frame_bytes = 4;
        m->bias_.frame_bytes = 16;
        m->live_.element_bytes = bytes;
        m->live_.frame_bytes = 16 * bytes;
        m->live_.scale = 0.25f;
        m->live_.zero_point = bytes == 1 ? 10.f : 1000.f;
        std::unique_ptr<Session> session;
        assert(!Session::create(*m, 1, 3, 0, session));
        const int32_t ids[] = {0, 0, 0}, mask[] = {1, 0, 1};
        auto row = one_row();
        row.ids = ids;
        row.mask = mask;
        row.seq = row.row_stride = 3;
        assert(!session->write(row));
        auto &slot = *session->slots_.front();
        session->fill(slot, 0, nullptr);
        for (unsigned i = 0; i < 4; ++i) assert(slot.buffers->rows.data()[i] == 1);
        // The suffix consumes every prefix state, including the padded token.
        const float previous[] = {2.f, 3.f, 4.f, 5.f};
        session->fill(slot, 0, previous);
        for (unsigned i = 0; i < 4; ++i) assert(slot.buffers->rows.data()[i] == 2 + i);
        for (unsigned i = 0; i < 16; ++i) {
            const auto *data = slot.buffers->live.data();
            const auto value = bytes == 1 ? data[i] : reinterpret_cast<const uint16_t *>(data)[i];
            assert(value == m->live_.zero_point + (i / 4 == 0 || i / 4 == 2 ? 4 : 0));
        }
    }
}

// A HEF takes the bias for every query, or one row of keys the device
// repeats over the queries. The frame is filled to its own size: the row
// once, or once a query, and nothing past it.
static void bias_rows() {
    const unsigned seq = 4, heads = 2, line = heads * seq;
    for (unsigned queries : {1u, seq}) {
        auto m = open_model(false, false);
        m->desc_.seq = seq;
        m->desc_.heads = heads;
        m->rows_.frame_bytes = m->hidden_.frame_bytes = seq;
        m->bias_.frame_bytes = queries * line;
        m->bias_.zero_point = 200.f;
        std::unique_ptr<Session> session;
        assert(!Session::create(*m, 1, 3, 0, session));
        const int32_t ids[] = {0, 0, 0}, mask[] = {1, 0, 1};
        auto row = one_row();
        row.ids = ids;
        row.mask = mask;
        row.seq = row.row_stride = 3;
        assert(!session->write(row));
        auto &slot = *session->slots_.front();
        assert(slot.buffers->bias.allocated >= seq * line);
        session->fill(slot, 0);
        const auto *data = slot.buffers->bias.data();
        // Keys 0 and 2 are kept (0 above the zero point); key 1 and the
        // padding are dropped (MASKED, 100 below it).
        for (unsigned i = 0; i < queries * line; ++i) assert(data[i] == (i % seq == 0 || i % seq == 2 ? 200 : 100));
        for (unsigned i = queries * line; i < seq * line; ++i) assert(data[i] == 0);
    }
}

// A frame holds nothing of the batch it came with: past its last kept token
// a row repeats its first word row, whatever ids pad it to the longest row. A
// dropped token before that keeps its own.
static void a_frame_is_its_own_rows() {
    static const float words[] = {1.f, 2.f, 3.f};
    auto m = open_model(false, false);
    m->desc_.word_table = words;
    m->desc_.vocab = 3;
    m->desc_.seq = 5;
    m->rows_.frame_bytes = m->hidden_.frame_bytes = m->bias_.frame_bytes = 5;
    std::unique_ptr<Session> session;
    assert(!Session::create(*m, 2, 4, 0, session));
    const int32_t ids[] = {0, 1, 0, 2, /**/ 2, 1, 0, 1}, mask[] = {1, 0, 1, 0, /**/ 1, 1, 1, 1};
    auto rows = one_row();
    rows.ids = ids;
    rows.mask = mask;
    rows.batch = 2;
    rows.seq = rows.row_stride = 4;
    assert(!session->write(rows));
    auto &slot = *session->slots_.front();
    const std::array<uint8_t, 5> want[] = {{1, 2, 1, 1, 1}, {3, 2, 1, 2, 3}};
    for (uint32_t row : {0u, 1u}) {
        session->fill(slot, row);
        assert(std::equal(want[row].begin(), want[row].end(), slot.buffers->rows.data()));
    }
}

// Queue-full refusals recycle local Hailo-8 tickets. A refusal that can
// leave buffers with the SDK, or any refusal behind HailoRT's server, keeps
// its ticket across session release.
static void refused_submissions() {
    FrameReservations frames(3, size_t{144} << 20);
    std::recursive_mutex lock;
    auto standard = open_model(false, false, frames, lock);
    refuse_with = HAILO_QUEUE_IS_FULL;
    for (unsigned i = 0; i < 3; ++i) {
        assert(run_row(*standard, true, "run_async").expired() && frames.retired() == 0);
    }
    // A callback before the refusal has given the frame back already.
    callback_before_refusal = true;
    assert(run_row(*standard, true, "run_async").expired() && frames.retired() == 0);
    callback_before_refusal = false;
    refuse_with = HAILO_SUCCESS;
    assert(run_row(*standard, true).expired() && frames.retired() == 0);

    refuse_with = HAILO_INTERNAL_FAILURE;
    auto queued = run_row(*standard, true, "run_async");
    assert(outstanding && !queued.expired() && frames.retired() == 1);
    finish_job();
    assert(queued.expired() && frames.retired() == 0);

    auto client = open_model(true, false, frames, lock);
    refuse_with = HAILO_QUEUE_IS_FULL;
    auto kept = run_row(*client, true, "run_async");
    assert(!kept.expired() && frames.retired() == 1);
    // A scheduled model that is not a local Hailo-8 (a Hailo-15, a service).
    auto elsewhere = open_model(false, false, frames, lock, false);
    auto also_kept = run_row(*elsewhere, true, "run_async");
    assert(!also_kept.expired() && frames.retired() == 2);
    refuse_with = HAILO_SUCCESS;
    assert(run_row(*standard, true).expired() && frames.retired() == 2);
}

void run_tests() {
    deberta_query_mask();
    bias_rows();
    a_frame_is_its_own_rows();
    auto direct = open_model(true, true);
    assert(run_row(*direct, true).expired());
    // The frame that missed its time comes back while the run lets go of the model.
    auto at_shutdown = run_row(*direct, false);
    assert(at_shutdown.expired() && device_frames.retired() == 0);
    direct.reset();

    auto older = open_model(true, false);
    auto after_reopen = run_row(*older, false);
    older.reset();
    auto reopened = open_model(false, false);
    assert(run_row(*reopened, true).expired());
    assert(!after_reopen.expired() && device_frames.retired() == 1);
    finish_job();
    assert(after_reopen.expired() && device_frames.retired() == 0);
    assert(activates == 3 && deactivates == 3);
    assert(std::string_view(execution_name(Execution::Standard)).empty());
    assert(std::string_view(execution_name(Execution::Direct10H)) == "verified-direct");
    assert(std::string_view(execution_name(Execution::Scheduled10H1)) == "verified-burst-1");
    assert(std::string_view(execution_name(Execution::Scheduled10H32)) == "verified-burst-32");
    checked_burst(Execution::Standard, 32);
    assert(execution_mode(false, "bad") == Execution::Standard);
    assert(execution_mode(true, nullptr) == Execution::Scheduled10H32);
    assert(execution_mode(true, "direct") == Execution::Direct10H);
    assert(execution_mode(true, "1") == Execution::Scheduled10H1);
    assert(execution_mode(true, "32") == Execution::Scheduled10H32);
    for (auto invalid : {"", "0", "2", "032", "32 "}) assert(!execution_mode(true, invalid));
    for (auto mode : {Execution::Direct10H, Execution::Scheduled10H1, Execution::Scheduled10H32}) {
        const auto good = good_frames(mode);
        auto changed = good;
        changed.back().bytes[1]++;
        auto aborted = good;
        aborted.back().status = HAILO_STREAM_ABORT;
        const auto active_before = activates, inactive_before = deactivates;
        run_pairs(mode, good);
        run_pairs(mode, changed, "output verification failed for row 2");
        run_pairs(mode, aborted, "frame 2");
        const unsigned expected = mode == Execution::Direct10H ? 5 : 0;
        assert(activates == active_before + expected && deactivates == inactive_before + expected);
    }

    session_window_capacity();
    copies_go_apart();
    every_pass_is_checked();
    runs_gather_their_frames();
    shared_teardown();
    direct_run_unwinds();

    // A frame canceled after its channels stopped, or refused before launch,
    // fails the run but gives its buffers back.
    auto direct_reopened = open_model(true, false);
    for (auto bad : {Output::changed, Output::zero, Output::untouched}) {
        payload = bad;
        assert(run_row(*direct_reopened, true, "output verification failed for row 0").expired());
    }
    payload = Output::good;
    for (auto released : {HAILO_STREAM_ABORT, HAILO_STREAM_NOT_ACTIVATED}) {
        next_completion = released;
        assert(run_row(*direct_reopened, true).expired() && device_frames.retired() == 0);
        assert(run_row(*reopened, true).expired() && device_frames.retired() == 0);
    }

    auto late = run_row(*reopened, false);
    // A lost connection may leave a transfer queued: the buffers stay charged.
    next_completion = HAILO_COMMUNICATION_CLOSED;
    const auto before = dispatches;
    for (unsigned i = 0; i < 127; ++i) {
        auto aborted = run_row(*reopened, true);
        assert(!aborted.expired() && device_frames.retired() == i + 2);
    }
    assert(dispatches == before + 127);

    next_completion = HAILO_SUCCESS;
    auto refused = run_row(*reopened, true, "frame budget is full");
    assert(refused.expired() && dispatches == before + 127 && device_frames.retired() == 128);
    FrameReservations other_frames(128, size_t{96} << 20);
    std::recursive_mutex other_runs;
    auto other_model = open_model(false, false, other_frames, other_runs);
    assert(run_row(*other_model, true).expired());
    assert(other_frames.retired() == 0 && device_frames.retired() == 128);
    finish_job();
    assert(late.expired() && device_frames.retired() == 127);
    assert(run_row(*reopened, true).expired());
    assert(dispatches == before + 129 && device_frames.retired() == 127);
    refused_submissions();
}

} // namespace fixture

static void pair_session() {
    Model pair{};
    pair.hef = fixture::open_model(false, false);
    pair.tail = fixture::open_model(false, false);
    for (auto *part : {pair.hef.get(), pair.tail.get()}) {
        part->desc_.seq = 2;
        part->rows_.frame_bytes = part->hidden_.frame_bytes = 2;
        part->bias_.frame_bytes = 4;
    }
    pair.hef->hidden_.scale = 0.5f;
    pair.hef->hidden_.zero_point = 2;
    turbo_error err{};
    void *session = nullptr;
    uint32_t dtype = 0;
    auto open = [&](unsigned batch) {
        return session_create(&pair, TURBO_TASK_EMBED, batch, 2, TURBO_PRECISION_MODEL, &dtype, &session, &err);
    };
    assert(open(2) == TURBO_E_UNSUPPORTED_OPTION && !session);
    assert(std::string_view(err.message) == "two-part DeBERTa requires batch one");
    assert(open(1) == TURBO_OK);
    turbo_backend_run result{};
    auto no_input = [&] {
        assert(session_run(session, &result, &err) == TURBO_E_INVALID_STATE);
        assert(std::string_view(err.message) == "two-part encoder has no input");
    };
    no_input();
    const int32_t id = 0, mask = 1;
    turbo_backend_embed_rows rows{};
    rows.batch = rows.seq = rows.row_stride = rows.output_dim = 1;
    rows.ids = &id;
    rows.mask = &mask;
    rows.pooling = TURBO_POOLING_MEAN;
    assert(embed_write(session, &rows, &err) == TURBO_OK);
    rows.types = &mask;
    assert(embed_write(session, &rows, &err) == TURBO_E_UNSUPPORTED_OPTION);
    no_input();
    rows.types = nullptr;
    assert(embed_write(session, &rows, &err) == TURBO_OK);
    finish_in_run = true;
    script = {{{6, 14}}, {{11, 15}}};
    script_index = 0;
    assert(session_run(session, &result, &err) == TURBO_OK && script_index == 2);
    script.clear();
    // Dequantize both prefix states, even the padding. Only the suffix pools.
    auto *s = static_cast<Session *>(session);
    assert(s->middle == std::vector<float>({2.f, 6.f}));
    const auto *input = s->tail->slots_.front()->buffers->rows.data();
    assert(input[0] == 2 && input[1] == 6);
    assert(*static_cast<const float *>(result.host) == 11.f);
    assert(result.h2d_bytes == 12 && result.d2h_bytes == 4);
    no_input();
    session_release(session);
}

int main() {
    pair_session();
    fixture::run_tests();
}
