/* SPDX-License-Identifier: Apache-2.0
 * What a run that failed leaves to the runs after it: the real Model and
 * Session over a stand-in for HailoRT. The stand-in does what HailoRT 4.23.0
 * was seen to do on a Hailo-8 and 5.5.0 on a Hailo-10H:
 *
 * - Frames are done in the order they were submitted. The device starts on them
 *   once as many wait as the scheduler was asked for. HailoRT keeps that number
 *   by HEF, beyond any release, and heeds it only with a time to wait.
 * - A submission HailoRT refuses shuts the configured model down. Its frames
 *   come back with HAILO_STREAM_ABORT, and it refuses every later one with that
 *   status. Beside another configured model of the same HEF it waits first until
 *   they are done, and those the device has not started on never are.
 * - The release of a configured model brings its frames back in the same way.
 *   Beside another model of the HEF it also waits for them, which on a device
 *   that stopped answering is for minutes. No release here may come to that.
 * - Bindings hold buffers by name, and serve any configured model of the HEF. */
#include "embed.h"
#include "frame_reservations.h"

#include <algorithm>
#include <cassert>
#include <deque>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

using Callback = std::function<void(const hailort::AsyncInferCompletionInfo &)>;

enum Fault {
    none, full, refused, not_ready, thrown, aborted, changed, zero, late, lost, no_time, no_number, no_activation, no_deactivation
};
// What goes wrong in a run, and with which of its frames.
static Fault fault;
static uint32_t at;
static uint32_t submitted, waited;
static unsigned configures, configure_failures;
struct StatusFormattingError {};

struct Frame {
    const uint8_t *in;
    uint8_t *out;
    Callback done;
    uint32_t number;
    void finish(hailo_status status) {
        if (status == HAILO_SUCCESS) {
            out[0] = in[0];
            out[1] = in[1];
            if (fault == changed && number == at) ++out[1];
            if (fault == zero) out[0] = out[1] = 0;
        }
        done(hailort::AsyncInferCompletionInfo(status));
    }
};
// Frames the device did not give back when their model was released, and
// whether they come back in the middle of the next run.
static std::vector<Frame> strays;
static bool strays_return;
static void bring_back_strays() {
    for (auto &stray : strays) {
        stray.out[0] = stray.out[1] = 0xee;
        stray.done(hailort::AsyncInferCompletionInfo(HAILO_SUCCESS));
    }
    strays.clear();
}

// What HailoRT keeps by HEF, and one configured model of it.
struct Shared {
    unsigned configured = 0;
    uint32_t number = 1;
    bool endless = false;
};
// The largest number that was in force when a frame was submitted.
static uint32_t most;
struct Configured {
    Shared &hef;
    bool shut = false, active = false, timed = false;
    std::deque<Frame> in_flight{};
    size_t started = 0; // of those, from the front
    // An activated model has no scheduler.
    uint32_t waits_for() const { return hef.endless && !active ? hef.number : 1; }
    void look() {
        if (in_flight.size() - started >= waits_for()) started = in_flight.size();
    }
    void abort() {
        assert((hef.configured == 1 || started == in_flight.size()) && "HailoRT would wait for frames that never start");
        shut = true;
        started = 0;
        for (; !in_flight.empty(); in_flight.pop_front()) {
            if (fault == lost && in_flight.front().number == at) strays.push_back(in_flight.front());
            else in_flight.front().finish(HAILO_STREAM_ABORT);
        }
    }
    ~Configured() {
        assert((in_flight.empty() || hef.configured == 1) && "HailoRT would wait for these frames");
        abort();
        --hef.configured;
    }
};
static Configured *running;

extern "C" const char *hailo_get_status_message(hailo_status status) {
    if (fault == thrown && status == HAILO_TIMEOUT) throw StatusFormattingError{};
    return "stand-in";
}

namespace hailort {
MemoryView::MemoryView(void *data, size_t size) noexcept : m_data(data), m_size(size) {}
const MemoryView MemoryView::create_const(const void *data, size_t size) noexcept {
    return MemoryView(const_cast<void *>(data), size);
}

// The model's streams: word rows, bias and hidden states of one token of two values.
class InferModel::InferStream::Impl {
public:
    size_t bytes;
};
InferModel::InferStream::InferStream(std::shared_ptr<Impl> impl) : m_pimpl(std::move(impl)) {}
size_t InferModel::InferStream::get_frame_size() const { return m_pimpl->bytes; }
hailo_3d_image_shape_t InferModel::InferStream::shape() const { std::abort(); }
std::vector<hailo_quant_info_t> InferModel::InferStream::get_quant_infos() const { return {{0.f, 1.f, 0.f, 255.f}}; }

static Configured &of(const std::shared_ptr<ConfiguredInferModelBase> &p) { return *reinterpret_cast<Configured *>(p.get()); }

struct Source final : InferModel {
    using Stream = Expected<InferStream>;
    using Names = std::vector<std::string>;
    using Sizes = std::unordered_map<std::string, size_t>;
    Shared &hef_;
    const Names inputs_ = {"m/input_layer1", "m/input_layer2"}, outputs_ = {"m/hidden"};
    explicit Source(Shared &hef) : hef_(hef) {}
    Expected<ConfiguredInferModel> configure() override {
        if (configure_failures) return --configure_failures, make_unexpected(HAILO_INTERNAL_FAILURE);
        ++configures;
        ++hef_.configured;
        ConfiguredInferModel model;
        model.m_pimpl = std::shared_ptr<ConfiguredInferModelBase>(
            reinterpret_cast<ConfiguredInferModelBase *>(new Configured{hef_}),
            [](ConfiguredInferModelBase *p) { delete reinterpret_cast<Configured *>(p); });
        return model;
    }
    void set_batch_size(uint16_t) override {}
    Stream input(const std::string &name) override {
        return InferStream(std::make_shared<InferStream::Impl>(InferStream::Impl{name == inputs_[0] ? 2u : 1u}));
    }
    Stream output(const std::string &) override { return InferStream(std::make_shared<InferStream::Impl>(InferStream::Impl{2u})); }
    const Names &get_input_names() const override { return inputs_; }
    const Names &get_output_names() const override { return outputs_; }
    const Hef &hef() const override { std::abort(); }
    void set_power_mode(hailo_power_mode_t) override { std::abort(); }
    void set_hw_latency_measurement_flags(hailo_latency_measurement_flags_t) override { std::abort(); }
    Stream input() override { std::abort(); }
    Stream output() override { std::abort(); }
    const std::vector<InferStream> &inputs() const override { std::abort(); }
    const std::vector<InferStream> &outputs() const override { std::abort(); }
    Expected<ConfiguredInferModel> configure_for_ut(std::shared_ptr<AsyncInferRunnerImpl>, const Names &, const Names &, const Sizes,
                                                    const Sizes, std::shared_ptr<ConfiguredNetworkGroup>) override {
        std::abort();
    }
    virtual void set_enable_kv_cache(bool) { std::abort(); } // HailoRT 5 has it, HailoRT 4 does not
};

ConfiguredInferModel::Bindings::Bindings(const Bindings &) = default;
class ConfiguredInferModel::Bindings::InferStream::Impl {
public:
    uint8_t *data = nullptr;
};
ConfiguredInferModel::Bindings::InferStream::InferStream(std::shared_ptr<Impl> impl) : m_pimpl(std::move(impl)) {}
Expected<ConfiguredInferModel::Bindings> ConfiguredInferModel::create_bindings() {
    assert(m_pimpl);
    return Bindings{};
}
Expected<ConfiguredInferModel::Bindings::InferStream> ConfiguredInferModel::Bindings::input(const std::string &name) {
    return InferStream(m_inputs.emplace(name, InferStream(std::make_shared<InferStream::Impl>())).first->second.m_pimpl);
}
Expected<ConfiguredInferModel::Bindings::InferStream> ConfiguredInferModel::Bindings::output(const std::string &name) {
    return InferStream(m_outputs.emplace(name, InferStream(std::make_shared<InferStream::Impl>())).first->second.m_pimpl);
}
hailo_status ConfiguredInferModel::Bindings::InferStream::set_buffer(MemoryView view) {
    m_pimpl->data = static_cast<uint8_t *>(view.m_data);
    return HAILO_SUCCESS;
}
Expected<size_t> ConfiguredInferModel::get_async_queue_size() const { return size_t{8}; }
hailo_status ConfiguredInferModel::activate() {
    if (fault == no_activation) return HAILO_INVALID_OPERATION;
    of(m_pimpl).active = true;
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::deactivate() {
    of(m_pimpl).active = false;
    return fault == no_deactivation ? HAILO_INVALID_OPERATION : HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::set_scheduler_timeout(const std::chrono::milliseconds &time) {
    auto &model = of(m_pimpl);
    if (fault == no_time || model.active) return HAILO_INVALID_OPERATION;
    // Once for a configured model, and before it has a frame whose wake-up this could lose.
    assert(!std::exchange(model.timed, true) && model.in_flight.empty());
    model.hef.endless = time.count() == HAILO_INFINITE;
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::set_scheduler_threshold(uint32_t frames) {
    auto &model = of(m_pimpl);
    if ((fault == no_number && submitted == at) || model.active) return HAILO_INVALID_OPERATION;
    model.hef.number = frames;
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::wait_for_async_ready(std::chrono::milliseconds, uint32_t) {
    return (fault == not_ready || fault == thrown) && submitted == at ? HAILO_TIMEOUT : HAILO_SUCCESS;
}
Expected<AsyncInferJob> ConfiguredInferModel::run_async(const Bindings &bindings, Callback callback) {
    running = &of(m_pimpl);
    if (running->shut) return make_unexpected(HAILO_STREAM_ABORT);
    if ((fault == full || fault == refused) && submitted == at) {
        running->abort();
        return make_unexpected(fault == full ? HAILO_QUEUE_IS_FULL : HAILO_OUT_OF_HOST_MEMORY);
    }
    running->in_flight.push_back({bindings.m_inputs.at("m/input_layer1").m_pimpl->data, bindings.m_outputs.at("m/hidden").m_pimpl->data,
                                  std::move(callback), submitted++});
    most = std::max(most, running->waits_for());
    running->look();
    return AsyncInferJob{};
}
AsyncInferJob::~AsyncInferJob() = default;
AsyncInferJob::AsyncInferJob(AsyncInferJob &&) = default;
AsyncInferJob &AsyncInferJob::operator=(AsyncInferJob &&) = default;
void AsyncInferJob::detach() { m_should_wait_in_dtor = false; }
hailo_status AsyncInferJob::wait(std::chrono::milliseconds) {
    assert(!running->in_flight.empty() && running->in_flight.front().number == waited);
    assert(running->started && "the device would never start");
    if (strays_return) bring_back_strays();
    const uint32_t number = waited++;
    if ((fault == late || fault == lost) && number == at) return HAILO_TIMEOUT;
    Frame frame = std::move(running->in_flight.front());
    running->in_flight.pop_front();
    --running->started;
    running->look();
    frame.finish(fault == aborted && number == at ? HAILO_STREAM_ABORT : HAILO_SUCCESS);
    return HAILO_SUCCESS;
}

static std::map<std::string, Shared> hefs;
struct Host final : VDevice {
    Host() : VDevice(hailo_vdevice_params_t{}) {}
    Expected<ConfiguredNetworkGroupVector> configure(Hef &, const NetworkGroupsParamsMap &) override { std::abort(); }
    Expected<std::vector<std::reference_wrapper<Device>>> get_physical_devices() const override { std::abort(); }
    Expected<std::vector<std::string>> get_physical_devices_ids() const override { std::abort(); }
    Expected<hailo_stream_interface_t> get_default_streams_interface() const override { std::abort(); }
    hailo_status dma_map(void *, size_t, hailo_dma_buffer_direction_t) override { std::abort(); }
    hailo_status dma_unmap(void *, size_t, hailo_dma_buffer_direction_t) override { std::abort(); }
    hailo_status dma_map_dmabuf(int, size_t, hailo_dma_buffer_direction_t) override { std::abort(); }
    hailo_status dma_unmap_dmabuf(int, size_t, hailo_dma_buffer_direction_t) override { std::abort(); }
};
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(const std::string &, const std::string &) { std::abort(); }
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(const MemoryView hef, const std::string &) {
    return std::shared_ptr<InferModel>(new Source(hefs[std::string(static_cast<const char *>(hef.m_data), hef.m_size)]));
}
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(std::shared_ptr<Buffer>, const std::string &) { std::abort(); }
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(Hef, const std::string &) { std::abort(); }
#ifdef TURBO_HAILORT_VDEVICE_CREATE_SESSION
Expected<std::shared_ptr<Session>> VDevice::create_session(uint16_t) const { std::abort(); }
#endif
hailo_status VDevice::before_fork() { std::abort(); }
hailo_status VDevice::after_fork_in_parent() { std::abort(); }
hailo_status VDevice::after_fork_in_child() { std::abort(); }
} // namespace hailort

using namespace turbo_hailo;
constexpr uint32_t VOCAB = 256;

// The vdevice and what the backend keeps beside it (backend::DeviceEntry).
struct Bench {
    hailort::Host device;
    std::recursive_mutex runs;
    std::vector<Model *> models;
    FrameReservations frames;
    Execution mode;
    explicit Bench(Execution mode, size_t jobs = 128) : frames(jobs, size_t{96} << 20), mode(mode) {}

    // Token t's word row is t and 255 - t, and the encoder changes nothing.
    std::unique_ptr<Model> load(const std::string &hef) {
        static const std::vector<float> words = [] {
            std::vector<float> w;
            for (uint32_t t = 0; t < VOCAB; ++t) w.insert(w.end(), {float(t), float(255 - t)});
            return w;
        }();
        ModelDesc desc;
        desc.hef = hef.data();
        desc.hef_bytes = hef.size();
        desc.word_table = words.data();
        desc.vocab = VOCAB;
        desc.hidden = 2;
        desc.heads = desc.seq = 1;
        std::unique_ptr<Model> model;
        assert(!Model::load(device, desc, runs, models, frames, mode, mode == Execution::Standard, model));
        return model;
    }
};

static std::unique_ptr<Session> open(Model &model, uint32_t rows) {
    std::unique_ptr<Session> session;
    const Failure f = Session::create(model, rows, 1, 0, session);
    assert(!f && session);
    return session;
}

// Runs rows of tokens no run before had. A run that ends well gives each row its own vector.
static Failure run(Session &session, uint32_t rows) {
    static uint32_t next;
    std::vector<int32_t> tokens(rows), mask(rows, 1);
    for (auto &t : tokens) t = int32_t(next++ % VOCAB);
    Rows r;
    r.ids = tokens.data();
    r.mask = mask.data();
    r.batch = rows;
    r.seq = r.row_stride = 1;
    r.output_dim = 2;
    assert(!session.write(r));
    submitted = waited = 0;
    std::vector<float> out(2 * rows, -1.f);
    uint64_t h2d = 0, d2h = 0;
    const Failure f = session.run(out.data(), h2d, d2h);
    if (!f)
        for (uint32_t i = 0; i < rows; ++i) assert(out[2 * i] == float(tokens[i]) && out[2 * i + 1] == float(255 - tokens[i]));
    return f;
}

static void set(Fault what, uint32_t frame) {
    fault = what;
    at = frame;
}

// The run fails as the fault says, and then nothing goes wrong any more.
static void fails(Session &session, uint32_t rows, Fault what, uint32_t frame, const char *message) {
    set(what, frame);
    try {
        const Failure f = run(session, rows);
        assert(what != thrown && f.code == TURBO_E_RUNTIME && f.message.find(message) != std::string::npos);
    } catch (const StatusFormattingError &) {
        assert(what == thrown);
    }
    set(none, 0);
}

// When the other model of the HEF is loaded: before the run that fails, right
// after it, or once a run went well again. Without the other one a run has the
// device wait for the frames of a pass, and a run that fails can leave some
// waiting and the number behind.
enum class Twin { beside, after_the_failure, after_the_next_run };

// After one run failed, the same session, one made before it and one made
// after it give right vectors, and so do another model of the same HEF and one
// of another HEF.
static void one_fault(Execution mode, uint32_t rows, Fault what, uint32_t frame, const char *message, Twin when) {
    Bench bench(mode);
    const std::string hef = "a hef", copy = hef, other = "b hef";
    const uint32_t few = std::min(rows, 3u);
    auto model = bench.load(hef), stranger = bench.load(other);
    auto session = open(*model, rows), older = open(*model, few), strangers = open(*stranger, few);
    std::unique_ptr<Model> twin;
    std::unique_ptr<Session> twins;
    auto load_twin = [&](Twin now) {
        if (now != when) return;
        twin = bench.load(copy);
        twins = open(*twin, few);
        assert(!run(*twins, few));
    };
    load_twin(Twin::beside);
    const bool beside = twin != nullptr;
    assert(bench.models.size() == 2u + beside && hailort::hefs[hef].configured == 1u + beside && hailort::hefs[other].configured == 1);
    for (auto *s : {&session, &older, &strangers}) assert(!run(**s, few));
    const auto kept = stranger->configured_.get();
    const auto before = configures;

    fails(*session, rows, what, frame, message);
    assert(!model->configured_ && !(beside && twin->configured_) && stranger->configured_.get() == kept);
    // Nothing is left with the device but a frame it does not give back. A
    // refused one never does, and the backend takes only a Hailo-8's word that
    // its queue was full. The next run gives the slot up.
    const bool held = what == refused || (what == full && mode != Execution::Standard);
    assert(strays.size() == (what == lost) && bench.frames.active_ == strays.size() + held && bench.frames.retired() == 0);
    load_twin(Twin::after_the_failure);
    // A lost frame can come back in the middle of that run.
    strays_return = true;
    assert(!run(*session, rows) && strays.empty() && configures == before + 1 + (when == Twin::after_the_failure));
    strays_return = false;
    assert(bench.frames.active_ == held && bench.frames.retired() == held);
    load_twin(Twin::after_the_next_run);

    auto newer = open(*model, rows);
    for (int again = 0; again < 2; ++again)
        for (auto *s : {&session, &older, &newer, &twins, &strangers}) assert(!run(**s, few));
    // Each of the two is configured once after the failure, for its own next run.
    assert(configures == before + 2);
}

// Runs that fail one after another, on one session and on two models of a HEF.
static void faults_in_a_row(Execution mode, bool beside) {
    Bench bench(mode);
    const std::string hef = "a hef";
    auto model = bench.load(hef), twin = beside ? bench.load(hef) : nullptr;
    auto session = open(*model, 12), other = open(beside ? *twin : *model, 12);
    for (uint32_t frame = 0; frame < 12; ++frame) {
        for (const Fault what : {refused, late, aborted, not_ready}) {
            fails(*session, 12, what, frame, "");
            fails(*other, 12, what, 11 - frame, "");
        }
        assert(!run(*session, 12) && !run(*other, 12) && bench.frames.retired() == 2 * (frame + 1));
    }
}

// HailoRT refuses a run the time to wait or a number: the run fails before it
// submits the frame it asked for, and the next one asks anew.
static void numbers_refused(Execution mode) {
    Bench bench(mode);
    const std::string hef = "a hef";
    auto model = bench.load(hef);
    auto session = open(*model, 5);
    fails(*session, 5, no_time, 0, "set_scheduler_timeout");
    assert(submitted == 0);
    fails(*session, 5, no_number, 0, "set_scheduler_threshold");
    assert(submitted == 0);
    if (mode != Execution::Scheduled10H1) {
        const uint32_t last = 5 * model->copies() - 1;
        fails(*session, 5, no_number, last, "set_scheduler_threshold");
        assert(submitted == last);
    }
    fails(*session, 5, no_time, 0, "set_scheduler_timeout");
    assert(!run(*session, 5) && bench.frames.active_ == 0);
}

// A run has the device wait for the frames of a pass, unless another model of
// the HEF is loaded: HailoRT would wait for those frames when it refuses one.
static void only_a_model_alone_waits(Execution mode) {
    Bench bench(mode);
    const std::string hef = "a hef", other = "b hef";
    auto model = bench.load(hef), stranger = bench.load(other);
    auto asks = [](Model &m) {
        most = 0;
        assert(!run(*open(m, 4), 4));
        return most;
    };
    const bool gathers = mode == Execution::Standard || mode == Execution::Scheduled10H32;
    const uint32_t alone = gathers ? 4 : 1;
    assert(asks(*model) == alone);
    auto twin = bench.load(hef), third = bench.load(hef);
    assert(asks(*model) == 1 && asks(*twin) == 1 && asks(*third) == 1 && asks(*stranger) == alone);
    twin.reset();
    assert(asks(*model) == 1 && asks(*third) == 1);
    stranger.reset();
    assert(asks(*model) == 1 && asks(*third) == 1);
    model.reset();
    assert(asks(*third) == alone);
}

// A model that cannot be configured again fails the runs and the new sessions
// until it can.
static void configuring_fails(Execution mode) {
    Bench bench(mode);
    const std::string hef = "a hef";
    auto model = bench.load(hef);
    auto session = open(*model, 2), older = open(*model, 2);
    fails(*session, 2, refused, 1, "run_async");
    configure_failures = 3;
    assert(run(*session, 2).message.find("configure") != std::string::npos);
    std::unique_ptr<Session> none_yet;
    assert(Session::create(*model, 2, 1, 0, none_yet).message.find("configure") != std::string::npos && !none_yet);
    assert(run(*older, 2).message.find("configure") != std::string::npos && configure_failures == 0);
    assert(!run(*session, 2) && !run(*older, 2) && !run(*open(*model, 2), 2));
}

// Frames that never come back keep their memory, whatever is released, until
// the device's budget is full. One that does come back makes room for a run.
static void lost_frames_keep_their_memory(Execution mode, uint32_t copies) {
    Bench bench(mode, 5);
    const std::string hef = "a hef";
    auto model = bench.load(hef);
    auto session = open(*model, 1);
    for (size_t lost_so_far = 0; lost_so_far < 6 - copies; ++lost_so_far) {
        assert(strays.size() == lost_so_far && bench.frames.active_ == lost_so_far);
        fails(*session, 1, lost, 0, "frame 0");
    }
    // One place is left where a row takes two, or none where it takes one.
    const size_t kept = strays.size();
    for (int again = 0; again < 2; ++again) {
        assert(run(*session, 1).message.find("frame budget is full: frames of earlier runs have not come back") != std::string::npos);
        assert(bench.frames.active_ == kept);
    }
    session.reset();
    assert(bench.frames.retired() == kept);
    session = open(*model, 1);
    strays.back().done(hailort::AsyncInferCompletionInfo(HAILO_STREAM_ABORT));
    strays.pop_back();
    assert(!run(*session, 1) && bench.frames.retired() == kept - 1);
    // The session and the model go first.
    fails(*session, 1, lost, 0, "frame 0");
    session.reset();
    model.reset();
    assert(bench.models.empty() && bench.frames.retired() == kept);
    bring_back_strays();
    assert(bench.frames.active_ == 0 && bench.frames.retired() == 0);
}

int main() {
    struct Mode {
        Execution mode;
        uint32_t copies;
    };
    for (const auto [mode, copies] : {Mode{Execution::Standard, 1}, {Execution::Direct10H, 2}, {Execution::Scheduled10H1, 2},
                                      {Execution::Scheduled10H32, 2}}) {
        // One row, a few, and more than the window of 8 frames holds.
        for (const uint32_t rows : {1u, 2u, 5u, 21u}) {
            for (const Twin when : {Twin::beside, Twin::after_the_failure, Twin::after_the_next_run}) {
                for (uint32_t frame = 0; frame < rows * copies; ++frame) {
                    one_fault(mode, rows, full, frame, "run_async", when);
                    one_fault(mode, rows, refused, frame, "run_async", when);
                    one_fault(mode, rows, not_ready, frame, "wait_for_async_ready", when);
                    one_fault(mode, rows, thrown, frame, "", when);
                    one_fault(mode, rows, aborted, frame, "frame ", when);
                    one_fault(mode, rows, late, frame, "frame ", when);
                    one_fault(mode, rows, lost, frame, "frame ", when);
                    if (copies == 2) one_fault(mode, rows, changed, frame, "output verification failed", when);
                }
                if (copies == 2) one_fault(mode, rows, zero, 0, "output verification failed for row 0", when);
                if (mode == Execution::Direct10H) {
                    one_fault(mode, rows, no_activation, 0, "activate", when);
                    one_fault(mode, rows, no_deactivation, 0, "deactivate", when);
                }
            }
        }
        only_a_model_alone_waits(mode);
        if (mode != Execution::Direct10H) numbers_refused(mode);
        for (const bool beside : {false, true}) faults_in_a_row(mode, beside);
        configuring_fails(mode);
        lost_frames_keep_their_memory(mode, copies);
    }
}
