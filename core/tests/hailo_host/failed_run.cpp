/* SPDX-License-Identifier: Apache-2.0
 * What a run that failed leaves to the runs after it: the real Model, Session
 * and Release over a stand-in for HailoRT. The stand-in does what HailoRT 4.23.0
 * was seen to do on a Hailo-8 and 5.5.0 on a Hailo-10H:
 *
 * - Frames are done in the order they were submitted. The device starts on them
 *   once as many wait as the scheduler was asked for. HailoRT keeps that number
 *   by HEF, beyond any release, and heeds it only with a time to wait.
 * - A submission HailoRT refuses shuts the configured model down. Its frames
 *   come back with HAILO_STREAM_ABORT, and it refuses every later one with that
 *   status. Beside another configured model of the same HEF it waits first until
 *   they are done, and those the device has not started on never are.
 * - The release of a configured model brings its frames back in the same way,
 *   unless another model of the same HEF is configured. Then it waits until they
 *   are done. No release here may come to that. In direct mode models share
 *   nothing.
 * - A device that is silent gives no frame back, and the release of their model
 *   waits until HailoRT gives them up after minutes.
 * - A frame it gave up can still come back. HailoRT 4 then uses the model the
 *   frame ran on, HailoRT 5 does not.
 * - HailoRT 4 tells the chip once that a model stops, when the last one of its
 *   HEF goes. If the chip was silent then, the next frames are refused, of
 *   whichever model, until it has heard of a stop.
 * - HailoRT 4 closes the streams of the HEF that ran before it runs another. If
 *   the chip is silent then, they stay closed, and the HEF counts as the one that
 *   runs.
 * - HailoRT 4 starts two threads for a stream at most when it configures a model.
 *   If it cannot, it never takes the model back.
 * - Bindings hold buffers by name, and serve any configured model of the HEF. */
#include "embed.h"
#include "frame_reservations.h"
#include "threads.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <new>
#include <set>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using Callback = std::function<void(const hailort::AsyncInferCompletionInfo &)>;

enum Fault {
    none, full, refused, not_ready, thrown, aborted, changed, zero, late, lost, goes_silent, no_time, no_number, no_activation, no_deactivation
};
// What goes wrong in a run, and with which of its frames. A release can outlast
// the run.
static std::atomic<Fault> fault;
static std::atomic<uint32_t> at;
static uint32_t submitted, waited;
static unsigned configures, configure_failures, hefs_read;
struct StatusFormattingError {};

// The first allocation to fail on this thread, counted from now on, or -1 for
// every one. And the same from the moment the late frame is reported.
static thread_local int no_memory;
static int no_memory_when_late;
[[gnu::noinline]] void *operator new(size_t bytes) {
    void *p = no_memory < 0 || (no_memory && --no_memory == 0) ? nullptr : std::malloc(bytes);
    if (!p) throw std::bad_alloc{};
    return p;
}
[[gnu::noinline]] void operator delete(void *p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void *p, size_t) noexcept { std::free(p); }
// HailoRT's own allocations do not count.
struct Theirs {
    const int ours = std::exchange(no_memory, 0);
    ~Theirs() { no_memory = ours; }
};

// How HailoRT is with the device: in this process as HailoRT 4 on a Hailo-8, and
// with its scheduler, or neither.
static bool in_process, scheduled;
struct Shared;
// The device, under its lock: whether it is silent, whether HailoRT has given up
// on it, whether it still has the state of a model it was not heard to stop, and
// the HEF whose streams HailoRT 4 has on it.
static std::mutex device;
static std::condition_variable news;
static bool silent, given_up, leftover;
static Shared *current;
// How often HailoRT 4 was asked who the chip is, what it says when there is no
// answer (it throws for HAILO_SUCCESS), and whether the next answer is the last.
static unsigned questions;
static hailo_status no_answer = HAILO_DRIVER_TIMEOUT;
static bool last_answer;
static void tell(bool is_silent, bool gives_up) {
    std::lock_guard<std::mutex> lock(device);
    silent = is_silent;
    given_up = gives_up;
    news.notify_all();
}

struct Configured;
static std::set<const Configured *> alive;
struct Frame {
    const uint8_t *in;
    uint8_t *out;
    Callback done;
    uint32_t number;
    const Configured *model;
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
        assert((!in_process || alive.count(stray.model)) && "HailoRT 4 would use a model that is gone");
        stray.out[0] = stray.out[1] = 0xee;
        stray.done(hailort::AsyncInferCompletionInfo(HAILO_SUCCESS));
    }
    strays.clear();
}

// What HailoRT keeps by HEF, and one configured model of it.
struct Shared {
    unsigned configured = 0;
    bool closed = false; // its streams, though it counts as the one that runs
    uint32_t number = 1;
    bool endless = false;
};
// The largest number that was in force when a frame was submitted.
static uint32_t most;
struct Configured {
    Shared &hef;
    const std::weak_ptr<int> source; // of the model it was made from, which is to outlive it
    bool shut = false, active = false, timed = false, gone = false;
    std::deque<Frame> in_flight{};
    size_t started = 0; // of those, from the front
    Configured(Shared &hef, const std::shared_ptr<int> &source) : hef(hef), source(source) {
        std::lock_guard<std::mutex> lock(device);
        ++hef.configured;
        alive.insert(this);
    }
    // An activated model has no scheduler.
    uint32_t waits_for() const { return hef.endless && !active ? hef.number : 1; }
    void look() {
        if (in_flight.size() - started >= waits_for()) started = in_flight.size();
    }
    void abort() {
        shut = true;
        started = 0;
        for (; !in_flight.empty(); in_flight.pop_front()) {
            if (fault == lost && in_flight.front().number == at) strays.push_back(in_flight.front());
            else in_flight.front().finish(HAILO_STREAM_ABORT);
        }
    }
    void release() {
        if (gone) return;
        gone = true;
        std::unique_lock<std::mutex> lock(device);
        assert((in_flight.empty() || hef.configured == 1 || !scheduled) && "HailoRT would wait for these frames");
        if (--hef.configured == 0 && in_process) {
            hef.closed = false;
            if (current == &hef) current = nullptr, leftover = silent;
        }
        if (silent && !in_flight.empty()) {
            news.wait(lock, [] { return given_up; });
            strays.insert(strays.end(), in_flight.begin(), in_flight.end());
            in_flight.clear();
        }
        abort();
    }
    ~Configured() {
        assert(!source.expired());
        release();
        std::lock_guard<std::mutex> lock(device);
        alive.erase(this);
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
    const std::shared_ptr<int> life_ = std::make_shared<int>();
    const Names inputs_ = {"m/input_layer1", "m/input_layer2"}, outputs_ = {"m/hidden"};
    explicit Source(Shared &hef) : hef_(hef) {}
    Expected<ConfiguredInferModel> configure() override {
        const Theirs own;
        if (configure_failures) return --configure_failures, make_unexpected(HAILO_INTERNAL_FAILURE);
        if (silent) return make_unexpected(HAILO_TIMEOUT);
        if (in_process) {
            const auto count = [this](int more) {
                std::lock_guard<std::mutex> lock(device);
                hef_.configured += more;
            };
            count(1);
            {
                struct Started {
                    std::mutex gate;
                    std::vector<std::thread> threads;
                    Started() { gate.lock(); }
                    ~Started() {
                        gate.unlock();
                        for (auto &t : threads) t.join();
                    }
                } started;
                while (started.threads.size() < 2 * (inputs_.size() + outputs_.size()))
                    started.threads.emplace_back([&started] { std::lock_guard<std::mutex> wait(started.gate); });
            }
            count(-1);
        }
        ++configures;
        ConfiguredInferModel model;
        model.m_pimpl = std::shared_ptr<ConfiguredInferModelBase>(
            reinterpret_cast<ConfiguredInferModelBase *>(new Configured(hef_, life_)),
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
// Only the thread that releases a failed run's models calls it. That thread is
// to need no memory of its own.
hailo_status ConfiguredInferModel::shutdown() {
    no_memory = 0;
    of(m_pimpl).release();
    no_memory = -1;
    if (fault == thrown) throw StatusFormattingError{};
    return HAILO_SUCCESS;
}
hailo_status ConfiguredInferModel::wait_for_async_ready(std::chrono::milliseconds, uint32_t) {
    return (fault == not_ready || fault == thrown) && submitted == at ? HAILO_TIMEOUT : HAILO_SUCCESS;
}
Expected<AsyncInferJob> ConfiguredInferModel::run_async(const Bindings &bindings, Callback callback) {
    const Theirs own;
    running = &of(m_pimpl);
    if (running->shut) return make_unexpected(HAILO_STREAM_ABORT);
    if ((fault == full || fault == refused) && submitted == at) {
        assert((running->hef.configured == 1 || running->started == running->in_flight.size()) && "HailoRT would wait for frames that never start");
        running->abort();
        return make_unexpected(fault == full ? HAILO_QUEUE_IS_FULL : HAILO_OUT_OF_HOST_MEMORY);
    }
    std::lock_guard<std::mutex> lock(device);
    if (in_process && current != &running->hef) {
        if (!silent) current = &running->hef;
        else if (current) current->closed = true;
    }
    running->in_flight.push_back({bindings.m_inputs.at("m/input_layer1").m_pimpl->data, bindings.m_outputs.at("m/hidden").m_pimpl->data,
                                  std::move(callback), submitted++, running});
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
    hailo_status status = fault == aborted && number == at ? HAILO_STREAM_ABORT : HAILO_SUCCESS;
    {
        std::lock_guard<std::mutex> lock(device);
        if (fault == goes_silent && number == at) silent = true;
        if (silent) return HAILO_TIMEOUT;
        if (leftover) status = HAILO_INVALID_OPERATION;
        if (running->hef.closed) status = HAILO_STREAM_NOT_ACTIVATED;
    }
    if ((fault == late || fault == lost) && number == at) return no_memory = no_memory_when_late, HAILO_TIMEOUT;
    Frame frame = std::move(running->in_flight.front());
    running->in_flight.pop_front();
    --running->started;
    running->look();
    frame.finish(status);
    return HAILO_SUCCESS;
}

// The chip, which only HailoRT 4 is to be asked for, and is there only to be asked.
alignas(Device) static unsigned char chip_memory[sizeof(Device)];
static Device &chip = *reinterpret_cast<Device *>(chip_memory);
Expected<hailo_core_information_t> Device::core_identify() {
    std::lock_guard<std::mutex> lock(device);
    assert(in_process && this == &chip);
    ++questions;
    if (silent) {
        if (no_answer == HAILO_SUCCESS) throw std::bad_alloc{};
        return make_unexpected(no_answer);
    }
    silent = std::exchange(last_answer, false);
    return hailo_core_information_t{};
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
    ++hefs_read;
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
using namespace std::chrono_literals;
constexpr uint32_t VOCAB = 256;

// The vdevice and what the backend keeps beside it (backend::DeviceEntry). The
// frame table outlives it, and so do the models that stay in it.
struct Bench {
    FrameReservations frames;
    hailort::Host vdevice;
    std::recursive_mutex runs;
    std::vector<Model *> models;
    Execution mode;
    std::optional<Release> release;
    explicit Bench(Execution mode, size_t jobs = 128) : frames(jobs, size_t{96} << 20), mode(mode) {
        in_process = mode == Execution::Standard;
        scheduled = mode != Execution::Direct10H;
        current = nullptr;
        leftover = false;
        questions = 0;
        tell(false, false);
        release.emplace(frames, in_process ? &hailort::chip : nullptr);
    }
    ~Bench() {
        release.reset();
        assert(models.empty() && alive.size() == kept() && "a configured model would outlive the vdevice");
    }

    // Token t's word row is t and 255 - t, and the encoder changes nothing.
    Failure load(const std::string &hef, std::unique_ptr<Model> &model) {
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
        return Model::load(vdevice, desc, runs, models, frames, *release, mode, in_process, model);
    }
    std::unique_ptr<Model> load(const std::string &hef) {
        std::unique_ptr<Model> model;
        const Failure f = load(hef, model);
        assert(!f && model);
        return model;
    }

    // The models that stay because HailoRT gave up a frame of theirs.
    size_t kept() const {
        size_t n = 0;
        for (auto *model = frames.kept_.get(); model; model = model->next.get()) ++n;
        return n;
    }
};

static std::unique_ptr<Session> open(Model &model, uint32_t rows) {
    std::unique_ptr<Session> session;
    const Failure f = Session::create(model, rows, 1, 0, session);
    assert(!f && session);
    return session;
}

// The first allocation of the next run to fail.
static int no_memory_in_run;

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
    no_memory = no_memory_in_run;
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

static bool says(const Failure &f, const char *start) { return f.code == TURBO_E_RUNTIME && f.message.rfind(start, 0) == 0; }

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
    const auto load_twin = [&](Twin now) {
        if (now != when) return;
        twin = bench.load(copy);
        twins = open(*twin, few);
        assert(!run(*twins, few));
    };
    load_twin(Twin::beside);
    const bool beside = twin != nullptr;
    assert(bench.models.size() == 2u + beside && hailort::hefs[hef].configured == 1u + beside && hailort::hefs[other].configured == 1);
    for (auto *s : {&session, &older, &strangers}) assert(!run(**s, few));
    const auto untouched = stranger->configured_.get();
    const auto before = configures;

    fails(*session, rows, what, frame, message);
    // In direct mode the twin shares nothing with the model, and stays.
    const bool direct = mode == Execution::Direct10H;
    assert(!model->configured_ && (!beside || bool(twin->configured_) == direct) && stranger->configured_.get() == untouched);
    // HailoRT 4 uses the model of a frame it does not give back until it does.
    // Nothing else of the run is left when it returns.
    assert(bench.kept() == (in_process && what == lost) && alive.size() == 1u + (direct && beside) + bench.kept() && questions == in_process);
    // Nothing is left with the device but a frame it does not give back. A
    // refused one never does, and the backend takes only a Hailo-8's word that
    // its queue was full. The next run gives the slot up.
    const bool held = what == refused || (what == full && !in_process);
    assert(strays.size() == (what == lost) && bench.frames.active_ == strays.size() + held && bench.frames.retired() == 0);
    load_twin(Twin::after_the_failure);
    // A lost frame can come back in the middle of that run. The run makes the
    // model anew, and each slot whose frame did not come back. In process it
    // first tries whether there are threads for HailoRT.
    const auto busy = std::count_if(session->slots_.begin(), session->slots_.end(), [](const auto &slot) { return slot->busy; });
    strays_return = true;
    assert(!run(*session, rows) && strays.empty() && configures == before + 1 + (when == Twin::after_the_failure));
    assert(session->allocs() == 2u + 7 * in_process + 6 * busy);
    strays_return = false;
    assert(bench.frames.active_ == held && bench.frames.retired() == held);
    load_twin(Twin::after_the_next_run);

    auto newer = open(*model, rows);
    for (int again = 0; again < 2; ++again)
        for (auto *s : {&session, &older, &newer, &twins, &strangers}) assert(!run(**s, few));
    // Each that went is configured once more, for its own next run.
    assert(configures == before + (direct && beside ? 1 : 2) && session->allocs() == 0 && twins->allocs() == 0);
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
    // One that could not be loaded is not beside it.
    configure_failures = 1;
    std::unique_ptr<Model> not_loaded;
    assert(bench.load(hef, not_loaded) && !not_loaded && asks(*model) == alone);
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
    assert(says(run(*session, 2), "configure"));
    std::unique_ptr<Session> none_yet;
    assert(says(Session::create(*model, 2, 1, 0, none_yet), "configure") && !none_yet);
    assert(says(run(*older, 2), "configure") && configure_failures == 0);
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
    const size_t held = strays.size();
    for (int again = 0; again < 2; ++again) {
        assert(says(run(*session, 1), "the Hailo device frame budget is full: frames of earlier runs have not come back"));
        assert(bench.frames.active_ == held);
    }
    session.reset();
    assert(bench.frames.retired() == held);
    session = open(*model, 1);
    strays.back().done(hailort::AsyncInferCompletionInfo(HAILO_STREAM_ABORT));
    strays.pop_back();
    assert(!run(*session, 1) && bench.frames.retired() == held - 1);
    // The session and the model go first.
    fails(*session, 1, lost, 0, "frame 0");
    session.reset();
    model.reset();
    assert(bench.models.empty() && bench.frames.retired() == held);
    bring_back_strays();
    assert(bench.frames.active_ == 0 && bench.frames.retired() == 0);
}

static const char DOES_NOT_ANSWER[] = "the device does not answer: stand-in";
static const char STILL_HOLDS[] = "the device still holds the frames of a run that failed";

// The device goes silent, at a frame of a run or before one, after a run on
// another HEF. Until it answers, every run on it soon fails and says why, and so
// does a new session and a new model. Then whichever comes first works at once.
// Without another model of the HEF beside it, frames that wait for others are
// left as well.
static void silence(Execution mode, uint32_t rows, int frame, unsigned first, hailo_status says_nothing, bool beside) {
    Bench bench(mode);
    const std::string hef = "a hef", other = "b hef", third = "c hef";
    auto model = bench.load(hef), twin = beside ? bench.load(hef) : nullptr, stranger = bench.load(other);
    auto session = open(*model, rows), older = open(*model, rows), twins = open(beside ? *twin : *model, rows), strangers = open(*stranger, rows);
    const auto all_run = [&] {
        for (auto *s : {&session, &older, &twins, &strangers}) assert(!run(**s, rows));
        assert(bench.frames.active_ == 0);
    };
    all_run();
    // Where there is no asking, the waits are for nothing.
    bench.release->wait_ = in_process ? 1min : 2ms;
    no_answer = says_nothing;
    const auto before = configures, read = hefs_read;
    if (frame < 0) tell(true, false);
    fails(*session, rows, goes_silent, std::max(frame, 0), "frame ");
    assert(bench.frames.active_ > 0 && !model->configured_);
    // HailoRT 4 may have closed any model's streams.
    assert((!beside || bool(twin->configured_) == !scheduled) && bool(stranger->configured_) == !in_process);

    const char *const why = in_process ? DOES_NOT_ANSWER : STILL_HOLDS;
    for (int again = 0; again < 2; ++again) {
        for (auto *s : {&session, &older, &twins, &strangers}) assert(says(run(**s, rows), why));
        std::unique_ptr<Session> no_session;
        std::unique_ptr<Model> no_model;
        assert(says(Session::create(*model, rows, 1, 0, no_session), why) && !no_session);
        for (const auto *h : {&hef, &other, &third}) assert(says(bench.load(*h, no_model), why) && !no_model);
    }
    // Each asks once, and a load before it gives HailoRT the HEF.
    assert(questions == (in_process ? 1 + 2 * 8 : 0) && configures == before && hefs_read == read);
    bench.release->wait_ = 1min;
    if (!in_process) {
        // HailoRT gives the frames up, and they come back in the middle of the
        // next run.
        tell(true, true);
        assert(says(run(*session, rows), "configure") && !strays.empty() && bench.frames.active_ == strays.size());
        strays_return = true;
    }
    tell(false, false);
    unsigned more = 0;
    switch (first) {
    case 0: assert(!run(*session, rows)); break;
    case 1: assert(!run(*older, rows)); break;
    case 2: assert(!run(*twins, rows)); break;
    case 3: assert(!run(*strangers, rows)); break;
    case 4: assert(!run(*open(*model, rows), rows)); break;
    default: {
        auto newer = bench.load(first == 5 ? hef : third);
        assert(!run(*open(*newer, rows), rows));
        more = 1;
    }
    }
    assert(strays.empty() && bench.frames.active_ == 0 && bench.kept() == 0);
    strays_return = false;
    all_run();
    assert(configures == before + more + 1 + in_process + (beside && scheduled));
    // It is over: after the next failure nothing but the model is made anew.
    fails(*session, rows, late, 0, "frame 0");
    const auto then = configures;
    assert(!run(*session, rows) && configures == then + 1);
    // A refused frame would hold its place. None was refused.
    session.reset();
    assert(bench.frames.active_ == 0 && bench.frames.retired() == 0);
}

// The device goes silent right after it answered. So it does not hear that the
// model stops, and HailoRT 4 waits until it gives up. The first run after that
// fails, and the next one is right.
static void silent_after_its_answer() {
    Bench bench(Execution::Standard);
    const std::string hef = "a hef", other = "b hef";
    auto model = bench.load(hef), stranger = bench.load(other);
    auto session = open(*model, 5), strangers = open(*stranger, 5);
    assert(!run(*session, 5) && !run(*strangers, 5));
    bench.release->wait_ = 2ms;
    last_answer = true;
    fails(*session, 5, late, 2, "frame 2");
    for (int again = 0; again < 2; ++again) assert(says(run(*session, 5), STILL_HOLDS) && says(run(*strangers, 5), STILL_HOLDS));
    assert(silent && questions == 1);
    tell(true, true);
    bench.release->wait_ = 1min;
    assert(!bench.release->over() && bench.kept() == 1 && bench.frames.active_ == strays.size());
    tell(false, false);
    assert(says(run(*strangers, 5), "frame 0: stand-in (6)"));
    bring_back_strays();
    for (int again = 0; again < 2; ++again) assert(!run(*session, 5) && !run(*strangers, 5));
}

// The sessions and models of a silent device go at once. The device waits until
// HailoRT has given up the frames, which can still come back afterwards.
static void closing_in_silence(Execution mode, uint32_t copies, bool beside) {
    Bench bench(mode);
    const std::string hef = "a hef", other = "b hef";
    auto model = bench.load(hef), twin = beside ? bench.load(hef) : nullptr, stranger = bench.load(other);
    auto session = open(*model, 5), strangers = open(*stranger, 5);
    assert(!run(*session, 5) && !run(*strangers, 5));
    bench.release->wait_ = in_process ? 1min : 2ms;
    const auto start = std::chrono::steady_clock::now();
    fails(*session, 5, goes_silent, 2 * copies, "frame ");
    session.reset();
    strangers.reset();
    for (auto *m : {&model, &twin, &stranger}) m->reset();
    assert(std::chrono::steady_clock::now() - start < 30s && questions == in_process);
    auto closed = std::async(std::launch::async, [&] { bench.release.reset(); });
    assert(closed.wait_for(100ms) == std::future_status::timeout);
    tell(true, true);
    closed.get();
    assert(!strays.empty() && bench.frames.active_ == strays.size() && bench.kept() == in_process);
    bring_back_strays();
    assert(bench.frames.active_ == 0 && bench.frames.retired() == 0);
}

// A process that can have too few more threads opens no device, and where HailoRT
// 4 runs in it, no model. A run that fails needs none, not even on a silent
// device. HailoRT 4 needs up to six at once to make the model anew. While there
// are fewer, every run says so, and nothing of that is left afterwards.
static void too_few_threads(Execution mode, uint32_t copies) {
    Bench bench(mode);
    const std::string hef = "a hef";
    auto model = bench.load(hef), twin = bench.load(hef);
    auto session = open(*model, 5), twins = open(*twin, 5);
    for (const int left : {0, 1, 5, 6}) {
        const bool refuses = in_process && left < 6;
        const auto runs = [&](Session &s) {
            const auto count = configures;
            const Failure f = run(s, 5);
            assert(threads_left == left);
            return refuses ? says(f, "a thread for HailoRT: ") && configures == count : !f;
        };
        threads_left = left;
        try {
            const Release another(bench.frames, nullptr);
            assert(left > 0);
        } catch (const std::system_error &) {
            assert(left == 0);
        }
        std::unique_ptr<Model> third;
        const Failure f = bench.load(hef, third);
        assert(refuses ? says(f, "a thread for HailoRT: ") && !third : !f);
        third.reset();
        fails(*session, 5, refused, 2, "run_async");
        for (int again = 0; again < 2; ++again) assert(runs(*session) && runs(*twins));

        bench.release->wait_ = in_process ? 1min : 2ms;
        threads_left = PLENTY;
        assert(!run(*session, 5) && !run(*twins, 5));
        threads_left = left;
        fails(*session, 5, goes_silent, 2 * copies, "frame ");
        assert(says(run(*session, 5), in_process ? DOES_NOT_ANSWER : STILL_HOLDS));
        bench.release->wait_ = 1min;
        if (!in_process) {
            tell(true, true);
            assert(!bench.release->over());
            bring_back_strays();
        }
        tell(false, false);
        for (int again = 0; again < 2; ++again) assert(runs(*twins) && runs(*session));
        threads_left = PLENTY;
        assert(!run(*session, 5) && !run(*twins, 5) && bench.kept() == 0);
    }
}

// Whichever allocation fails after a frame that did, or in a run that would have
// ended well, or if all of them do: the run releases the models, none stays for
// good, and the next run works.
static void no_memory_to_be_had(Execution mode, bool beside) {
    for (const bool after_a_failure : {true, false}) {
        bool failed = true;
        for (int nth = -1; failed; nth += nth < 0 ? 2 : 1) {
            Bench bench(mode);
            const std::string hef = "a hef";
            auto model = bench.load(hef), twin = beside ? bench.load(hef) : nullptr;
            auto session = open(*model, 5), twins = open(beside ? *twin : *model, 5);
            (after_a_failure ? no_memory_when_late : no_memory_in_run) = nth;
            if (after_a_failure) set(late, 2);
            try {
                assert(run(*session, 5).code == (after_a_failure ? TURBO_E_RUNTIME : TURBO_OK));
            } catch (const std::bad_alloc &) {
            }
            failed = nth < 0 || no_memory == 0;
            no_memory = no_memory_when_late = no_memory_in_run = 0;
            set(none, 0);
            if (failed) assert(!model->configured_ && (!beside || bool(twin->configured_) == (mode == Execution::Direct10H)));
            assert(bench.kept() == 0 && bench.frames.active_ == 0);
            assert(!run(*session, 5) && !run(*twins, 5));
        }
    }
}

// No callback can come for a frame we never sent. Fail more often than
// the device has room for, then run on the same device without a fault.
static void no_memory_for_callback() {
    Bench bench(Execution::Standard);
    const std::string hef = "a hef";
    auto model = bench.load(hef);
    for (size_t i = 0; i < 2 * FRAME_LIMIT; ++i) {
        auto session = open(*model, 1);
        no_memory_in_run = 1;
        try {
            (void)run(*session, 1);
            assert(false && "callback allocation should fail");
        } catch (const std::bad_alloc &) {
        }
        no_memory = no_memory_in_run = 0;
        session.reset();
        assert(!submitted && !bench.frames.active_ && !bench.frames.retired() && !bench.frames.used_);
    }
    auto session = open(*model, 1);
    assert(!run(*session, 1) && submitted == 1);
}

int main() {
    alarm(300); // Something waits for a device that says nothing.
    no_memory_for_callback();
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
            for (const int frame : {-1, 0, int((rows - 1) * copies)})
                for (unsigned first = 0; first < 7; ++first)
                    for (const bool beside : {true, false})
                        silence(mode, rows, frame, first, first % 2 ? HAILO_DRIVER_TIMEOUT : first % 4 ? HAILO_DRIVER_OPERATION_FAILED : HAILO_SUCCESS, beside);
        }
        only_a_model_alone_waits(mode);
        if (mode != Execution::Direct10H) numbers_refused(mode);
        for (const bool beside : {true, false}) {
            faults_in_a_row(mode, beside);
            closing_in_silence(mode, copies, beside);
            no_memory_to_be_had(mode, beside);
        }
        configuring_fails(mode);
        lost_frames_keep_their_memory(mode, copies);
        too_few_threads(mode, copies);
    }
    silent_after_its_answer();
}
