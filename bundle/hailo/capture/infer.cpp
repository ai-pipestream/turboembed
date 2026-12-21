// The SDK exposes InferModel in C++. Keep its types and asynchronous buffer
// ownership here. The Rust caller sees one synchronous float32 frame.
#include <hailo/hailort.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace hailort;

void check(hailo_status status, const char *operation) {
    if (status != HAILO_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": HailoRT status " + std::to_string(status));
}

template<typename T> T take(Expected<T> result, const char *operation) {
    check(result.status(), operation);
    return result.release();
}

struct Frame {
    std::array<std::vector<float>, 4> data;
    std::atomic<hailo_status> completion{HAILO_UNINITIALIZED};
};

struct Encoder {
    std::unique_ptr<VDevice> device;
    std::shared_ptr<InferModel> model;
    std::shared_ptr<Frame> frame = std::make_shared<Frame>();
    std::unique_ptr<ConfiguredInferModel> configured;
    std::unique_ptr<ConfiguredInferModel::Bindings> bindings;
    bool active = false;

    ~Encoder() {
        if (active) (void)configured->deactivate();
    }

    void open(const uint8_t *hef, size_t len, size_t seq, size_t hidden, size_t *widths) {
        hailo_vdevice_params_t params{};
        check(hailo_init_vdevice_params(&params), "init_vdevice_params");
        params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_NONE;
        device = take(VDevice::create(params), "create device");
        model = take(device->create_infer_model(MemoryView::create_const(hef, len)), "load HEF");
        if (model->get_input_names().size() != 3 || model->get_output_names().size() != 1)
            throw std::runtime_error("expected three DeBERTa inputs and one output");
        std::array<std::string, 4> names;
        for (const auto &name : model->get_input_names()) {
            const auto suffix = name.substr(name.find_last_of('/') + 1);
            const size_t i = suffix == "input_layer1" ? 0 : suffix == "input_layer2" ? 1 : suffix == "input_layer3" ? 2 : 3;
            if (i == 3 || !names[i].empty()) throw std::runtime_error("unexpected input " + name);
            names[i] = name;
        }
        names[3] = model->get_output_names().front();
        std::array<size_t, 4> size{};
        for (size_t i = 0; i < 4; ++i) {
            auto stream = take(i == 3 ? model->output(names[i]) : model->input(names[i]), "get stream");
            stream.set_format_type(HAILO_FORMAT_TYPE_FLOAT32);
            const auto shape = stream.shape();
            if (shape.height != 1 || shape.width != seq || !shape.features ||
                seq > std::numeric_limits<size_t>::max() / sizeof(float) / shape.features ||
                stream.get_frame_size() != seq * shape.features * sizeof(float))
                throw std::runtime_error("unexpected stream layout for " + names[i]);
            size[i] = shape.features;
        }
        if (size[0] != hidden || size[3] != hidden || size[1] % seq || size[2] != std::max(hidden, size[1]))
            throw std::runtime_error("HEF word, bias, query-mask or output width mismatch");
        configured = std::make_unique<ConfiguredInferModel>(take(model->configure(), "configure"));
        bindings = std::make_unique<ConfiguredInferModel::Bindings>(take(configured->create_bindings(), "bindings"));
        for (size_t i = 0; i < 4; ++i) {
            auto &data = frame->data[i];
            data.resize(seq * size[i]);
            auto stream = take(i == 3 ? bindings->output(names[i]) : bindings->input(names[i]), "bind stream");
            check(stream.set_buffer(MemoryView(data.data(), data.size() * sizeof(float))), "set_buffer");
        }
        check(configured->activate(), "activate");
        active = true;
        widths[0] = size[1];
        widths[1] = size[2];
    }

    void run(const float *words, const float *bias, const float *flags, float *out) {
        const auto timeout = std::chrono::seconds(30);
        auto &data = frame->data;
        std::copy_n(words, data[0].size(), data[0].data());
        std::copy_n(bias, data[1].size(), data[1].data());
        std::copy_n(flags, data[2].size(), data[2].data());
        std::fill(data[3].begin(), data[3].end(), std::numeric_limits<float>::quiet_NaN());
        check(configured->wait_for_async_ready(timeout), "wait for queue");
        frame->completion.store(HAILO_UNINITIALIZED);
        // A timeout can precede the callback. Keep every SDK buffer alive
        // through completion, without retaining pointers into Rust.
        auto job = take(configured->run_async(*bindings, [owner = frame](const AsyncInferCompletionInfo &info) {
            owner->completion.store(info.status);
        }), "run_async");
        check(job.wait(timeout), "wait for frame");
        check(frame->completion.load(), "frame callback");
        std::copy(data[3].begin(), data[3].end(), out);
    }
};

template<typename F> int guard(char *error, size_t capacity, F fn) noexcept {
    try {
        fn();
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "unknown HailoRT exception");
    }
    return 1;
}
}

extern "C" int capture_open(const uint8_t *hef, size_t len, size_t seq, size_t hidden,
                            size_t *widths, void **handle, char *error, size_t capacity) noexcept {
    return guard(error, capacity, [&] {
        auto encoder = std::make_unique<Encoder>();
        encoder->open(hef, len, seq, hidden, widths);
        *handle = encoder.release();
    });
}

extern "C" int capture_run(void *handle, const float *words, const float *bias, const float *flags,
                           float *out, char *error, size_t capacity) noexcept {
    return guard(error, capacity, [&] {
        static_cast<Encoder *>(handle)->run(words, bias, flags, out);
    });
}

extern "C" int capture_finish(void *handle, char *error, size_t capacity) noexcept {
    return guard(error, capacity, [&] {
        auto &encoder = *static_cast<Encoder *>(handle);
        check(encoder.configured->deactivate(), "deactivate");
        encoder.active = false;
    });
}

extern "C" void capture_close(void *handle) noexcept { delete static_cast<Encoder *>(handle); }
