/* SPDX-License-Identifier: Apache-2.0
 * A host fixture for the backend's device registry. HailoRT's scan and
 * VDevice creation are stubbed, so contexts open without a board and the
 * test can see which frame table each physical device reaches, which chip the
 * release of its failed runs asks, and in which order all of it goes. */
#include "backend.cpp"
#include "threads.h"

#include <cassert>
#include <string_view>

namespace {
const char *const scanned[] = {"0000:01:00.0", "0000:02:00.0", "0000:03:00.0"};
// The second device is a Hailo-15H; the scan identifies them in order.
const hailo_device_architecture_t architectures[] = {HAILO_ARCH_HAILO8, HAILO_ARCH_HAILO15H, HAILO_ARCH_HAILO8L};
unsigned opened, closed, identified;
unsigned library = 5; // HailoRT's major version, as hailo_get_library_version gives it
size_t found = sizeof scanned / sizeof scanned[0];
bool service;  // hailo_init_vdevice_params turns on the multi-process service
bool nameless; // a vdevice cannot tell its device
alignas(hailort::Device) unsigned char chips[3][sizeof(hailort::Device)];
hailort::Device *chip(unsigned ordinal) { return reinterpret_cast<hailort::Device *>(chips[ordinal]); }

struct HostVDevice final : hailort::VDevice {
    unsigned ordinal = 0;
    explicit HostVDevice(const hailo_vdevice_params_t &params) : VDevice(params) {
        while (std::string_view(params.device_ids->id) != scanned[ordinal]) ++ordinal;
    }
    ~HostVDevice() override { ++closed; }
    hailort::Expected<hailort::ConfiguredNetworkGroupVector> configure(hailort::Hef &,
                                                                       const hailort::NetworkGroupsParamsMap &) override {
        return hailort::make_unexpected(HAILO_NOT_IMPLEMENTED);
    }
    hailort::Expected<std::vector<std::reference_wrapper<hailort::Device>>> get_physical_devices() const override {
        if (nameless) return hailort::make_unexpected(HAILO_NOT_IMPLEMENTED);
        return std::vector<std::reference_wrapper<hailort::Device>>{*chip(ordinal)};
    }
    hailort::Expected<std::vector<std::string>> get_physical_devices_ids() const override {
        return hailort::make_unexpected(HAILO_NOT_IMPLEMENTED);
    }
    hailort::Expected<hailo_stream_interface_t> get_default_streams_interface() const override {
        return hailort::make_unexpected(HAILO_NOT_IMPLEMENTED);
    }
    hailo_status dma_map(void *, size_t, hailo_dma_buffer_direction_t) override { return HAILO_NOT_IMPLEMENTED; }
    hailo_status dma_unmap(void *, size_t, hailo_dma_buffer_direction_t) override { return HAILO_NOT_IMPLEMENTED; }
    hailo_status dma_map_dmabuf(int, size_t, hailo_dma_buffer_direction_t) override { return HAILO_NOT_IMPLEMENTED; }
    hailo_status dma_unmap_dmabuf(int, size_t, hailo_dma_buffer_direction_t) override { return HAILO_NOT_IMPLEMENTED; }
};
} // namespace

extern "C" {
hailo_status hailo_get_library_version(hailo_version_t *version) {
    *version = {library, 1, 1};
    return HAILO_SUCCESS;
}
const char *hailo_get_status_message(hailo_status) { return "host fixture"; }
hailo_status hailo_scan_devices(hailo_scan_devices_params_t *, hailo_device_id_t *ids, size_t *count) {
    if (*count < found) {
        *count = found;
        return HAILO_INSUFFICIENT_BUFFER;
    }
    for (size_t i = 0; i < found; ++i) {
        ids[i] = {};
        std::strncpy(ids[i].id, scanned[i], sizeof ids[i].id);
    }
    *count = found;
    return HAILO_SUCCESS;
}
hailo_status hailo_create_device_by_id(const hailo_device_id_t *, hailo_device *device) {
    *device = nullptr;
    return HAILO_SUCCESS;
}
hailo_status hailo_identify(hailo_device, hailo_device_identity_t *identity) {
    identity->device_architecture = architectures[identified++ % 3];
    return HAILO_SUCCESS;
}
hailo_status hailo_release_device(hailo_device) { return HAILO_SUCCESS; }
hailo_status hailo_init_vdevice_params(hailo_vdevice_params_t *params) {
    *params = {};
    params->multi_process_service = service;
    return HAILO_SUCCESS;
}
}

namespace hailort {
// libhailort defines VDevice's key function. Defining it here emits the vtable.
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(const std::string &, const std::string &) {
    return make_unexpected(HAILO_NOT_IMPLEMENTED);
}
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(const MemoryView, const std::string &) {
    return make_unexpected(HAILO_NOT_IMPLEMENTED);
}
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(std::shared_ptr<Buffer>, const std::string &) {
    return make_unexpected(HAILO_NOT_IMPLEMENTED);
}
Expected<std::shared_ptr<InferModel>> VDevice::create_infer_model(Hef, const std::string &) {
    return make_unexpected(HAILO_NOT_IMPLEMENTED);
}
#ifdef TURBO_HAILORT_VDEVICE_CREATE_SESSION
// HailoRT 5.3 adds this virtual. The test defines the macro when the
// headers declare it, so the fixture still builds with older headers.
Expected<std::shared_ptr<Session>> VDevice::create_session(uint16_t) const { return make_unexpected(HAILO_NOT_IMPLEMENTED); }
#endif
hailo_status VDevice::before_fork() { return HAILO_SUCCESS; }
hailo_status VDevice::after_fork_in_parent() { return HAILO_SUCCESS; }
hailo_status VDevice::after_fork_in_child() { return HAILO_SUCCESS; }
Expected<std::unique_ptr<VDevice>> VDevice::create(const hailo_vdevice_params_t &params) {
    assert(params.device_count == 1);
    ++opened;
    return std::unique_ptr<VDevice>(new HostVDevice(params));
}
// No chip answers, and HailoRT is done at once with a model it is to stop.
Expected<hailo_core_information_t> Device::core_identify() { return make_unexpected(HAILO_DRIVER_TIMEOUT); }
hailo_status ConfiguredInferModel::shutdown() { return HAILO_SUCCESS; }
} // namespace hailort

static void *open_context(uint32_t ordinal) {
    void *context = nullptr;
    turbo_error err{};
    assert(context_create(ordinal, nullptr, nullptr, &context, &err) == TURBO_OK);
    return context;
}

static std::string refused_context(uint32_t ordinal) {
    void *context = nullptr;
    turbo_error err{};
    assert(context_create(ordinal, nullptr, nullptr, &context, &err) == TURBO_E_DEVICE_UNAVAILABLE && !context);
    return err.message;
}

static void pair_descriptors() {
    turbo_backend_tensor tensors[TURBO_DEBERTA_EMBEDDING_TENSORS]{};
    tensors[TURBO_DEBERTA_WORD_EMBEDDINGS].dtype = TURBO_DTYPE_F32;
    tensors[TURBO_BERT_WORD_EMBEDDINGS].dtype = TURBO_DTYPE_F32;
    turbo_backend_model pair{};
    pair.struct_size = sizeof(pair);
    pair.format = TURBO_FORMAT_HEF_PAIR;
    pair.graph_input = TURBO_INPUT_EMBEDDINGS;
    pair.graph_output = TURBO_OUTPUT_HIDDEN_STATES;
    pair.compute_dtype = TURBO_DTYPE_I8;
    pair.fixed_batch = 1;
    pair.fixed_seq = 32;
    pair.family = TURBO_FAMILY_DEBERTA_V2;
    pair.tensors = tensors;
    pair.tensor_count = TURBO_DEBERTA_EMBEDDING_TENSORS;
    pair.layers = pair.heads = 12;
    pair.hidden = 768;
    pair.artifact = "prefix";
    pair.artifact2 = "suffix";
    pair.artifact_bytes = pair.artifact2_bytes = 6;
    turbo_hailo::ModelDesc model{};
    turbo_error err{};
    assert(describe_model(&pair, model, &err) == TURBO_OK && model.token_live);
    auto rejects = [&](auto change) {
        auto bad = pair;
        change(bad);
        assert(describe_model(&bad, model, &err) == TURBO_E_BUNDLE_INVALID);
        assert(std::string(err.message) == "invalid two-part DeBERTa encoder");
    };
    rejects([](auto &d) { d.layers = 11; });
    rejects([](auto &d) { d.fixed_seq = 31; });
    rejects([](auto &d) { d.hidden = 756; });
    rejects([](auto &d) { d.heads = 8; });
    rejects([](auto &d) { d.struct_size = offsetof(turbo_backend_model, artifact2_bytes); });
    rejects([](auto &d) { d.artifact2 = nullptr; });
    rejects([](auto &d) { d.artifact2_bytes = 0; });
    rejects([](auto &d) {
        d.family = TURBO_FAMILY_BERT;
        d.tensor_count = TURBO_BERT_EMBEDDING_TENSORS;
    });
    pair.format = TURBO_FORMAT_HEF;
    pair.artifact2 = nullptr;
    pair.artifact2_bytes = 0;
    assert(describe_model(&pair, model, &err) == TURBO_OK);
}

static DeviceEntry &device_of(void *context) { return *static_cast<Context *>(context)->device; }
static FrameReservations &frames_of(void *context) { return device_of(context).frames; }
static bool reclaims(void *context) { return device_of(context).reclaims_refusals; }
static hailort::Device *asks(void *context) { return device_of(context).release->chip_; }

// A device that cannot be told or has no thread for its failed runs opens no
// context, and opens one as soon as it can.
static void refused_contexts() {
    nameless = true;
    assert(refused_context(0) == "hailo device 0000:01:00.0: opening its VDevice: host fixture (7)");
    nameless = false;
    threads_left = 0;
    assert(refused_context(1).rfind("hailo device 0000:02:00.0: a thread for it: no thread left", 0) == 0);
    threads_left = PLENTY;
    assert(opened == 2 && closed == 2);
    for (const uint32_t ordinal : {0u, 1u}) context_release(open_context(ordinal));
    assert(opened == 4 && closed == 4);
    opened = closed = 0;
}

// What failed runs left on a silent device goes before the vdevice does.
static void failed_runs_go_first() {
    void *context = open_context(0);
    static bool gone;
    auto failed = std::make_unique<turbo_hailo::Configured>();
    failed->model.m_pimpl = std::shared_ptr<hailort::ConfiguredInferModelBase>(nullptr, [](hailort::ConfiguredInferModelBase *) {
        assert(!closed);
        gone = true;
    });
    device_of(context).release->start(std::move(failed));
    assert(!gone);
    context_release(context);
    assert(gone && closed == 1);
    opened = closed = 0;
}

// devices [HAILORT WANTED [none]]: HailoRT's major version, what HAILO_DISABLE_IDLE_OPT
// is to be once the devices are listed, and whether the scan finds none.
int main(int argc, char **argv) {
    const char *const idle = "HAILO_DISABLE_IDLE_OPT";
    if (argc > 1) library = unsigned(std::atoi(argv[1]));
    if (argc > 3) found = 0;
    const std::string given = std::getenv(idle) ? std::getenv(idle) : "";

    pair_descriptors();
    const auto formats = TURBO_FORMAT_BIT(TURBO_FORMAT_HEF) | TURBO_FORMAT_BIT(TURBO_FORMAT_HEF_PAIR);
    assert(turbo_hailo_backend.formats == formats);
    uint32_t devices = 0;
    turbo_error err{};
    assert(device_count(&devices, &err) == TURBO_OK && devices == found);
    assert((std::getenv(idle) ? std::getenv(idle) : "") == std::string(argc > 2 ? argv[2] : given));
    if (!found) return 0;
    refused_contexts();
    failed_runs_go_first();
    void *a = open_context(0), *b = open_context(1), *c = open_context(2), *second_a = open_context(0);
    assert(opened == 3 && &frames_of(a) == &frames_of(second_a));
    // Only a local Hailo-8 family device gives a queue-full refusal back, and is
    // asked whether it answers.
    assert(reclaims(a) && !reclaims(b) && reclaims(c) && reclaims(second_a));
    assert(asks(a) == chip(0) && !asks(b) && asks(c) == chip(2));

    // Three overlapping 48 MiB windows, one per device, then a second on the first.
    const auto buffers = std::make_shared<turbo_hailo::FrameBuffers>();
    constexpr std::array<size_t, 4> frame = {192 * 1024, 384 * 1024, 0, 192 * 1024};
    for (void *context : {a, b, c, second_a})
        for (unsigned slot = 0; slot < 64; ++slot) assert(frames_of(context).reserve(buffers, frame));
    assert(!frames_of(a).reserve(buffers, frame));
    const auto ticket = frames_of(c).reserve(buffers, frame);
    assert(ticket);

    // A retired frame on the last device keeps its charge across reopen.
    frames_of(c).retire(ticket);
    assert(turbo_hailo_retired_frames() == 1);
    FrameReservations *const before = &frames_of(c);
    context_release(c);
    assert(closed == 1);
    service = true;
    c = open_context(2);
    service = false;
    assert(opened == 4 && &frames_of(c) == before && frames_of(c).pending(ticket));
    // Behind the multi-process service even a Hailo-8L keeps it, and is not asked.
    assert(!reclaims(c) && !asks(c));
    frames_of(c).complete(ticket);
    assert(turbo_hailo_retired_frames() == 0);
    for (void *context : {a, b, c, second_a}) context_release(context);
    assert(closed == 4);
}
