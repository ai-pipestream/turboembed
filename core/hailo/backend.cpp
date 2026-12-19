/* SPDX-License-Identifier: Apache-2.0
 *
 * The Hailo backend: Hailo accelerators through HailoRT, behind
 * include/turbo/turbo_backend.h. It lists the devices HailoRT finds, each
 * identified once through the C API; one that does not answer is refused
 * by device_info with the reason, which the runtime logs as it leaves the
 * device out. It runs embed on a HEF (FORMAT_HEF, INPUT_EMBEDDINGS to
 * OUTPUT_HIDDEN_STATES) through the C++ InferModel API in embed.cpp: the
 * word rows are gathered on the host, the encoder runs on the device, and
 * pooling and normalize run on the host.
 *
 * Every function here is called from any thread. The device list is made
 * once per process, on first need, under std::call_once, and kept: HailoRT
 * opens a device to identify it, and a device that failed to answer is
 * not asked again until the process restarts.
 */

#include <turbo/turbo_backend.h>

#include <hailo/hailort.h>

#include "embed.h"
#include "frame_reservations.h"

#include <algorithm>
#include <condition_variable>
#include <cstdarg>
#include <cstdlib>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace {

// ---- Errors ------------------------------------------------------------------
//
// Nothing throws across the table: each entry runs its body inside
// guarded(), which turns an exception into a status.

__attribute__((format(printf, 3, 4))) int32_t refuse(turbo_error *err, int32_t code, const char *fmt, ...) {
    if (err) {
        va_list ap;
        va_start(ap, fmt);
        err->code = code;
        err->field = 0;
        vsnprintf(err->message, TURBO_ERROR_MESSAGE_LEN, fmt, ap);
        va_end(ap);
    }
    return code;
}

template <typename F> int32_t guarded(turbo_error *err, F f) noexcept {
    try {
        return f();
    } catch (const std::bad_alloc &) {
        return refuse(err, TURBO_E_OUT_OF_MEMORY, "host memory for the hailo backend");
    } catch (...) {
        return refuse(err, TURBO_E_INTERNAL, "an exception inside the hailo backend");
    }
}

/* HailoRT's name for a status, with its number. */
std::string status_text(hailo_status s) {
    const char *m = hailo_get_status_message(s);
    char n[16];
    snprintf(n, sizeof n, "%d", (int)s);
    return std::string(m ? m : "unknown status") + " (" + n + ")";
}

void copy_str(char *dst, size_t len, const char *src) {
    if (len == 0) return;
    size_t i = 0;
    for (; src[i] && i + 1 < len; i++) dst[i] = src[i];
    dst[i] = 0;
}

/* A fixed-width field HailoRT fills with a length beside it, which need not
 * be NUL-terminated, and may be padded with blanks: a Hailo-8's board name
 * comes back as "Hailo-8" and trailing spaces. The blanks are dropped. */
std::string counted(const char *s, size_t len, size_t cap) {
    if (len > cap) len = cap;
    size_t n = 0;
    while (n < len && s[n]) n++;
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t')) n--;
    return std::string(s, n);
}

// ---- Devices -------------------------------------------------------------------

/* The label benchmark records for a device are filed under (turbo.h's
 * turbo_device_info.arch), and the name the device is shown with, from the
 * architecture HailoRT's identify reports. A Hailo-10H names no board, so
 * the architecture is the name. */
struct Arch {
    const char *label;
    const char *name;
};

Arch arch_of(hailo_device_architecture_t a) {
    switch (a) {
    case HAILO_ARCH_HAILO8_A0:
        return {"hailo8a0", "Hailo-8 A0"};
    case HAILO_ARCH_HAILO8:
        return {"hailo8", "Hailo-8"};
    case HAILO_ARCH_HAILO8L:
        return {"hailo8l", "Hailo-8L"};
    case HAILO_ARCH_HAILO15H:
        return {"hailo15h", "Hailo-15H"};
    case HAILO_ARCH_HAILO15L:
        return {"hailo15l", "Hailo-15L"};
    case HAILO_ARCH_HAILO15M:
        return {"hailo15m", "Hailo-15M"};
    case HAILO_ARCH_HAILO10H:
        return {"hailo10h", "Hailo-10H"};
    default:
        return {"", ""};
    }
}

struct Device {
    hailo_device_id_t id;
    hailo_device_architecture_t architecture;
    std::string name;
    std::string firmware;
    std::string failure;   // non-empty: the device did not answer, and this says how
};

struct Listing {
    std::vector<Device> devices;
    std::string failure;   // non-empty: HailoRT failed to scan, and this says how
    std::string library;   // HailoRT's version, "5.1.1"
};

/* The kernel module HailoRT talks to, and its version, from sysfs. Empty
 * when neither module is loaded. */
std::string kernel_module() {
    for (const char *m : {"hailo1x_pci", "hailo_pci"}) {
        const std::string path = std::string("/sys/module/") + m + "/version";
        FILE *f = fopen(path.c_str(), "r");
        if (!f) continue;
        char v[64] = {0};
        const bool read = fgets(v, sizeof v, f) != nullptr;
        fclose(f);
        if (!read) continue;
        v[strcspn(v, "\r\n")] = 0;
        return std::string(m) + " " + v;
    }
    return "";
}

/* One device's identity. A device HailoRT found that does not answer, or
 * whose architecture this backend has no label for, keeps the reason in
 * failure: its device_info refuses with it, so the runtime leaves it out
 * and its log says why. */
Device identify(const hailo_device_id_t &id) {
    Device out;
    out.id = id;
    out.architecture = HAILO_ARCH_MAX_ENUM;
    const std::string where = counted(id.id, sizeof id.id, sizeof id.id);
    hailo_device d = nullptr;
    hailo_status s = hailo_create_device_by_id(&id, &d);
    if (s != HAILO_SUCCESS) {
        out.failure = "hailo device " + where + ": hailo_create_device_by_id: " + status_text(s);
        return out;
    }
    hailo_device_identity_t who;
    memset(&who, 0, sizeof who);
    s = hailo_identify(d, &who);
    (void)hailo_release_device(d);
    if (s != HAILO_SUCCESS) {
        out.failure = "hailo device " + where + ": hailo_identify: " + status_text(s);
        return out;
    }
    const Arch a = arch_of(who.device_architecture);
    if (!a.label[0]) {
        out.failure = "hailo device " + where + ": architecture " + std::to_string((int)who.device_architecture) +
                      " is not one this backend knows";
        return out;
    }
    out.architecture = who.device_architecture;
    const std::string product = counted(who.product_name, who.product_name_length, HAILO_MAX_PRODUCT_NAME_LENGTH);
    // HailoRT 5.4 deprecates board_name for product_name. The board name
    // stays as the fallback for a device that reports no product name.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    const std::string board = counted(who.board_name, who.board_name_length, HAILO_MAX_BOARD_NAME_LENGTH);
#pragma GCC diagnostic pop
    out.name = !product.empty() ? product : !board.empty() ? board : a.name;
    char fw[48];
    snprintf(fw, sizeof fw, "%u.%u.%u", who.fw_version.major, who.fw_version.minor, who.fw_version.revision);
    out.firmware = fw;
    return out;
}

Listing make_listing() {
    Listing l;
    hailo_version_t v;
    if (hailo_get_library_version(&v) == HAILO_SUCCESS) {
        char s[48];
        snprintf(s, sizeof s, "%u.%u.%u", v.major, v.minor, v.revision);
        l.library = s;
    }
    // On HAILO_INSUFFICIENT_BUFFER, HailoRT sets n to the devices it found,
    // and the scan is repeated with room for them.
    std::vector<hailo_device_id_t> ids(32);
    size_t n = ids.size();
    hailo_status s = hailo_scan_devices(nullptr, ids.data(), &n);
    while (s == HAILO_INSUFFICIENT_BUFFER && n > ids.size()) {
        ids.resize(n);
        s = hailo_scan_devices(nullptr, ids.data(), &n);
    }
    // On Linux, HailoRT scans the driver's class in sysfs: with no driver
    // loaded it returns HAILO_SUCCESS and no devices. It is not known to
    // return HAILO_DRIVER_NOT_INSTALLED there; that status also means
    // nothing to list.
    if (s == HAILO_DRIVER_NOT_INSTALLED) return l;
    if (s != HAILO_SUCCESS) {
        l.failure = "hailo_scan_devices: " + status_text(s);
        return l;
    }
    for (size_t i = 0; i < n; i++) l.devices.push_back(identify(ids[i]));
    return l;
}

const Listing &listing() {
    static std::once_flag once;
    static const Listing *l = nullptr;
    std::call_once(once, [] { l = new Listing(make_listing()); });
    return *l;
}

int32_t device_count(uint32_t *out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        const Listing &l = listing();
        if (!l.failure.empty()) return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "%s", l.failure.c_str());
        *out = (uint32_t)l.devices.size();
        return TURBO_OK;
    });
}

int32_t device_info(uint32_t ordinal, turbo_device_info *out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        const Listing &l = listing();
        const Device &d = l.devices.at(ordinal);
        if (!d.failure.empty()) return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "%s", d.failure.c_str());
        out->kind = TURBO_DEVICE_NPU;
        out->ordinal = ordinal;
        // Each Hailo device has its own memory, if any, and HailoRT reports
        // neither its size nor what is free.
        out->unified_memory = 0;
        out->memory_total = 0;
        out->memory_free = 0;
        copy_str(out->arch, sizeof out->arch, arch_of(d.architecture).label);
        copy_str(out->name, sizeof out->name, d.name.c_str());
        copy_str(out->vendor, sizeof out->vendor, "Hailo");
        copy_str(out->runtime_version, sizeof out->runtime_version, l.library.c_str());
        const std::string module = kernel_module();
        const std::string driver = (module.empty() ? std::string() : module + ", ") + "firmware " + d.firmware;
        copy_str(out->driver_version, sizeof out->driver_version, driver.c_str());
        return TURBO_OK;
    });
}

/* Fields of turbo_embed_options a run honors: normalize (4), pooling (5)
 * and output_dim (6), every value of each. */
constexpr uint32_t EMBED_HONORED = 0x38;

/* Embed, in the dtype a HEF is compiled in: I8 at MODEL and FASTEST. A HEF
 * never computes in F32, so EXACT is refused. */
int32_t capability(uint32_t, uint32_t, uint32_t precision, uint32_t *status, uint32_t *dtype,
                   uint32_t *options_honored, char *reason, uint32_t reason_len, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        if (precision == TURBO_PRECISION_EXACT) {
            *status = TURBO_CAP_UNSUPPORTED;
            *dtype = 0;
            *options_honored = 0;
            if (reason_len)
                copy_str(reason, reason_len, "a HEF computes in the I8 it was compiled in; EXACT asks for F32");
            return TURBO_OK;
        }
        *status = TURBO_CAP_EXPERIMENTAL;
        *dtype = TURBO_DTYPE_I8;
        *options_honored = EMBED_HONORED;
        if (reason_len) reason[0] = 0;
        return TURBO_OK;
    });
}

__attribute__((format(printf, 4, 5))) int32_t refuse_field(turbo_error *err, int32_t code, uint32_t field,
                                                           const char *fmt, ...) {
    if (err) {
        va_list ap;
        va_start(ap, fmt);
        err->code = code;
        err->field = field;
        vsnprintf(err->message, TURBO_ERROR_MESSAGE_LEN, fmt, ap);
        va_end(ap);
    }
    return code;
}

int32_t failed(turbo_error *err, const turbo_hailo::Failure &f) {
    return refuse_field(err, f.code, f.field, "%s", f.message.c_str());
}

// ---- Contexts and buffers ------------------------------------------------------
//
// A context is the device's HailoRT vdevice. HailoRT opens a device for one
// vdevice at a time in a process, so every context on a device shares one,
// made by the first and released with the last. Buffers are host memory:
// the device's own memory is HailoRT's, reached only through the frames it
// sends, so HOST is the one placement.

using turbo_hailo::Execution;
using turbo_hailo::FrameReservations;

struct DeviceEntry {
    DeviceEntry(const std::string &id, Execution mode, bool reclaims_refusals, FrameReservations &frames)
        : key(id), mode(mode), reclaims_refusals(reclaims_refusals), frames(frames) {}
    ~DeviceEntry();

    std::string key;
    const Execution mode;
    const bool reclaims_refusals;
    FrameReservations &frames;
    std::unique_ptr<hailort::VDevice> vdevice;
    std::recursive_mutex runs;
};

struct Context {
    std::shared_ptr<DeviceEntry> device;
};

/* Keep the entry until the VDevice finishes tearing down, so an opener
 * cannot create a second VDevice for the same physical device. */
std::mutex vdevices_lock;
std::condition_variable vdevices_gone;
std::vector<std::pair<std::string, std::weak_ptr<DeviceEntry>>> vdevices;

// Access under vdevices_lock. The scan fixes the set of device IDs.
// Keep the tables alive across reopen and late completion callbacks.
auto &device_frames() {
    static auto *const tables = new turbo_hailo::DeviceFrameReservations;
    return *tables;
}

DeviceEntry::~DeviceEntry() {
    if (!vdevice) return; // Publication failed before the entry took ownership.
    vdevice.reset();
    std::lock_guard<std::mutex> g(vdevices_lock);
    auto e = std::find_if(vdevices.begin(), vdevices.end(), [&](const auto &x) { return x.first == key; });
    if (e != vdevices.end()) vdevices.erase(e);
    vdevices_gone.notify_all();
}

/* HailoRT runs a Hailo-8 family device found by the scan (PCIe, never
 * ethernet) in this process, with no multi-process service: a refused
 * submission there launched nothing when it says the queue is full. Every
 * other device goes through HailoRT's server, where it may have. */
bool reclaims_refusals(hailo_device_architecture_t a) {
    return a == HAILO_ARCH_HAILO8 || a == HAILO_ARCH_HAILO8L || a == HAILO_ARCH_HAILO8_A0;
}

std::shared_ptr<DeviceEntry> shared_vdevice(const hailo_device_id_t &id, hailo_status &status, Execution mode,
                                            bool reclaims) {
    std::unique_lock<std::mutex> g(vdevices_lock);
    const std::string key = counted(id.id, sizeof id.id, sizeof id.id);
    auto entry = [&] {
        return std::find_if(vdevices.begin(), vdevices.end(), [&](const auto &e) { return e.first == key; });
    };
    for (auto e = entry(); e != vdevices.end(); e = entry()) {
        if (auto device = e->second.lock()) return device;
        vdevices_gone.wait(g);
    }
    hailo_vdevice_params_t params;
    status = hailo_init_vdevice_params(&params);
    if (status != HAILO_SUCCESS) return nullptr;
    hailo_device_id_t ids[1] = {id};
    params.device_ids = ids;
    params.device_count = 1;
    if (mode == Execution::Direct10H) params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_NONE;
    else if (mode != Execution::Standard) params.scheduling_algorithm = HAILO_SCHEDULING_ALGORITHM_ROUND_ROBIN;
    auto v = hailort::VDevice::create(params);
    if (!v) {
        status = v.status();
        return nullptr;
    }
    auto vdevice = v.release();
    // Two 64-slot windows of 768 KiB fit in each device's table.
    auto &frames = device_frames().for_device(key);
    // A multi-process service puts even a Hailo-8 behind the server.
    auto device = std::make_shared<DeviceEntry>(key, mode, reclaims && !params.multi_process_service, frames);
    vdevices.emplace_back(key, device);
    device->vdevice = std::move(vdevice);
    return device;
}

int32_t context_create(uint32_t ordinal, turbo_log_fn, void *, void **out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        const Device &d = listing().devices.at(ordinal);
        if (!d.failure.empty()) return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "%s", d.failure.c_str());
        hailo_status s = HAILO_SUCCESS;
        const auto mode = turbo_hailo::execution_mode(d.architecture == HAILO_ARCH_HAILO10H,
                                                      std::getenv("TURBO_HAILO10H_SCHEDULER_BURST"));
        if (!mode) return refuse(err, TURBO_E_INVALID_ARGUMENT, "TURBO_HAILO10H_SCHEDULER_BURST must be direct, 1 or 32");
        auto v = shared_vdevice(d.id, s, *mode, reclaims_refusals(d.architecture));
        if (!v)
            return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "hailo device %s: VDevice::create: %s",
                          counted(d.id.id, sizeof d.id.id, sizeof d.id.id).c_str(), status_text(s).c_str());
        if (v->mode != *mode)
            return refuse(err, TURBO_E_INVALID_STATE, "release the shared Hailo device before changing scheduler mode");
        *out = new Context{std::move(v)};
        return TURBO_OK;
    });
}

void context_release(void *ctx) { delete static_cast<Context *>(ctx); }

/* Every buffer starts on a 64-byte boundary, a cache line. */
constexpr size_t ALIGN = 64;

struct Buffer {
    void *ptr;
};

void *aligned(uint64_t bytes) {
    constexpr size_t max_aligned = std::numeric_limits<size_t>::max() / ALIGN * ALIGN;
    if (bytes > max_aligned) return nullptr;
    const size_t n = (static_cast<size_t>(bytes) + (ALIGN - 1)) / ALIGN * ALIGN;
    return aligned_alloc(ALIGN, n ? n : ALIGN);
}

int32_t buffer_alloc(void *, const turbo_buffer_desc *desc, void **out, void **host, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        if (desc->placement != TURBO_PLACE_HOST)
            return refuse(err, TURBO_E_UNSUPPORTED,
                          "placement: %u: a hailo context allocates TURBO_PLACE_HOST only; the device's memory is "
                          "HailoRT's",
                          desc->placement);
        std::unique_ptr<void, decltype(&std::free)> p(aligned(desc->bytes), std::free);
        if (!p) return refuse(err, TURBO_E_OUT_OF_MEMORY, "%llu bytes of host memory", (unsigned long long)desc->bytes);
        auto *buffer = new Buffer{p.get()};
        *host = p.release();
        *out = buffer;
        return TURBO_OK;
    });
}

void buffer_release(void *buf) {
    Buffer *b = static_cast<Buffer *>(buf);
    free(b->ptr);
    delete b;
}

int32_t buffer_export(void *buf, uint32_t kind, turbo_native_handle *out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        if (kind != TURBO_HANDLE_HOST_PTR)
            return refuse(err, TURBO_E_UNSUPPORTED, "kind: %u is not TURBO_HANDLE_HOST_PTR, the one kind hailo exports",
                          kind);
        out->kind = TURBO_HANDLE_HOST_PTR;
        out->handle = (uint64_t)(uintptr_t) static_cast<Buffer *>(buf)->ptr;
        out->aux = 0;
        out->offset = 0;
        return TURBO_OK;
    });
}

// ---- Models --------------------------------------------------------------------
//
// A model is a HEF that takes word-embedding rows (INPUT_EMBEDDINGS) and
// gives hidden states, configured on the context's vdevice. Its bytes and
// the word table stay where the core holds them until model_release.

struct Model {
    std::shared_ptr<DeviceEntry> device;
    std::unique_ptr<turbo_hailo::Model> hef, tail;
};

// Check the descriptor before asking HailoRT to configure either encoder.
int32_t describe_model(const turbo_backend_model *desc, turbo_hailo::ModelDesc &d, turbo_error *err) {
    const bool pair = desc->format == TURBO_FORMAT_HEF_PAIR;
    if (!pair && desc->format != TURBO_FORMAT_HEF)
        return refuse(err, TURBO_E_UNSUPPORTED, "format %u: the hailo backend loads FORMAT_HEF or FORMAT_HEF_PAIR",
                      desc->format);
    if (desc->graph_input != TURBO_INPUT_EMBEDDINGS || desc->graph_output != TURBO_OUTPUT_HIDDEN_STATES)
        return refuse(err, TURBO_E_UNSUPPORTED,
                      "graph_input %u, graph_output %u: the hailo backend runs a HEF from INPUT_EMBEDDINGS to "
                      "OUTPUT_HIDDEN_STATES",
                      desc->graph_input, desc->graph_output);
    if (desc->compute_dtype != TURBO_DTYPE_I8)
        return refuse(err, TURBO_E_UNSUPPORTED, "compute_dtype %u: the hailo backend runs I8 HEFs",
                      desc->compute_dtype);
    if (desc->fixed_seq == 0 || desc->fixed_batch == 0)
        return refuse(err, TURBO_E_BUNDLE_INVALID,
                      "fixed_seq %u, fixed_batch %u: a HEF's shape is compiled in, and the manifest must give it",
                      desc->fixed_seq, desc->fixed_batch);
    if (desc->fixed_batch != 1)
        return refuse(err, TURBO_E_UNSUPPORTED, "fixed_batch %u: the hailo backend runs HEFs of one row a frame",
                      desc->fixed_batch);
    const bool deberta = desc->family == TURBO_FAMILY_DEBERTA_V2;
    if ((!deberta && desc->family != TURBO_FAMILY_BERT) || !desc->tensors ||
        desc->tensor_count != (deberta ? TURBO_DEBERTA_EMBEDDING_TENSORS : TURBO_BERT_EMBEDDING_TENSORS))
        return refuse(err, TURBO_E_UNSUPPORTED, "unsupported Hailo embedding tensor layout: family %u, %u tensors",
                      desc->family, desc->tensor_count);
    const uint32_t word_tensor = deberta ? static_cast<uint32_t>(TURBO_DEBERTA_WORD_EMBEDDINGS)
                                         : static_cast<uint32_t>(TURBO_BERT_WORD_EMBEDDINGS);
    const turbo_backend_tensor &w = desc->tensors[word_tensor];
    if (w.dtype != TURBO_DTYPE_F32)
        return refuse(err, TURBO_E_UNSUPPORTED, "%s: dtype %u: the hailo backend gathers F32 word rows", w.name,
                      w.dtype);
    if (desc->heads == 0 || desc->hidden % desc->heads != 0)
        return refuse(err, TURBO_E_BUNDLE_INVALID, "hidden %u is not a multiple of heads %u", desc->hidden,
                      desc->heads);
    if (pair && (!deberta || desc->fixed_seq != 32 || desc->layers != 12 ||
                 desc->hidden != 768 || desc->heads != 12 ||
                 desc->struct_size < offsetof(turbo_backend_model, artifact2_bytes) + sizeof(uint64_t) ||
                 !desc->artifact2 || !desc->artifact2_bytes))
        return refuse(err, TURBO_E_BUNDLE_INVALID, "invalid two-part DeBERTa encoder");
    d.hef = desc->artifact;
    d.hef_bytes = desc->artifact_bytes;
    d.word_table = static_cast<const float *>(w.data);
    d.vocab = desc->vocab_size;
    d.hidden = desc->hidden;
    d.heads = desc->heads;
    d.seq = desc->fixed_seq;
    d.token_live = deberta;
    return TURBO_OK;
}

int32_t model_load(void *ctx, const turbo_backend_model *desc, void **out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        turbo_hailo::ModelDesc d;
        const auto status = describe_model(desc, d, err);
        if (status != TURBO_OK) return status;
        std::unique_ptr<Model> m(new Model());
        Context *c = static_cast<Context *>(ctx);
        m->device = c->device;
        const turbo_hailo::Failure f =
            turbo_hailo::Model::load(*m->device->vdevice, d, m->device->runs, m->device->frames, m->device->mode,
                                     m->device->reclaims_refusals, m->hef);
        if (f) return failed(err, f);
        if (desc->format == TURBO_FORMAT_HEF_PAIR) {
            d.hef = desc->artifact2;
            d.hef_bytes = desc->artifact2_bytes;
            const auto second = turbo_hailo::Model::load(*m->device->vdevice, d, m->device->runs, m->device->frames,
                m->device->mode, m->device->reclaims_refusals, m->tail);
            if (second) return failed(err, second);
        }
        *out = m.release();
        return TURBO_OK;
    });
}

void model_release(void *model) { delete static_cast<Model *>(model); }

// ---- Sessions ------------------------------------------------------------------

struct Session {
    std::unique_ptr<turbo_hailo::Session> run;
    Buffer output;
    uint32_t hidden;
    std::unique_ptr<turbo_hailo::Session> tail;
    std::vector<float> middle;
    bool pair_ready = false;
};

/* A session with every buffer a run needs: the frames, and vectors for
 * max(max_batch, max_ranges) rows, so one output serves a write of rows
 * or of ranges. */
int32_t open_session(void *model, uint32_t task, uint32_t max_batch, uint32_t max_seq, uint32_t precision,
                     uint32_t max_ranges, uint32_t *compute_dtype, void **out, turbo_error *err) {
    Model *m = static_cast<Model *>(model);
    if (task != TURBO_TASK_EMBED)
        return refuse(err, TURBO_E_UNSUPPORTED_TASK, "task %u: the hailo backend runs embed", task);
    if (precision == TURBO_PRECISION_EXACT)
        return refuse_field(err, TURBO_E_UNSUPPORTED_OPTION, 3,
                            "precision: EXACT computes in F32, and this HEF computes in the I8 it was compiled in");
    std::unique_ptr<turbo_hailo::Session> s;
    const turbo_hailo::Failure f = turbo_hailo::Session::create(*m->hef, max_batch, max_seq, max_ranges, s);
    if (f) return failed(err, f);
    const uint32_t hidden = m->hef->desc().hidden;
    const uint64_t bytes = (uint64_t)std::max(max_batch, max_ranges) * hidden * 4;
    std::unique_ptr<void, decltype(&std::free)> p(aligned(bytes), std::free);
    if (!p)
        return refuse(err, TURBO_E_OUT_OF_MEMORY, "%llu bytes for the session's vectors", (unsigned long long)bytes);
    std::unique_ptr<turbo_hailo::Session> tail;
    std::vector<float> middle;
    if (m->tail) {
        if (max_batch != 1) return refuse(err, TURBO_E_UNSUPPORTED_OPTION, "two-part DeBERTa requires batch one");
        const auto second = turbo_hailo::Session::create(*m->tail, max_batch, max_seq, max_ranges, tail);
        if (second) return failed(err, second);
        middle.resize((size_t)m->hef->desc().seq * hidden);
    }
    auto *session = new Session{std::move(s), Buffer{p.get()}, hidden, std::move(tail), std::move(middle), false};
    p.release();
    *out = session;
    *compute_dtype = TURBO_DTYPE_I8;
    return TURBO_OK;
}

int32_t session_create(void *model, uint32_t task, uint32_t max_batch, uint32_t max_seq, uint32_t precision,
                       uint32_t *compute_dtype, void **out, turbo_error *err) {
    // Without session_open no ranges are written, and the vectors are the
    // rows'.
    return guarded(err, [&]() -> int32_t {
        return open_session(model, task, max_batch, max_seq, precision, max_batch, compute_dtype, out, err);
    });
}

/* Report the verification mode held by the device that owns this model.
 * A HEF runs on the device and has no CPU thread count. */
int32_t session_open(void *model, const turbo_backend_session_desc *desc, turbo_backend_tuning *tuning,
                     uint32_t *compute_dtype, void **out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        const size_t needed = offsetof(turbo_backend_session_desc, max_ranges) + sizeof(uint32_t);
        if (desc->struct_size < needed)
            return refuse(err, TURBO_E_INVALID_STRUCT_SIZE,
                          "turbo_backend_session_desc.struct_size is %u, and max_ranges ends at %zu",
                          desc->struct_size, needed);
        if (desc->cpu_threads != 0)
            return refuse_field(err, TURBO_E_UNSUPPORTED_OPTION, 6,
                                "cpu_threads %u: the hailo backend has no CPU thread count; 0 alone is taken",
                                desc->cpu_threads);
        const auto rc = open_session(model, desc->task, desc->max_batch, desc->max_seq, desc->precision,
                                     desc->max_ranges, compute_dtype, out, err);
        if (rc == TURBO_OK && tuning) {
            const char *mode = turbo_hailo::execution_name(static_cast<Model *>(model)->device->mode);
            snprintf(tuning->choices, sizeof tuning->choices, "%s", mode);
        }
        return rc;
    });
}

void session_release(void *session) {
    Session *s = static_cast<Session *>(session);
    free(s->output.ptr);
    delete s;
}

turbo_hailo::Rows rows_of(const turbo_backend_embed_rows *rows) {
    turbo_hailo::Rows r;
    r.batch = rows->batch;
    r.seq = rows->seq;
    r.row_stride = rows->row_stride;
    r.ids = rows->ids;
    r.mask = rows->mask;
    r.types = rows->types;
    r.pooling = rows->pooling;
    r.normalize = rows->normalize;
    r.output_dim = rows->output_dim;
    return r;
}

int32_t embed_write(void *session, const turbo_backend_embed_rows *rows, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        auto *s = static_cast<Session *>(session);
        s->pair_ready = false;
        auto f = s->run->write(rows_of(rows));
        if (!f && s->tail) f = s->tail->write(rows_of(rows));
        s->pair_ready = !f;
        return f ? failed(err, f) : TURBO_OK;
    });
}

/* The rows, and ranges pooled on the host from the frames' hidden states as
 * they come back, one vector per range in the order given. */
int32_t embed_write_ranges(void *session, const turbo_backend_embed_rows *rows, const turbo_token_range *ranges,
                           uint32_t count, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        auto *s = static_cast<Session *>(session);
        s->pair_ready = false;
        auto f = s->run->write_ranges(rows_of(rows), ranges, count);
        if (!f && s->tail) f = s->tail->write_ranges(rows_of(rows), ranges, count);
        s->pair_ready = !f;
        return f ? failed(err, f) : TURBO_OK;
    });
}

/* Stages: the lookup on the host into each frame, which HailoRT sends to
 * the device; the encoder on the device; its hidden states back, pooled
 * and normalized on the host. The vectors stay on the host. */
int32_t session_run(void *session, turbo_backend_run *out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        Session *s = static_cast<Session *>(session);
        uint64_t h2d = 0, d2h = 0;
        turbo_hailo::Failure f;
        if (s->tail) {
            if (!s->pair_ready) return refuse(err, TURBO_E_INVALID_STATE, "two-part encoder has no input");
            s->pair_ready = false;
            f = s->run->run(s->middle.data(), h2d, d2h, nullptr, true);
            if (!f) {
                uint64_t sent = 0, received = 0;
                f = s->tail->run(static_cast<float *>(s->output.ptr), sent, received, s->middle.data());
                h2d += sent;
                d2h += received;
            }
        } else {
            f = s->run->run(static_cast<float *>(s->output.ptr), h2d, d2h);
        }
        if (f) return failed(err, f);
        out->placement = TURBO_PLACE_HOST;
        out->output = &s->output;
        out->host = s->output.ptr;
        out->h2d_bytes = h2d;
        out->d2h_bytes = d2h;
        // The backend allocates nothing in a run: the frames, the bindings
        // and the scratch were made with the session. What HailoRT allocates
        // inside run_async is its own and is not counted here.
        out->host_allocs = 0;
        out->device_allocs = 0;
        uint32_t *st = out->stage;
        st[TURBO_EMBED_STAGE_UPLOAD] = TURBO_STAGE_DEVICE;
        st[TURBO_EMBED_STAGE_LOOKUP] = TURBO_STAGE_HOST;
        st[TURBO_EMBED_STAGE_ENCODE] = TURBO_STAGE_DEVICE;
        st[TURBO_EMBED_STAGE_POOL] = TURBO_STAGE_HOST;
        st[TURBO_EMBED_STAGE_NORMALIZE] =
            s->run->normalize() == TURBO_NORMALIZE_L2 ? TURBO_STAGE_HOST : TURBO_STAGE_UNUSED;
        st[TURBO_EMBED_STAGE_DOWNLOAD] = TURBO_STAGE_DEVICE;
        return TURBO_OK;
    });
}

} // namespace

extern "C" {

/* Outstanding retired frame sets across devices, for the release test. */
uint32_t turbo_hailo_retired_frames(void) {
    std::lock_guard<std::mutex> g(vdevices_lock);
    return device_frames().retired();
}

extern const turbo_backend turbo_hailo_backend;

const turbo_backend turbo_hailo_backend = {
    sizeof(turbo_backend),
    0,
    "hailo",
    // HailoRT has no version in its headers; each device reports the
    // library's as its runtime_version.
    "",
    device_count,
    device_info,
    capability,
    context_create,
    context_release,
    buffer_alloc,
    nullptr,
    buffer_release,
    buffer_export,
    model_load,
    model_release,
    session_create,
    session_release,
    embed_write,
    session_run,
    nullptr,
    TURBO_FORMAT_BIT(TURBO_FORMAT_HEF) | TURBO_FORMAT_BIT(TURBO_FORMAT_HEF_PAIR),
    0,
    nullptr,
    session_open,
    embed_write_ranges,
    0,
    0,
    nullptr,
};

} // extern "C"
