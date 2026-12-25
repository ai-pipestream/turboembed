/* SPDX-License-Identifier: Apache-2.0
 *
 * The Hailo backend's devices (devices.h): the list of the devices HailoRT
 * finds, each identified once through the C API, and the one vdevice the
 * contexts on a device share. A device that does not answer is refused by
 * device_info with the reason, which the runtime logs as it leaves the
 * device out.
 *
 * Every function here is called from any thread. The device list is made
 * once per process, on first need, under std::call_once, and kept: HailoRT
 * opens a device to identify it, and a device that failed to answer is
 * not asked again until the process restarts.
 */

#include "devices.h"

#include <hailo/hailort.h>

#include <algorithm>
#include <condition_variable>
#include <cstdarg>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <system_error>
#include <vector>

namespace turbo_hailo {
namespace backend {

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

namespace {

/* HailoRT's name for a status, with its number. */
std::string status_text(hailo_status s) {
    const char *m = hailo_get_status_message(s);
    char n[16];
    snprintf(n, sizeof n, "%d", (int)s);
    return std::string(m ? m : "unknown status") + " (" + n + ")";
}

} // namespace

void copy_str(char *dst, size_t len, const char *src) {
    if (len == 0) return;
    size_t i = 0;
    for (; src[i] && i + 1 < len; i++) dst[i] = src[i];
    dst[i] = 0;
}

namespace {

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

/* HailoRT 4's scheduler starts an idle device on the first frame queued,
 * however many it was asked to wait for (Model::gather), unless
 * HAILO_DISABLE_IDLE_OPT is 1 in the environment. HailoRT 5 waits by itself
 * (5.1.1 and 5.5.0 do). A vdevice's thread reads the variable at every
 * decision, so it is set before the first vdevice, and not over a value the
 * caller gave it. turbo.h tells callers. */
void have_hailort_4_wait() { (void)setenv("HAILO_DISABLE_IDLE_OPT", "1", 0); }

Listing make_listing() {
    Listing l;
    hailo_version_t v{};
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
    if (n && v.major == 4) have_hailort_4_wait();
    return l;
}

const Listing &listing() {
    static std::once_flag once;
    static const Listing *l = nullptr;
    std::call_once(once, [] { l = new Listing(make_listing()); });
    return *l;
}

} // namespace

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

namespace {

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

} // namespace

DeviceEntry::~DeviceEntry() {
    if (!vdevice) return; // Publication failed before the entry took ownership.
    release.reset();
    vdevice.reset();
    std::lock_guard<std::mutex> g(vdevices_lock);
    auto e = std::find_if(vdevices.begin(), vdevices.end(), [&](const auto &x) { return x.first == key; });
    if (e != vdevices.end()) vdevices.erase(e);
    vdevices_gone.notify_all();
}

namespace {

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
    // A multi-process service puts even a Hailo-8 behind the server.
    hailort::Device *chip = nullptr;
    if (reclaims && !params.multi_process_service) {
        auto physical = vdevice->get_physical_devices();
        if (!physical) {
            status = physical.status();
            return nullptr;
        }
        chip = &physical->at(0).get();
    }
    // Two 64-slot windows of 768 KiB fit in each device's table.
    auto &frames = device_frames().for_device(key);
    auto device = std::make_shared<DeviceEntry>(key, mode, chip, frames);
    vdevices.emplace_back(key, device);
    device->vdevice = std::move(vdevice);
    return device;
}

} // namespace

int32_t context_create(uint32_t ordinal, turbo_log_fn, void *, void **out, turbo_error *err) {
    return guarded(err, [&]() -> int32_t {
        const Device &d = listing().devices.at(ordinal);
        if (!d.failure.empty()) return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "%s", d.failure.c_str());
        hailo_status s = HAILO_SUCCESS;
        const auto mode = turbo_hailo::execution_mode(d.architecture == HAILO_ARCH_HAILO10H,
                                                      std::getenv("TURBO_HAILO10H_SCHEDULER_BURST"));
        if (!mode) return refuse(err, TURBO_E_INVALID_ARGUMENT, "TURBO_HAILO10H_SCHEDULER_BURST must be direct, 1 or 32");
        const std::string where = counted(d.id.id, sizeof d.id.id, sizeof d.id.id);
        std::shared_ptr<DeviceEntry> v;
        try {
            v = shared_vdevice(d.id, s, *mode, reclaims_refusals(d.architecture));
        } catch (const std::system_error &e) {
            return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "hailo device %s: a thread for it: %s", where.c_str(), e.what());
        }
        if (!v)
            return refuse(err, TURBO_E_DEVICE_UNAVAILABLE, "hailo device %s: opening its VDevice: %s", where.c_str(),
                          status_text(s).c_str());
        if (v->mode != *mode)
            return refuse(err, TURBO_E_INVALID_STATE, "release the shared Hailo device before changing scheduler mode");
        *out = new Context{std::move(v)};
        return TURBO_OK;
    });
}

void context_release(void *ctx) { delete static_cast<Context *>(ctx); }

} // namespace backend
} // namespace turbo_hailo

using namespace turbo_hailo::backend;

extern "C" {

/* Outstanding retired frame sets across devices, for the release test. */
uint32_t turbo_hailo_retired_frames(void) {
    std::lock_guard<std::mutex> g(vdevices_lock);
    return device_frames().retired();
}

} // extern "C"
