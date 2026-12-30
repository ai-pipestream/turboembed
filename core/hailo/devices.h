/* SPDX-License-Identifier: Apache-2.0
 *
 * What backend.cpp takes from devices.cpp: the device entries of the
 * turbo_backend table, the context a model is loaded on, and the helpers
 * every table entry reports an error with.
 */

#ifndef TURBO_HAILO_DEVICES_H
#define TURBO_HAILO_DEVICES_H

#include <turbo/turbo_backend.h>

#include "embed.h"
#include "frame_reservations.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <vector>

namespace turbo_hailo {
namespace backend {

// ---- Errors ------------------------------------------------------------------
//
// Nothing throws across the table: each entry runs its body inside
// guarded(), which turns an exception into a status.

__attribute__((format(printf, 3, 4))) int32_t refuse(turbo_error *err, int32_t code, const char *fmt, ...);

template <typename F> int32_t guarded(turbo_error *err, F f) noexcept {
    try {
        return f();
    } catch (const std::bad_alloc &) {
        return refuse(err, TURBO_E_OUT_OF_MEMORY, "host memory for the hailo backend");
    } catch (...) {
        return refuse(err, TURBO_E_INTERNAL, "an exception inside the hailo backend");
    }
}

void copy_str(char *dst, size_t len, const char *src);

// ---- Devices -------------------------------------------------------------------

int32_t device_count(uint32_t *out, turbo_error *err);
int32_t device_info(uint32_t ordinal, turbo_device_info *out, turbo_error *err);

// ---- Contexts ------------------------------------------------------------------
//
// A context is the device's HailoRT vdevice. HailoRT opens a device for one
// vdevice at a time in a process, so every context on a device shares one,
// made by the first and released with the last.

struct DeviceEntry {
    /* chip is the vdevice's device where HailoRT 4 runs it in this process, and
     * null elsewhere. Throws std::system_error if there is no thread for
     * release. */
    DeviceEntry(const std::string &id, Execution mode, hailort::Device *chip, FrameReservations &frames)
        : key(id), mode(mode), reclaims_refusals(chip != nullptr), frames(frames), release(std::in_place, frames, chip) {}
    ~DeviceEntry();

    std::string key;
    const Execution mode;
    const bool reclaims_refusals;
    FrameReservations &frames;
    std::unique_ptr<hailort::VDevice> vdevice;
    std::recursive_mutex runs;
    std::vector<Model *> models;    // loaded on vdevice, under runs
    std::optional<Release> release; // ends the runs that fail on vdevice, and goes before it
};

struct Context {
    std::shared_ptr<DeviceEntry> device;
};

int32_t context_create(uint32_t ordinal, turbo_log_fn, void *, void **out, turbo_error *err);
void context_release(void *ctx);

} // namespace backend
} // namespace turbo_hailo

extern "C" {

/* Outstanding retired frame sets across devices, for the release test. */
uint32_t turbo_hailo_retired_frames(void);

} // extern "C"

#endif
