/* SPDX-License-Identifier: Apache-2.0 */
#include "frame_reservations.h"

#include <cassert>

namespace turbo_hailo {
struct Configured {};
struct FrameBuffers {};
}
using namespace turbo_hailo;

static void window_sizing() {
    // Three one-block buffers per slot. There is byte space for three
    // slots, but only two tickets. Sizing does not reserve any tickets.
    FrameReservations small(2, 9 * FRAME_ALIGN);
    std::array<size_t, 3> allocations;
    assert(small.window_allocations(2, {0, 1, FRAME_ALIGN}, allocations));
    assert((allocations == std::array<size_t, 3>{FRAME_ALIGN, FRAME_ALIGN, FRAME_ALIGN}));
    assert(!small.window_allocations(3, {0, 1, FRAME_ALIGN}, allocations));
    assert(!small.window_allocations(2, {std::numeric_limits<size_t>::max(), 1, 1}, allocations));
}

static void reservation_accounting() {
    FrameReservations reservations(2, 16);
    auto frames = std::make_shared<FrameBuffers>();
    std::weak_ptr<FrameBuffers> lifetime = frames;
    auto first = reservations.reserve(frames, {2, 2, 3});
    assert(first && reservations.pending(first));
    reservations.complete(first);
    assert(!reservations.pending(first) && !lifetime.expired());

    // The session reuses its buffers for another submission, then closes
    // before that job completes. Its old ticket cannot release the new one.
    auto pending = reservations.reserve(frames, {2, 2, 3});
    assert(pending && pending != first);
    frames.reset();
    reservations.retire(pending);
    reservations.complete(first);
    assert(reservations.retired() == 1 && !lifetime.expired());

    // Another model shares both the byte limit and the job limit.
    auto fresh = std::make_shared<FrameBuffers>();
    assert(!reservations.reserve(fresh, {4, 4, 2}));
    auto second = reservations.reserve(fresh, {1, 2, 2});
    assert(second && !reservations.reserve(fresh, {1, 1, 1}));
    reservations.complete(first);
    assert(reservations.pending(second));
    reservations.complete(pending);
    assert(lifetime.expired() && reservations.retired() == 0);
    reservations.complete(second);
    assert(!reservations.reserve(fresh, {6, 5, 1, 5}));
    auto whole = reservations.reserve(fresh, {6, 5, 5});
    assert(whole);
    reservations.complete(whole);
}

static void reopen_device() {
    DeviceFrameReservations devices;
    const auto buffers = std::make_shared<FrameBuffers>();
    auto &original = devices.for_device("device-a");
    const auto ticket = original.reserve(buffers, {192 * 1024, 384 * 1024, 192 * 1024});
    assert(ticket);
    original.retire(ticket);

    auto &reopened = devices.for_device("device-a");
    assert(reopened.pending(ticket) && reopened.retired() == 1);
    assert(devices.retired() == 1);
    original.complete(ticket);
    assert(!reopened.pending(ticket) && devices.retired() == 0);
}

static void overlapping_device_windows() {
    DeviceFrameReservations devices;
    const auto buffers = std::make_shared<FrameBuffers>();
    constexpr std::array<size_t, 4> allocations = {192 * 1024, 384 * 1024, 0, 192 * 1024};
    for (const auto *id : {"device-a", "device-b", "device-c"}) {
        auto &table = devices.for_device(id);
        for (unsigned slot = 0; slot < 64; ++slot) assert(table.reserve(buffers, allocations));
    }
    auto &second_model = devices.for_device("device-a");
    for (unsigned slot = 0; slot < 64; ++slot) assert(second_model.reserve(buffers, allocations));
    assert(!second_model.reserve(buffers, allocations));
    assert(devices.for_device("device-b").reserve(buffers, allocations));
    assert(devices.for_device("device-c").reserve(buffers, allocations));
}

int main() {
    window_sizing();
    reservation_accounting();
    reopen_device();
    overlapping_device_windows();
}
