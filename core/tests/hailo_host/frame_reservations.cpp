/* SPDX-License-Identifier: Apache-2.0 */
#include "frame_reservations.h"

#include <cassert>

namespace turbo_hailo {
struct FrameBuffers {};
}
using namespace turbo_hailo;

int main() {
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
    auto whole = reservations.reserve(fresh, {6, 5, 5});
    assert(whole);
    reservations.complete(whole);
}
