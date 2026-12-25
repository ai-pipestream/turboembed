/* SPDX-License-Identifier: Apache-2.0
 * How many more threads the process can have, for the host fixtures. A fixture
 * that includes this gets it in place of libstdc++'s way to start a thread: one
 * takes a place, gives it back when it ends, and without one std::thread throws
 * as it does when the system has no more. */
#ifndef TURBO_HAILO_HOST_THREADS_H
#define TURBO_HAILO_HOST_THREADS_H

#include <atomic>
#include <memory>
#include <pthread.h>
#include <system_error>
#include <thread>

constexpr int PLENTY = 1 << 20;
static std::atomic<int> threads_left{PLENTY};

static void *run_thread(void *state) {
    std::unique_ptr<std::thread::_State>(static_cast<std::thread::_State *>(state))->_M_run();
    ++threads_left;
    return nullptr;
}

void std::thread::_M_start_thread(_State_ptr state, void (*)()) {
    if (--threads_left < 0 || pthread_create(&_M_id._M_thread, nullptr, run_thread, state.get())) {
        ++threads_left;
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "no thread left");
    }
    (void)state.release();
}

#endif
