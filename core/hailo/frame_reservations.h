/* SPDX-License-Identifier: Apache-2.0 */
#ifndef TURBO_HAILO_FRAME_RESERVATIONS_H
#define TURBO_HAILO_FRAME_RESERVATIONS_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace turbo_hailo {

struct FrameBuffers;

// HailoRT requires each in-place stream buffer to be aligned separately.
constexpr size_t FRAME_ALIGN = 16384;

// Each physical device's table. A scheduled window can hold 64 S128 BGE-base
// frames at 768 KiB each. Leave room for another full window if the first
// remains outstanding.
constexpr size_t FRAME_LIMIT = 128;
constexpr size_t FRAME_BYTE_LIMIT = size_t{96} << 20;

/* Each submitted job gets a distinct ticket. The owner here is independent of the
 * session, model, VDevice and SDK callback object (which shutdown may discard).
 * Its frame memory is all that is released here: that cannot wait on an SDK job. */
class FrameReservations {
  public:
    FrameReservations(size_t max_jobs, size_t max_bytes) : jobs_(max_jobs), max_bytes_(max_bytes) {}

    // Size the actual allocations, including a block for an empty stream.
    // Use the total capacity here. Only reserve() charges outstanding jobs.
    template <size_t N>
    bool window_allocations(size_t slots, const std::array<size_t, N> &sizes, std::array<size_t, N> &allocations) const {
        if (slots == 0 || slots > jobs_.size()) return false;
        size_t remaining = max_bytes_ / slots;
        for (size_t i = 0; i < sizes.size(); ++i) {
            const size_t blocks = sizes[i] ? 1 + (sizes[i] - 1) / FRAME_ALIGN : 1;
            if (blocks > remaining / FRAME_ALIGN) return false;
            allocations[i] = blocks * FRAME_ALIGN;
            remaining -= allocations[i];
        }
        return true;
    }


    uint64_t reserve(const std::shared_ptr<FrameBuffers> &buffers, const std::array<size_t, 4> &allocations) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (active_ == jobs_.size()) return 0;
        size_t charge = 0;
        for (size_t bytes : allocations) {
            if (bytes > max_bytes_ - used_ - charge) return 0;
            charge += bytes;
        }
        // The ticket selects a table entry and distinguishes successive uses
        // of it. With a free entry, at most one turn of the table is needed.
        while (last_ != std::numeric_limits<uint64_t>::max()) {
            const auto id = ++last_;
            auto &job = jobs_[id % jobs_.size()];
            if (job.id) continue;
            job = {buffers, id, charge, false};
            used_ += charge;
            ++active_;
            return id;
        }
        return 0;
    }

    void complete(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!id || jobs_.empty()) return;
        auto &job = jobs_[id % jobs_.size()];
        if (job.id != id) return;
        used_ -= job.bytes;
        if (job.retired) --retired_;
        --active_;
        job = {};
    }

    bool pending(uint64_t id) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return id && !jobs_.empty() && jobs_[id % jobs_.size()].id == id;
    }

    void retire(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!id || jobs_.empty()) return;
        auto &job = jobs_[id % jobs_.size()];
        if (job.id == id && !job.retired) {
            job.retired = true;
            ++retired_;
        }
    }

    uint32_t retired() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return retired_;
    }

    /* Keeps for good what HailoRT uses when a frame it gave up comes back. */
    void keep(std::shared_ptr<void> used) {
        std::lock_guard<std::mutex> lock(mutex_);
        kept_.push_back(std::move(used));
    }

  private:
    struct Job {
        std::shared_ptr<FrameBuffers> buffers;
        uint64_t id = 0;
        size_t bytes = 0;
        bool retired = false;
    };
    std::vector<Job> jobs_;
    const size_t max_bytes_;
    mutable std::mutex mutex_;
    uint64_t last_ = 0;
    size_t active_ = 0, used_ = 0;
    uint32_t retired_ = 0;
    std::vector<std::shared_ptr<void>> kept_;
};

// The backend holds its device registry lock during lookup and enumeration.
class DeviceFrameReservations {
  public:
    FrameReservations &for_device(const std::string &id) {
        return tables_.try_emplace(id, FRAME_LIMIT, FRAME_BYTE_LIMIT).first->second;
    }

    uint32_t retired() const {
        uint32_t total = 0;
        for (const auto &entry : tables_) total += entry.second.retired();
        return total;
    }

  private:
    std::map<std::string, FrameReservations> tables_;
};

} // namespace turbo_hailo
#endif
