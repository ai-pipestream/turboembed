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

/* Each submitted job gets a distinct ticket. The owner here is independent of the
 * session, model, VDevice and SDK callback object (which shutdown may discard).
 * Only frame memory is kept: its destruction cannot wait on an SDK job. */
class FrameReservations {
  public:
    FrameReservations(size_t max_jobs, size_t max_bytes) : jobs_(max_jobs), max_bytes_(max_bytes) {}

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
};

// The backend holds its device registry lock during lookup and enumeration.
class DeviceFrameReservations {
  public:
    FrameReservations &for_device(const std::string &id) {
        return tables_.try_emplace(id, 128, size_t{96} << 20).first->second;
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
