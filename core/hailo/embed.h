/* SPDX-License-Identifier: Apache-2.0
 *
 * Embed on a Hailo device through HailoRT's InferModel: a model is a HEF
 * that takes the word-embedding rows of a fixed-length frame and an
 * additive attention bias per head, and gives the encoder's hidden states;
 * a session looks the rows up on the host, quantizing each value as it
 * writes it into the frame HailoRT sends, keeps two bursts of frames in
 * flight, and pools and normalizes each frame's hidden states on the host
 * as it comes back. backend.cpp puts these behind the turbo_backend table.
 */

#ifndef TURBO_HAILO_EMBED_H
#define TURBO_HAILO_EMBED_H

#include <turbo/turbo.h>

#include <hailo/hailort.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace turbo_hailo {

/* A failure, as a status and a message for turbo_error. */
struct Failure {
    int32_t code = TURBO_OK;
    std::string message;
    uint32_t field = 0;
    explicit operator bool() const { return code != TURBO_OK; }
};

/* One element of a frame, as HailoRT lays it out: its width and the
 * quantization that maps a float onto it. */
struct Stream {
    std::string name;
    size_t frame_bytes = 0;
    size_t element_bytes = 0;   // 1 or 2
    float scale = 1.f;
    float zero_point = 0.f;
};

/* What model_load hands over: the HEF's bytes and the word table, both
 * the core's, unchanged until the model is released. */
struct ModelDesc {
    const void *hef = nullptr;
    uint64_t hef_bytes = 0;
    const float *word_table = nullptr;   // [vocab, hidden] F32
    bool token_live = false;  // Fixed DeBERTa graph masks query and feature lanes.
    uint32_t vocab = 0;
    uint32_t hidden = 0;
    uint32_t heads = 0;
    uint32_t seq = 0;   // the HEF's fixed frame length
};

/* A frame's memory, aligned to FRAME_ALIGN (embed.cpp): HailoRT warns on
 * every frame in memory it finds unaligned, and moves it slower. */
struct Frame {
    std::unique_ptr<uint8_t, void (*)(void *)> p{nullptr, std::free};
    size_t n = 0, allocated = 0;
    bool resize(size_t bytes, size_t allocation);
    uint8_t *data() { return p.get(); }
    const uint8_t *data() const { return p.get(); }
    size_t size() const { return n; }
};

/* The storage the SDK may still access after a session is released. */
struct FrameBuffers {
    Frame rows, bias, live, hidden;
};

/* Bindings and job handles are released under the VDevice lock. */
struct Slot {
    std::shared_ptr<FrameBuffers> buffers = std::make_shared<FrameBuffers>();
    // A callback can outlive the slot. Reuse this cell only after the slot finishes successfully.
    std::shared_ptr<std::atomic<hailo_status>> completion =
        std::make_shared<std::atomic<hailo_status>>(HAILO_UNINITIALIZED);
    uint64_t ticket = 0;
    std::optional<hailort::ConfiguredInferModel::Bindings> bindings;
    hailort::AsyncInferJob job;
    bool busy = false;
    uint32_t row = 0;
};

/* A configured model, the model it was made from, which is to outlive it, and
 * how many frames HailoRT has taken on it and not called back. A callback can
 * outlive all of them, so it shares the count. */
struct Configured {
    std::shared_ptr<hailort::InferModel> infer;
    hailort::ConfiguredInferModel model;
    std::shared_ptr<std::atomic<int>> frames = std::make_shared<std::atomic<int>>(0);
    std::unique_ptr<Configured> next = nullptr; // in a list to release, or in one to keep
};

class FrameReservations;

/* Ends the runs that failed: releases their configured models on a thread of
 * its own, one run at a time. A vdevice has one, made with it. So a run that
 * fails needs neither a thread nor memory, which it might not get, and none
 * starts before the last failed one is over. */
class Release {
  public:
    /* chip is the device where HailoRT 4 runs it in this process, and null
     * elsewhere. Throws std::system_error if there is no thread. */
    Release(FrameReservations &frames, hailort::Device *chip);
    /* Waits until HailoRT is done with everything start took. On a Hailo-8 that
     * is silent, HailoRT gives up after minutes. */
    ~Release();

    /* Takes the configured models of one HEF, the failed run's last: they share
     * the HEF's streams, and HailoRT ends frames only with the last of them.
     * Beside another it waits for them. Returns when they are released, or when
     * the device turns out to be silent, or after wait_. */
    void start(std::unique_ptr<Configured> first);
    /* Takes one more, if HailoRT waits for a silent device. */
    void add(std::unique_ptr<Configured> &model);
    /* A failure that says why the last failed run is not over, if it is not. A
     * silent device is asked again, and the wait is no longer than wait_. */
    Failure over();

  private:
    enum class State { Done, Asks, Silent, Releases };
    void work();
    /* What the chip answers to something harmless. */
    hailo_status ask() noexcept;
    /* Waits until the runs are over, which it returns, or the device is silent,
     * or for wait_. */
    bool settle(std::unique_lock<std::mutex> &lock);

    FrameReservations &frames_;
    hailort::Device *const chip_;
    /* On a device that answers, a release takes 132 ms at most (docs/hailo.md),
     * and a question to a silent one a second. */
    std::chrono::milliseconds wait_{2000};
    std::mutex mutex_;
    std::condition_variable news_;
    std::unique_ptr<Configured> going_;
    State state_ = State::Done;
    bool ended_ = false;
    std::thread thread_; // last: it uses the others
};

enum class Execution { Standard, Direct10H, Scheduled10H1, Scheduled10H32 };
std::optional<Execution> execution_mode(bool hailo10h, const char *scheduler_burst);
const char *execution_name(Execution mode);
uint16_t execution_burst(Execution mode);

// Use the same limit for the SDK batch and the session ring.
template <typename InferModel>
uint16_t configure_burst(InferModel &infer, Execution mode) {
    const auto burst = execution_burst(mode);
    infer.set_batch_size(burst);
    return burst;
}

class Model {
  public:
    /* The HEF configured on vdevice, checked against desc: two inputs, the
     * rows [seq, hidden] and the bias [seq, heads * seq] or [heads * seq], and one output
     * [seq, hidden]. The lock serializes model and session lifecycles and
     * runs across every model sharing the vdevice, loaded lists them, and
     * release ends their failed runs; direct activates and deactivates the
     * configured model per run (Hailo-10H).
     * reclaims_refusals says the vdevice runs a local scheduled Hailo-8
     * family device, where a queue-full refusal launched nothing. */
    static Failure load(hailort::VDevice &vdevice, const ModelDesc &desc, std::recursive_mutex &runs,
                        std::vector<Model *> &loaded, FrameReservations &frames, Release &release, Execution mode,
                        bool reclaims_refusals, std::unique_ptr<Model> &out);

    const ModelDesc &desc() const { return desc_; }
    const Stream &rows() const { return rows_; }
    const Stream &bias() const { return bias_; }
    const Stream &live() const { return live_; }
    const Stream &hidden() const { return hidden_; }

    /* Model and session lifecycle operations and runs on one vdevice take
     * turns from whichever caller holds this shared lock. It is recursive
     * so a refused create can release its partial object on the same thread. */
    std::recursive_mutex &runs() { return runs_; }
    FrameReservations &frames() { return frames_; }

    /* Configures the model unless it is configured, for whoever uses
     * configured() next. Fails while a failed run on the vdevice is not over.
     * Bindings made before a drop serve afterwards: they hold the streams'
     * names and sizes and the session's buffers. */
    Failure ready();
    Configured &configured() { return *configured_; }

    /* Releases the configured model after a run that failed. That ends the
     * frames the run left in flight, whose callbacks have run when this
     * returns, if the device still answers. And HailoRT takes no more frames
     * on a configured model once it has refused a submission or aborted the
     * streams, so the next run needs a new one in any case (ready). */
    void drop() noexcept;
    bool direct() const { return mode_ == Execution::Direct10H; }
    bool verify() const { return mode_ != Execution::Standard; }
    /* A refused submission gives its frame back only on a local scheduled
     * Hailo-8, Hailo-8L or Hailo-8 A0, and only for HAILO_QUEUE_IS_FULL. */
    bool reclaims_refusals() const { return reclaims_refusals_; }

    /* Frames the device runs through each context before it switches to
     * the next: the batch the model is configured with. */
    uint32_t burst() const { return burst_; }
    /* Frames HailoRT queues at once. */
    uint32_t queue() const { return queue_; }

    /* Releases the configured model under the VDevice lock. Outstanding
     * frame storage has its own lifetime, and so has what release holds of the
     * model. */
    ~Model();

  private:
    Model(std::recursive_mutex &runs, std::vector<Model *> &loaded, FrameReservations &frames, Release &release)
        : runs_(runs), loaded_(loaded), frames_(frames), release_(release) {}

    /* Whether HailoRT counts the frames of both together: with its scheduler
     * on, models of one HEF share its streams. */
    bool shares(const Model &other) const;

    ModelDesc desc_;
    std::shared_ptr<hailort::InferModel> infer_;
    std::unique_ptr<Configured> configured_;
    Stream rows_, bias_, live_, hidden_;
    uint32_t burst_ = 0, queue_ = 0;
    std::recursive_mutex &runs_;
    std::vector<Model *> &loaded_;
    FrameReservations &frames_;
    Release &release_;
    Execution mode_ = Execution::Standard;
    bool reclaims_refusals_ = false;
};

/* The rows of one run, as embed_write and embed_write_ranges pass them. */
struct Rows {
    uint32_t batch = 0, seq = 0, row_stride = 0;
    const int32_t *ids = nullptr;
    const int32_t *mask = nullptr;
    const int32_t *types = nullptr;   // NULL for all zero
    uint32_t pooling = 0, normalize = 0, output_dim = 0;
};

class Session {
  public:
    /* Frames for max_batch rows of up to max_seq tokens: up to two of the
     * model's bursts in flight, the session's copy of the rows, and room
     * for max_ranges ranges. The frame storage is allocated here. */
    static Failure create(Model &model, uint32_t max_batch, uint32_t max_seq, uint32_t max_ranges,
                          std::unique_ptr<Session> &out);

    /* The rows and options of the next run, copied. A token type other
     * than 0 is refused: the HEF folds type 0 in as a constant. A refused
     * write leaves nothing written. */
    Failure write(const Rows &rows);

    /* The rows as write takes them, and count ranges of their tokens, copied
     * into memory made with the session. The run then gives one vector per
     * range, in the order written: the mean over the range's tokens whose
     * mask is 1, cut and normalized as the rows say. pooling must be
     * TURBO_POOLING_MEAN. A refused write leaves nothing written. */
    Failure write_ranges(const Rows &rows, const turbo_token_range *ranges, uint32_t count);

    /* Runs every row, pooling and normalizing into out, packed F32: after
     * write, [batch, output_dim], a row's vector at the row's index;
     * after write_ranges, [count, output_dim], a range's vector at the
     * range's index. h2d and d2h count the frames' bytes. A run that fails
     * takes the rows and leaves nothing with the device (Model::drop). The
     * session can be written and run again. */
    Failure run(float *out, uint64_t &h2d, uint64_t &d2h);

    /* Detaches remaining jobs under the VDevice lock. Their frame buffers stay
     * reserved until HailoRT reports completion. */
    ~Session();

    uint32_t normalize() const { return rows_.normalize; }

    /* Heap allocations of the last run: none, unless a run before it failed.
     * Then the model and the slots whose frames did not come back are new. */
    uint32_t allocs() const { return allocs_; }

  private:
    /* A slot with its own memory, bound to the model's streams. */
    Failure open(std::unique_ptr<Slot> &out);
    /* Lets go of a slot whose frame may still be with the device. Its memory
     * stays reserved until HailoRT reports completion. */
    void give_up(Slot &slot);
    void fill(Slot &slot, uint32_t row);
    void pool(const Slot &slot, float *out);
    void mean(const Slot &slot, const int32_t *mask, uint32_t start, uint32_t end);
    void put_vector(float *dst);

    Model *model_ = nullptr;
    uint32_t max_batch_ = 0, max_seq_ = 0, max_ranges_ = 0;
    Rows rows_;
    /* The ranges write_ranges kept, in the order written, and whether the
     * next run pools them instead of the rows. Reserved for max_ranges at
     * create, so a write copies into it without allocating. */
    std::vector<turbo_token_range> ranges_;
    bool by_ranges_ = false;
    std::vector<int32_t> ids_, mask_;
    std::vector<uint8_t> first_frame_; // Hailo-10H repeat check, before pooling
    std::vector<double> sum_;   // one row's pooled values, before the cut and the norm
    /* The bytes of a slot's rows, bias, live and hidden streams, and of the
     * memory each gets. */
    std::array<size_t, 4> sizes_{}, allocations_{};
    std::vector<std::unique_ptr<Slot>> slots_;
    bool written_ = false;
    uint32_t allocs_ = 0;
    /* How long a run waits for a frame (frame_timeout, embed.cpp). */
    std::chrono::milliseconds frame_timeout_{0};
};

} // namespace turbo_hailo

#endif
