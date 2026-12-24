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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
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
    bool second = false; // the row's second copy, on a device whose frames are verified
};

class FrameReservations;

enum class Execution { Standard, Direct10H, Scheduled10H1, Scheduled10H32 };
std::optional<Execution> execution_mode(bool hailo10h, const char *scheduler_burst);
const char *execution_name(Execution mode);
uint16_t execution_burst(Execution mode);

/* A frame of a run that submits every row twice and compares what comes back:
 * its row, and whether it is the row's second copy. */
struct Copy {
    uint32_t row;
    bool second;
};

/* The frame-th frame of such a run. A pass through the contexts loads their
 * weights once for all its frames. What goes wrong there can change every
 * frame of the pass alike, and two copies in one pass would still agree. So
 * they are at least apart frames from each other: first copies of apart rows,
 * then second and first copies in turn, then the second copies still due. With
 * apart a burst no pass is long enough for both. A run of fewer rows is apart
 * by all of them, and the device starts on the first half (Model::together)
 * while the host fills the next frame. That is measured and not enforced
 * (docs/hailo.md, Rows a run): HailoRT does not say when a pass starts, and
 * to wait for its first output takes such a run 8 to 55 ms longer. */
Copy copy_of(uint64_t frame, uint32_t rows, uint32_t apart);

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
     * runs across every model sharing the vdevice; direct activates and
     * deactivates the configured model per run (Hailo-10H).
     * reclaims_refusals says the vdevice runs a local scheduled Hailo-8
     * family device, where a queue-full refusal launched nothing. */
    static Failure load(hailort::VDevice &vdevice, const ModelDesc &desc, std::recursive_mutex &runs,
                        FrameReservations &frames, Execution mode, bool reclaims_refusals, std::unique_ptr<Model> &out);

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
    hailort::ConfiguredInferModel &configured() { return *configured_; }
    bool direct() const { return mode_ == Execution::Direct10H; }
    bool verify() const { return mode_ != Execution::Standard; }
    /* The frames a run submits for each row. */
    uint32_t copies() const { return verify() ? 2 : 1; }
    /* A refused submission gives its frame back only on a local scheduled
     * Hailo-8, Hailo-8L or Hailo-8 A0, and only for HAILO_QUEUE_IS_FULL. */
    bool reclaims_refusals() const { return reclaims_refusals_; }

    /* Frames the device runs through each context before it switches to
     * the next: the batch the model is configured with. */
    uint32_t burst() const { return burst_; }
    /* Frames HailoRT queues at once. */
    uint32_t queue() const { return queue_; }

    /* The frames a run of this many rows has the device wait for before each
     * pass through the contexts, so that they go in one: up to a burst. On a
     * Hailo-10H that is each row's first copy, and then each row's second
     * (copy_of). A run of a burst of rows or more starts at once there: the
     * host sends a frame to that chip as it queues it, the chip would be idle
     * for as long as the frames take to arrive, and the copies are a burst
     * apart as they are. */
    uint32_t together(uint32_t rows) const;

    /* Has HailoRT's scheduler wait until this many frames are queued, at most
     * a burst, before the device starts on them. By itself it starts on the
     * first frame alone, and the frames queued meanwhile load every context a
     * second time. HailoRT shares this between all models made from one HEF
     * and nothing else ends the wait, so a run asks for one frame, HailoRT's
     * own number, before it submits its last frame. Asks only when the number
     * changes. */
    Failure gather(uint32_t frames);

    /* For a run that stopped short: HailoRT's own number again and, with
     * frames queued that wait for the rest of their pass, a start for them.
     * The number alone starts nothing. HailoRT's scheduler looks at its queue
     * when a frame is queued or done and when a configured model is released,
     * so this configures the model once more and releases that: 1 ms on a
     * Hailo-8, 90 to 130 on a Hailo-10H. Another frame would do too, but every
     * slot can be in flight. Reports nothing: the run has its own failure to
     * report. */
    void let_go(bool waiting) noexcept;

    /* Releases the configured model under the VDevice lock. Outstanding
     * frame storage has its own lifetime. */
    ~Model();

  private:
    Model(std::recursive_mutex &runs, FrameReservations &frames) : runs_(runs), frames_(frames) {}

    ModelDesc desc_;
    std::shared_ptr<hailort::InferModel> infer_;
    std::unique_ptr<hailort::ConfiguredInferModel> configured_;
    Stream rows_, bias_, live_, hidden_;
    uint32_t burst_ = 0, queue_ = 0;
    /* What gather last asked for, and whether HailoRT heeds it yet. */
    uint32_t gathered_ = 1;
    bool waits_ = false;
    std::recursive_mutex &runs_;
    FrameReservations &frames_;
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
     * than 0 is refused: the HEF folds type 0 in as a constant. After a
     * run that failed on the device, write and run are TURBO_E_INVALID_STATE
     * until the session is released. A refused write leaves nothing
     * written. */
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
     * range's index. h2d and d2h count the frames' bytes. */
    Failure run(float *out, uint64_t &h2d, uint64_t &d2h);

    /* Detaches remaining jobs under the VDevice lock. Their frame buffers stay
     * reserved until HailoRT reports completion. */
    ~Session();

    uint32_t normalize() const { return rows_.normalize; }

  private:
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
    std::vector<uint8_t> first_frames_; // Hailo-10H repeat check: the outputs whose second copy is not back
    std::vector<double> sum_;   // one row's pooled values, before the cut and the norm
    std::vector<std::unique_ptr<Slot>> slots_;
    bool written_ = false;
    /* How long a run, and the release, wait for a frame (frame_timeout,
     * embed.cpp). */
    std::chrono::milliseconds frame_timeout_{0};
    /* A failed inference may leave a slot owned by the device, even if
     * constructing its diagnostic throws. */
    bool unusable_ = false;
    std::string broken_;
};

} // namespace turbo_hailo

#endif
