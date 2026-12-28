/* SPDX-License-Identifier: Apache-2.0
 *
 * The Hailo backend: Hailo accelerators through HailoRT, behind
 * include/turbo/turbo_backend.h. It lists the devices HailoRT finds and
 * opens a context on one (devices.cpp). It runs embed on a HEF (FORMAT_HEF,
 * INPUT_EMBEDDINGS to OUTPUT_HIDDEN_STATES) through the C++ InferModel API
 * in embed.cpp: the word rows are gathered on the host, the encoder runs on
 * the device, and pooling and normalize run on the host.
 *
 * Every function here is called from any thread.
 */

#include <turbo/turbo_backend.h>

#include <hailo/hailort.h>

#include "devices.h"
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

using turbo_hailo::Execution;
using turbo_hailo::FrameReservations;
using turbo_hailo::backend::Context;
using turbo_hailo::backend::DeviceEntry;
using turbo_hailo::backend::context_create;
using turbo_hailo::backend::context_release;
using turbo_hailo::backend::copy_str;
using turbo_hailo::backend::device_count;
using turbo_hailo::backend::device_info;
using turbo_hailo::backend::guarded;
using turbo_hailo::backend::refuse;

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

// ---- Buffers -------------------------------------------------------------------
//
// Buffers are host memory: the device's own memory is HailoRT's, reached
// only through the frames it sends, so HOST is the one placement.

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
            turbo_hailo::Model::load(*m->device->vdevice, d, m->device->runs, m->device->models, m->device->frames,
                                     *m->device->release, m->device->mode, m->device->reclaims_refusals, m->hef);
        if (f) return failed(err, f);
        if (desc->format == TURBO_FORMAT_HEF_PAIR) {
            d.hef = desc->artifact2;
            d.hef_bytes = desc->artifact2_bytes;
            const auto second =
                turbo_hailo::Model::load(*m->device->vdevice, d, m->device->runs, m->device->models, m->device->frames,
                                         *m->device->release, m->device->mode, m->device->reclaims_refusals, m->tail);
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
        // The frames, the bindings and the scratch were made with the
        // session, and only the run after one that failed makes any anew.
        // What HailoRT allocates is its own and is not counted here.
        out->host_allocs = s->run->allocs() + (s->tail ? s->tail->allocs() : 0);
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
