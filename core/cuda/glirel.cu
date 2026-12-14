/* SPDX-License-Identifier: Apache-2.0
 *
 * The GLiREL head pipeline on an NVIDIA GPU (turbo::device::glirel, #2924):
 *   - token_rep_layer.projection over [words + 2 * labels, E] -> H
 *   - bidirectional word LSTM over [words, H] -> [words, H]
 *   - label marker pair mean + prompt_rep_layer MLP -> [labels, H]
 *   - entity first/last word gather + SpanMarkerV1 MLP -> [entities, H]
 *   - factored pair MLP + fused tiled [pairs, labels] scoring.
 */

#include "span_heads.cuh"

namespace {

using namespace turbo_span_heads;

__global__ void mean_label_pairs(const float *__restrict__ src, float *__restrict__ dst, int32_t n_labels, int32_t H) {
    const size_t total = (size_t)n_labels * H;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t l = (int32_t)(idx / (size_t)H);
        const int32_t j = (int32_t)(idx % (size_t)H);
        const float *pair = src + (size_t)l * (2 * H);
        dst[idx] = 0.5f * (pair[j] + pair[H + j]);
    }
}

__global__ void gather_entity_words(const float *__restrict__ lstm, const int32_t *__restrict__ entities,
                                    float *__restrict__ first_out, float *__restrict__ last_out, int32_t n_ent,
                                    int32_t H) {
    const size_t total = (size_t)n_ent * H;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t k = (int32_t)(idx / (size_t)H);
        const int32_t j = (int32_t)(idx % (size_t)H);
        const int32_t s = entities[(size_t)k * 2];
        const int32_t e = entities[(size_t)k * 2 + 1];
        first_out[idx] = lstm[(size_t)s * H + j];
        last_out[idx] = lstm[(size_t)e * H + j];
    }
}

__global__ void add_two_bias_relu(const float *__restrict__ a, const float *__restrict__ b,
                                  const float *__restrict__ bias, float *__restrict__ out, int32_t rows, int32_t cols) {
    const size_t total = (size_t)rows * cols;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t c = (int32_t)(idx % (size_t)cols);
        out[idx] = fmaxf(a[idx] + b[idx] + bias[c], 0.0f);
    }
}

} // namespace

struct turbo_cuda_glirel_desc {
    const float *proj_w;
    const float *proj_b;
    const float *lstm_w;
    const float *lstm_u;
    const float *lstm_b;
    const float *prompt_w0;
    const float *prompt_b0;
    const float *prompt_w1;
    const float *prompt_b1;
    const float *start_w0;
    const float *start_b0;
    const float *start_w1;
    const float *start_b1;
    const float *end_w0;
    const float *end_b0;
    const float *end_w1;
    const float *end_b1;
    const float *ent_first0_w;
    const float *ent_first1_w;
    const float *ent_bias;
    const float *ent_last_w;
    const float *ent_last_b;
    const float *pair_first0_w;
    const float *pair_first1_w;
    const float *pair_bias;
    const float *pair_fold_w;
    const float *pair_last_b;
    int32_t ordinal;
    int32_t enc_width;
    int32_t width;
    int32_t prompt_inter;
    int32_t start_inter;
    int32_t end_inter;
    int32_t ent_inter;
    int32_t pair_inter;
};

struct turbo_cuda_glirel_pass_args {
    const float *rows;
    float *out_lstm;
    float *out_types;
    int32_t n_words;
    int32_t n_labels;
    int32_t copy_outputs;
};

struct turbo_cuda_glirel_pairs_args {
    const float *host_lstm;
    const float *host_types;
    const int32_t *entities;
    const int32_t *pairs;
    float *out_logits;
    int32_t n_words;
    int32_t n_labels;
    int32_t n_entities;
    int32_t n_pairs;
    int32_t use_work_state;
};

struct turbo_cuda_glirel {
    int ordinal;
    int32_t enc_width, width, prompt_inter, start_inter, end_inter, ent_inter, pair_inter;
    Buffer proj_w, proj_b, lstm_w, lstm_u, lstm_b;
    Buffer prompt_w0, prompt_b0, prompt_w1, prompt_b1;
    Buffer start_w0, start_b0, start_w1, start_b1;
    Buffer end_w0, end_b0, end_w1, end_b1;
    Buffer ent_first0_w, ent_first1_w, ent_bias, ent_last_w, ent_last_b;
    Buffer pair_first0_w, pair_first1_w, pair_bias, pair_fold_w, pair_last_b;
};

struct turbo_cuda_glirel_work {
    int ordinal = -1;
    cudaStream_t stream = nullptr;
    Buffer rows, projected, lstm_proj, lstm_large, lstm, means, mid, types;
    Buffer entities_idx, pairs_idx, first_w, last_w, proj_s, proj_e;
    Buffer ent_a, ent_b, ent_hid, ent_rep, head_f, tail_f, folded_types, folded_bias, logits, flags;
};

extern "C" void turbo_cuda_glirel_work_free(turbo_cuda_glirel_work *w);

static int ensure_glirel_work(const turbo_cuda_glirel *g, turbo_cuda_glirel_work **work, char *msg, size_t len) {
    turbo_cuda_glirel_work *w = *work;
    if (w && w->ordinal != g->ordinal) {
        turbo_cuda_glirel_work_free(w);
        w = *work = nullptr;
        TURBO_HEAD_TRY(cudaSetDevice(g->ordinal), "cudaSetDevice");
    }
    if (!w) {
        w = new turbo_cuda_glirel_work();
        w->ordinal = g->ordinal;
        cudaError_t e;
        {
            std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
            e = cudaStreamCreateWithFlags(&w->stream, cudaStreamNonBlocking);
        }
        if (e != cudaSuccess) {
            delete w;
            return turbo_span_heads::failed(e, "cudaStreamCreateWithFlags", msg, len);
        }
        *work = w;
    }
    return turbo_span_heads::HEAD_OK;
}

extern "C" {

int turbo_cuda_glirel_new(const turbo_cuda_glirel_desc *d, turbo_cuda_glirel **out, char *msg, size_t len) {
    using namespace turbo_span_heads;
    Scope scope(d->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    auto *g = new turbo_cuda_glirel{d->ordinal,
                                    d->enc_width,
                                    d->width,
                                    d->prompt_inter,
                                    d->start_inter,
                                    d->end_inter,
                                    d->ent_inter,
                                    d->pair_inter,
                                    {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {},
                                    {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    const size_t E = (size_t)d->enc_width, H = (size_t)d->width, L = H / 2, f = sizeof(float);
    const size_t Pf = (size_t)d->prompt_inter, Sf = (size_t)d->start_inter, Ef = (size_t)d->end_inter;
    const size_t EntF = (size_t)d->ent_inter, PairF = (size_t)d->pair_inter;
    const struct {
        Buffer *dst;
        const float *src;
        size_t count;
    } items[] = {
        {&g->proj_w, d->proj_w, H * E},
        {&g->proj_b, d->proj_b, H},
        {&g->lstm_w, d->lstm_w, 8 * L * H},
        {&g->lstm_u, d->lstm_u, 8 * L * L},
        {&g->lstm_b, d->lstm_b, 8 * L},
        {&g->prompt_w0, d->prompt_w0, Pf * H},
        {&g->prompt_b0, d->prompt_b0, Pf},
        {&g->prompt_w1, d->prompt_w1, H * Pf},
        {&g->prompt_b1, d->prompt_b1, H},
        {&g->start_w0, d->start_w0, Sf * H},
        {&g->start_b0, d->start_b0, Sf},
        {&g->start_w1, d->start_w1, H * Sf},
        {&g->start_b1, d->start_b1, H},
        {&g->end_w0, d->end_w0, Ef * H},
        {&g->end_b0, d->end_b0, Ef},
        {&g->end_w1, d->end_w1, H * Ef},
        {&g->end_b1, d->end_b1, H},
        {&g->ent_first0_w, d->ent_first0_w, EntF * H},
        {&g->ent_first1_w, d->ent_first1_w, EntF * H},
        {&g->ent_bias, d->ent_bias, EntF},
        {&g->ent_last_w, d->ent_last_w, H * EntF},
        {&g->ent_last_b, d->ent_last_b, H},
        {&g->pair_first0_w, d->pair_first0_w, PairF * H},
        {&g->pair_first1_w, d->pair_first1_w, PairF * H},
        {&g->pair_bias, d->pair_bias, PairF},
        {&g->pair_fold_w, d->pair_fold_w, PairF * H},
        {&g->pair_last_b, d->pair_last_b, H},
    };
    for (const auto &it : items) {
        const cudaError_t e = upload_sync(*it.dst, it.src, it.count * f);
        if (e != cudaSuccess) {
            delete g;
            return failed(e, "copying GLiREL head weights to the device", msg, len);
        }
    }
    *out = g;
    return HEAD_OK;
}

void turbo_cuda_glirel_free(turbo_cuda_glirel *g) {
    if (!g) return;
    turbo_span_heads::Scope scope(g->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    delete g;
}

void turbo_cuda_glirel_work_free(turbo_cuda_glirel_work *w) {
    if (!w) return;
    turbo_span_heads::Scope scope(w->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    if (w->stream) cudaStreamDestroy(w->stream);
    delete w;
}

int turbo_cuda_glirel_pass(const turbo_cuda_glirel *g, turbo_cuda_glirel_work **work,
                           const turbo_cuda_glirel_pass_args *args, char *msg, size_t len) {
    using namespace turbo_span_heads;
    Scope scope(g->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    const int rc = ensure_glirel_work(g, work, msg, len);
    if (rc != HEAD_OK) return rc;
    turbo_cuda_glirel_work *w = *work;

    const int32_t E = g->enc_width, H = g->width, L = H / 2;
    const int32_t N = args->n_words, M = args->n_labels;
    if (N < 0 || M < 0) return invalid_dim("GLiREL negative word or label count", msg, len);
    const int64_t total64 = (int64_t)N + 2 * (int64_t)M;
    if (total64 > INT32_MAX) return invalid_dim("GLiREL words + 2 * labels exceeds i32", msg, len);
    const int32_t total = (int32_t)total64;
    const size_t f = sizeof(float);

    TURBO_HEAD_TRY(fit_elems(w->rows, (size_t)total * E, f), "allocating GLiREL rows");
    TURBO_HEAD_TRY(fit_elems(w->projected, (size_t)total * H, f), "allocating GLiREL projected");
    TURBO_HEAD_TRY(fit_elems(w->lstm_proj, (size_t)N * 8 * L, f), "allocating GLiREL LSTM proj");
    TURBO_HEAD_TRY(fit_elems(w->lstm_large, (size_t)6 * L, f), "allocating GLiREL LSTM state");
    TURBO_HEAD_TRY(fit_elems(w->lstm, (size_t)N * H, f), "allocating GLiREL LSTM out");
    TURBO_HEAD_TRY(fit_elems(w->means, (size_t)M * H, f), "allocating GLiREL label means");
    TURBO_HEAD_TRY(fit_elems(w->mid, (size_t)M * g->prompt_inter, f), "allocating GLiREL prompt mid");
    TURBO_HEAD_TRY(fit_elems(w->types, (size_t)M * H, f), "allocating GLiREL types");
    TURBO_HEAD_TRY(fit_outside_capture(w->flags, sizeof(uint32_t)), "allocating GLiREL flags");

    cudaStream_t st = w->stream;
    uint32_t *bad_dev = w->flags.as<uint32_t>();
    TURBO_HEAD_TRY(cudaMemsetAsync(bad_dev, 0, sizeof(uint32_t), st), "clearing GLiREL flags");
    if (total > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->rows.p, args->rows, (size_t)total * E * f, cudaMemcpyHostToDevice, st),
                       "copying GLiREL rows");
        TURBO_HEAD_TRY(launch_check_finite(w->rows.as<float>(), (size_t)total * E, bad_dev, BAD_INPUT, st),
                       "checking GLiREL rows");
        TURBO_HEAD_TRY(launch_gemm<false>(w->rows.as<float>(), g->proj_w.as<float>(), g->proj_b.as<float>(),
                                          w->projected.as<float>(), total, H, E, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiREL projection");
    }
    if (N > 0) {
        TURBO_HEAD_TRY(launch_bilstm_seq(w->projected.as<float>(), g->lstm_w.as<float>(), g->lstm_u.as<float>(),
                                         g->lstm_b.as<float>(), w->lstm_proj.as<float>(), w->lstm_large.as<float>(),
                                         w->lstm.as<float>(), N, L, bad_dev, BAD_RECURRENT, st),
                       "launching GLiREL BiLSTM");
    }
    if (M > 0) {
        const unsigned blocks = (unsigned)std::min<size_t>(((size_t)M * H + 255) / 256, 1024);
        mean_label_pairs<<<blocks, 256, 0, st>>>(w->projected.as<float>() + (size_t)N * H, w->means.as<float>(), M, H);
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiREL label mean");
        TURBO_HEAD_TRY(launch_gemm<true>(w->means.as<float>(), g->prompt_w0.as<float>(), g->prompt_b0.as<float>(),
                                         w->mid.as<float>(), M, g->prompt_inter, H, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiREL prompt MLP 0");
        TURBO_HEAD_TRY(launch_gemm<false>(w->mid.as<float>(), g->prompt_w1.as<float>(), g->prompt_b1.as<float>(),
                                          w->types.as<float>(), M, H, g->prompt_inter, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiREL prompt MLP 1");
    }

    if (args->copy_outputs) {
        if (N > 0) {
            TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_lstm, w->lstm.p, (size_t)N * H * f, cudaMemcpyDeviceToHost, st),
                           "copying GLiREL LSTM out");
        }
        if (M > 0) {
            TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_types, w->types.p, (size_t)M * H * f, cudaMemcpyDeviceToHost, st),
                           "copying GLiREL types out");
        }
        uint32_t host_bad = 0;
        TURBO_HEAD_TRY(cudaMemcpyAsync(&host_bad, bad_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, st),
                       "copying GLiREL flags");
        TURBO_HEAD_TRY(cudaStreamSynchronize(st), "running GLiREL pass");
        if (host_bad != 0) return HEAD_NOT_FINITE;
    }
    return HEAD_OK;
}

static int fit_glirel_pairs_work(const turbo_cuda_glirel *g, turbo_cuda_glirel_work *w,
                                 const turbo_cuda_glirel_pairs_args *args, char *msg, size_t len) {
    using namespace turbo_span_heads;
    const int32_t H = g->width, N = args->n_words, M = args->n_labels;
    const int32_t K = args->n_entities, P = args->n_pairs;
    if (N < 0 || M < 0 || K < 0 || P < 0) return invalid_dim("GLiREL negative pairs dimension", msg, len);
    if ((int64_t)P * (int64_t)M > INT32_MAX) return invalid_dim("GLiREL pairs * labels exceeds i32", msg, len);
    const int32_t EntF = g->ent_inter, PairF = g->pair_inter;
    const size_t f = sizeof(float);
    const size_t mid_cols = (size_t)std::max(g->start_inter, g->end_inter);

    if (!args->use_work_state) {
        TURBO_HEAD_TRY(fit_elems(w->lstm, (size_t)N * H, f), "allocating GLiREL LSTM in");
        TURBO_HEAD_TRY(fit_elems(w->types, (size_t)M * H, f), "allocating GLiREL types in");
    }
    TURBO_HEAD_TRY(fit_elems(w->entities_idx, (size_t)K * 2, sizeof(int32_t)), "allocating GLiREL entities");
    TURBO_HEAD_TRY(fit_elems(w->pairs_idx, (size_t)P * 2, sizeof(int32_t)), "allocating GLiREL pairs");
    TURBO_HEAD_TRY(fit_elems(w->first_w, (size_t)K * H, f), "allocating GLiREL first_w");
    TURBO_HEAD_TRY(fit_elems(w->last_w, (size_t)K * H, f), "allocating GLiREL last_w");
    TURBO_HEAD_TRY(fit_elems(w->mid, (size_t)K * mid_cols, f), "allocating GLiREL entity mid");
    TURBO_HEAD_TRY(fit_elems(w->proj_s, (size_t)K * H, f), "allocating GLiREL proj_s");
    TURBO_HEAD_TRY(fit_elems(w->proj_e, (size_t)K * H, f), "allocating GLiREL proj_e");
    TURBO_HEAD_TRY(fit_elems(w->ent_a, (size_t)K * EntF, f), "allocating GLiREL ent_a");
    TURBO_HEAD_TRY(fit_elems(w->ent_b, (size_t)K * EntF, f), "allocating GLiREL ent_b");
    TURBO_HEAD_TRY(fit_elems(w->ent_hid, (size_t)K * EntF, f), "allocating GLiREL ent_hid");
    TURBO_HEAD_TRY(fit_elems(w->ent_rep, (size_t)K * H, f), "allocating GLiREL ent_rep");
    TURBO_HEAD_TRY(fit_elems(w->head_f, (size_t)K * PairF, f), "allocating GLiREL head_f");
    TURBO_HEAD_TRY(fit_elems(w->tail_f, (size_t)K * PairF, f), "allocating GLiREL tail_f");
    TURBO_HEAD_TRY(fit_elems(w->folded_types, (size_t)M * PairF, f), "allocating GLiREL folded_types");
    TURBO_HEAD_TRY(fit_elems(w->folded_bias, (size_t)M, f), "allocating GLiREL folded_bias");
    TURBO_HEAD_TRY(fit_elems(w->logits, (size_t)P * M, f), "allocating GLiREL logits");
    TURBO_HEAD_TRY(fit_outside_capture(w->flags, sizeof(uint32_t)), "allocating GLiREL flags");
    return HEAD_OK;
}

static int launch_glirel_entities(const turbo_cuda_glirel *g, turbo_cuda_glirel_work *w, const int32_t *entities,
                                  int32_t K, uint32_t *bad_dev, char *msg, size_t len) {
    using namespace turbo_span_heads;
    if (K <= 0) return HEAD_OK;
    cudaStream_t st = w->stream;
    const int32_t H = g->width, EntF = g->ent_inter, PairF = g->pair_inter;
    TURBO_HEAD_TRY(cudaMemcpyAsync(w->entities_idx.p, entities, (size_t)K * 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   st),
                   "copying GLiREL entities");
    const unsigned g_blocks = (unsigned)std::min<size_t>(((size_t)K * H + 255) / 256, 1024);
    gather_entity_words<<<g_blocks, 256, 0, st>>>(w->lstm.as<float>(), w->entities_idx.as<int32_t>(),
                                                  w->first_w.as<float>(), w->last_w.as<float>(), K, H);
    TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiREL entity gather");

    TURBO_HEAD_TRY(launch_gemm<true>(w->first_w.as<float>(), g->start_w0.as<float>(), g->start_b0.as<float>(),
                                     w->mid.as<float>(), K, g->start_inter, H, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL start MLP 0");
    TURBO_HEAD_TRY(launch_gemm<true>(w->mid.as<float>(), g->start_w1.as<float>(), g->start_b1.as<float>(),
                                     w->proj_s.as<float>(), K, H, g->start_inter, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL start MLP 1");
    TURBO_HEAD_TRY(launch_gemm<false>(w->proj_s.as<float>(), g->ent_first0_w.as<float>(), nullptr, w->ent_a.as<float>(),
                                      K, EntF, H, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL entity_first 0");

    TURBO_HEAD_TRY(launch_gemm<true>(w->last_w.as<float>(), g->end_w0.as<float>(), g->end_b0.as<float>(),
                                     w->mid.as<float>(), K, g->end_inter, H, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL end MLP 0");
    TURBO_HEAD_TRY(launch_gemm<true>(w->mid.as<float>(), g->end_w1.as<float>(), g->end_b1.as<float>(),
                                     w->proj_e.as<float>(), K, H, g->end_inter, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL end MLP 1");
    TURBO_HEAD_TRY(launch_gemm<false>(w->proj_e.as<float>(), g->ent_first1_w.as<float>(), nullptr, w->ent_b.as<float>(),
                                      K, EntF, H, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL entity_first 1");

    const unsigned h_blocks = (unsigned)std::min<size_t>(((size_t)K * EntF + 255) / 256, 1024);
    add_two_bias_relu<<<h_blocks, 256, 0, st>>>(w->ent_a.as<float>(), w->ent_b.as<float>(), g->ent_bias.as<float>(),
                                                w->ent_hid.as<float>(), K, EntF);
    TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiREL entity hidden ReLU");

    TURBO_HEAD_TRY(launch_gemm<false>(w->ent_hid.as<float>(), g->ent_last_w.as<float>(), g->ent_last_b.as<float>(),
                                      w->ent_rep.as<float>(), K, H, EntF, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL entity_last");
    TURBO_HEAD_TRY(launch_gemm<false>(w->ent_rep.as<float>(), g->pair_first0_w.as<float>(), nullptr,
                                      w->head_f.as<float>(), K, PairF, H, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL pair_first 0");
    TURBO_HEAD_TRY(launch_gemm<false>(w->ent_rep.as<float>(), g->pair_first1_w.as<float>(), nullptr,
                                      w->tail_f.as<float>(), K, PairF, H, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiREL pair_first 1");
    return HEAD_OK;
}

int turbo_cuda_glirel_pairs(const turbo_cuda_glirel *g, turbo_cuda_glirel_work **work,
                            const turbo_cuda_glirel_pairs_args *args, char *msg, size_t len) {
    using namespace turbo_span_heads;
    Scope scope(g->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    int rc = ensure_glirel_work(g, work, msg, len);
    if (rc != HEAD_OK) return rc;
    turbo_cuda_glirel_work *w = *work;
    rc = fit_glirel_pairs_work(g, w, args, msg, len);
    if (rc != HEAD_OK) return rc;

    const int32_t H = g->width, N = args->n_words, M = args->n_labels;
    const int32_t P = args->n_pairs, PairF = g->pair_inter;
    const size_t f = sizeof(float);
    cudaStream_t st = w->stream;
    uint32_t *bad_dev = w->flags.as<uint32_t>();
    if (!args->use_work_state) {
        TURBO_HEAD_TRY(cudaMemsetAsync(bad_dev, 0, sizeof(uint32_t), st), "clearing GLiREL flags");
        if (N > 0) {
            TURBO_HEAD_TRY(cudaMemcpyAsync(w->lstm.p, args->host_lstm, (size_t)N * H * f, cudaMemcpyHostToDevice, st),
                           "copying GLiREL LSTM in");
            TURBO_HEAD_TRY(launch_check_finite(w->lstm.as<float>(), (size_t)N * H, bad_dev, BAD_INPUT, st),
                           "checking GLiREL LSTM in");
        }
        if (M > 0) {
            TURBO_HEAD_TRY(cudaMemcpyAsync(w->types.p, args->host_types, (size_t)M * H * f, cudaMemcpyHostToDevice, st),
                           "copying GLiREL types in");
            TURBO_HEAD_TRY(launch_check_finite(w->types.as<float>(), (size_t)M * H, bad_dev, BAD_INPUT, st),
                           "checking GLiREL types in");
        }
    }

    rc = launch_glirel_entities(g, w, args->entities, args->n_entities, bad_dev, msg, len);
    if (rc != HEAD_OK) return rc;

    if (P > 0 && M > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->pairs_idx.p, args->pairs, (size_t)P * 2 * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st),
                       "copying GLiREL pairs");
        TURBO_HEAD_TRY(launch_gemm<false>(w->types.as<float>(), g->pair_fold_w.as<float>(), nullptr,
                                          w->folded_types.as<float>(), M, PairF, H, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiREL type fold");
        TURBO_HEAD_TRY(launch_gemm<false>(g->pair_last_b.as<float>(), w->types.as<float>(), nullptr,
                                          w->folded_bias.as<float>(), 1, M, H, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiREL type folded bias");
        TURBO_HEAD_TRY((launch_score_factored_pairs<true, false, false>(
                           w->head_f.as<float>(), w->tail_f.as<float>(), g->pair_bias.as<float>(),
                           w->pairs_idx.as<int32_t>(), P, w->folded_types.as<float>(), w->folded_bias.as<float>(), M,
                           PairF, w->logits.as<float>(), nullptr, bad_dev, BAD_SCORE, st)),
                       "launching GLiREL pair scorer");
        TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_logits, w->logits.p, (size_t)P * M * f, cudaMemcpyDeviceToHost, st),
                       "copying GLiREL logits");
    }

    uint32_t host_bad = 0;
    TURBO_HEAD_TRY(cudaMemcpyAsync(&host_bad, bad_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, st),
                   "copying GLiREL flags");
    TURBO_HEAD_TRY(cudaStreamSynchronize(st), "running GLiREL pair scorer");
    return host_bad != 0 ? HEAD_NOT_FINITE : HEAD_OK;
}

} /* extern "C" */
