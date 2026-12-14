/* SPDX-License-Identifier: Apache-2.0
 *
 * The GLiNER markerV0 and token-level head pipeline on an NVIDIA GPU
 * (turbo::device::gliner, #2924):
 *   - token_rep_layer.projection over [labels + words, E] -> [labels + words, D]
 *   - prompt_rep_layer MLP (or identity) over [labels, D]
 *   - bidirectional word LSTM over [words, D] -> [words, D]
 *   - markerV0: project_start / project_end MLPs + ReLU, factored out_project
 *     (Mlp or Linear) + fused tiled [spans, labels] scoring and sigmoid, with
 *     optional device-side threshold compaction.
 *   - token_level: proj_token / proj_label + 3D pair features + out_mlp +
 *     running-inside-minimum span reduction.
 */

#include "span_heads.cuh"

namespace {

using namespace turbo_span_heads;

struct CompactCandidate {
    int32_t span_idx;
    int32_t label;
    float logit;
    float score;
};

__global__ void build_token_features(const float *__restrict__ tok, const float *__restrict__ lbl,
                                     float *__restrict__ out, int32_t n_words, int32_t n_labels, int32_t D) {
    const size_t rows = (size_t)n_words * (size_t)n_labels;
    const size_t width = (size_t)3 * (size_t)D;
    const size_t total = rows * width;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t row = idx / width;
        const int32_t col = (int32_t)(idx % width);
        const size_t w = row / (size_t)n_labels;
        const size_t l = row % (size_t)n_labels;
        const float *t = tok + w * (size_t)(2 * D);
        const float *p = lbl + l * (size_t)(2 * D);
        float val;
        if (col < D) {
            val = t[col];
        } else if (col < 2 * D) {
            val = p[col - D];
        } else {
            const int32_t k = col - 2 * D;
            val = t[D + k] * p[D + k];
        }
        out[idx] = val;
    }
}

__global__ void reduce_token_spans(const float *__restrict__ tok_logits, const int32_t *__restrict__ pairs,
                                   int32_t num_spans, int32_t n_labels, float *__restrict__ out_logits,
                                   float *__restrict__ out_scores, uint32_t *__restrict__ bad_flag) {
    const size_t total = (size_t)num_spans * n_labels;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t s = (int32_t)(idx / (size_t)n_labels);
        const int32_t l = (int32_t)(idx % (size_t)n_labels);
        const int32_t start = pairs[(size_t)s * 2];
        const int32_t end = pairs[(size_t)s * 2 + 1];
        const float start_score = tok_logits[((size_t)start * n_labels + l) * 3];
        const float end_score = tok_logits[((size_t)end * n_labels + l) * 3 + 1];
        float inside = CUDART_INF_F;
        for (int32_t t = start; t <= end; t++) {
            const float v = tok_logits[((size_t)t * n_labels + l) * 3 + 2];
            if (!isfinite(v)) atomicOr(bad_flag, BAD_SCORE);
            inside = fminf(inside, v);
        }
        const float logit = fminf(fminf(start_score, end_score), inside);
        if (!isfinite(logit)) atomicOr(bad_flag, BAD_SCORE);
        out_logits[idx] = logit;
        out_scores[idx] = dev_sigmoid(logit);
    }
}

__global__ void compact_threshold_candidates(const float *__restrict__ logits, const float *__restrict__ scores,
                                             int32_t num_spans, int32_t n_labels, float threshold,
                                             CompactCandidate *__restrict__ out, uint32_t *__restrict__ count,
                                             uint32_t cap) {
    const size_t total = (size_t)num_spans * n_labels;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const float logit = logits[idx];
        const float score = scores[idx];
        const bool keep = isfinite(logit) && isfinite(score) &&
                          (score > threshold || (threshold == 0.5f && logit > 0.0f && score >= 0.5f));
        if (keep) {
            const uint32_t slot = atomicAdd(count, 1u);
            if (slot < cap) {
                out[slot] = CompactCandidate{(int32_t)(idx / (size_t)n_labels), (int32_t)(idx % (size_t)n_labels),
                                             logit, score};
            }
        }
    }
}

} // namespace

struct turbo_cuda_gliner_desc {
    const float *proj_w, *proj_b;
    const float *prompt_w0, *prompt_b0, *prompt_w1, *prompt_b1;
    const float *lstm_w, *lstm_u, *lstm_b;
    /* Marker mode weights */
    const float *start_w0, *start_b0, *start_w1, *start_b1;
    const float *end_w0, *end_b0, *end_w1, *end_b1;
    const float *first_start_w, *first_end_w, *first_b, *fold_w, *last_b;
    /* Token-level mode weights */
    const float *tok_proj_w, *tok_proj_b, *lbl_proj_w, *lbl_proj_b;
    const float *tok_mlp_w0, *tok_mlp_b0, *tok_mlp_w1, *tok_mlp_b1;
    int32_t ordinal, enc_hidden, hidden, prompt_inter, boundary_inter, span_inter;
    int32_t has_prompt_mlp, token_level, out_project_mlp;
};

struct turbo_cuda_gliner_run_args {
    const float *states;
    const int32_t *pairs;
    float *out_logits;
    float *out_scores;
    CompactCandidate *compact_out;
    uint32_t *compact_count;
    int32_t n_labels;
    int32_t n_words;
    int32_t num_spans;
    uint32_t compact_cap;
    float filter_threshold;
};

struct turbo_cuda_gliner {
    int ordinal;
    int32_t enc_hidden, hidden, prompt_inter, boundary_inter, span_inter;
    bool has_prompt_mlp, token_level, out_project_mlp;
    Buffer proj_w, proj_b;
    Buffer prompt_w0, prompt_b0, prompt_w1, prompt_b1;
    Buffer lstm_w, lstm_u, lstm_b;
    Buffer start_w0, start_b0, start_w1, start_b1;
    Buffer end_w0, end_b0, end_w1, end_b1;
    Buffer first_start_w, first_end_w, first_b, fold_w, last_b;
    Buffer tok_proj_w, tok_proj_b, lbl_proj_w, lbl_proj_b;
    Buffer tok_mlp_w0, tok_mlp_b0, tok_mlp_w1, tok_mlp_b1;
};

struct turbo_cuda_gliner_work {
    int ordinal = -1;
    cudaStream_t stream = nullptr;
    Buffer states, pairs, projected, prompts, mid, lstm_proj, lstm_large, words;
    Buffer starts, ends, start_f, end_f, folded_prompts, folded_bias;
    Buffer tok_feat, tok_mid, tok_logits3;
    Buffer logits, scores, compact, flags;
};

extern "C" {

int turbo_cuda_gliner_new(const turbo_cuda_gliner_desc *d, turbo_cuda_gliner **out, char *msg, size_t len) {
    Scope scope(d->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    auto *g = new turbo_cuda_gliner();
    g->ordinal = d->ordinal;
    g->enc_hidden = d->enc_hidden;
    g->hidden = d->hidden;
    g->prompt_inter = d->prompt_inter;
    g->boundary_inter = d->boundary_inter;
    g->span_inter = d->span_inter;
    g->has_prompt_mlp = d->has_prompt_mlp != 0;
    g->token_level = d->token_level != 0;
    g->out_project_mlp = d->out_project_mlp != 0;
    const size_t E = (size_t)d->enc_hidden, D = (size_t)d->hidden, H = D / 2;
    const size_t f = sizeof(float);
    cudaError_t e = upload_sync(g->proj_w, d->proj_w, D * E * f);
    if (e == cudaSuccess) e = upload_sync(g->proj_b, d->proj_b, D * f);
    if (e == cudaSuccess && g->has_prompt_mlp) {
        const size_t P = (size_t)d->prompt_inter;
        e = upload_sync(g->prompt_w0, d->prompt_w0, P * D * f);
        if (e == cudaSuccess) e = upload_sync(g->prompt_b0, d->prompt_b0, P * f);
        if (e == cudaSuccess) e = upload_sync(g->prompt_w1, d->prompt_w1, D * P * f);
        if (e == cudaSuccess) e = upload_sync(g->prompt_b1, d->prompt_b1, D * f);
    }
    if (e == cudaSuccess) e = upload_sync(g->lstm_w, d->lstm_w, 8 * H * D * f);
    if (e == cudaSuccess) e = upload_sync(g->lstm_u, d->lstm_u, 8 * H * H * f);
    if (e == cudaSuccess) e = upload_sync(g->lstm_b, d->lstm_b, 8 * H * f);
    if (e == cudaSuccess && !g->token_level) {
        const size_t B = (size_t)d->boundary_inter, S = (size_t)d->span_inter;
        e = upload_sync(g->start_w0, d->start_w0, B * D * f);
        if (e == cudaSuccess) e = upload_sync(g->start_b0, d->start_b0, B * f);
        if (e == cudaSuccess) e = upload_sync(g->start_w1, d->start_w1, D * B * f);
        if (e == cudaSuccess) e = upload_sync(g->start_b1, d->start_b1, D * f);
        if (e == cudaSuccess) e = upload_sync(g->end_w0, d->end_w0, B * D * f);
        if (e == cudaSuccess) e = upload_sync(g->end_b0, d->end_b0, B * f);
        if (e == cudaSuccess) e = upload_sync(g->end_w1, d->end_w1, D * B * f);
        if (e == cudaSuccess) e = upload_sync(g->end_b1, d->end_b1, D * f);
        if (e == cudaSuccess) e = upload_sync(g->first_start_w, d->first_start_w, S * D * f);
        if (e == cudaSuccess) e = upload_sync(g->first_end_w, d->first_end_w, S * D * f);
        if (e == cudaSuccess) e = upload_sync(g->first_b, d->first_b, S * f);
        if (g->out_project_mlp) {
            if (e == cudaSuccess) e = upload_sync(g->fold_w, d->fold_w, S * D * f);
            if (e == cudaSuccess) e = upload_sync(g->last_b, d->last_b, D * f);
        }
    } else if (e == cudaSuccess && g->token_level) {
        e = upload_sync(g->tok_proj_w, d->tok_proj_w, 2 * D * D * f);
        if (e == cudaSuccess) e = upload_sync(g->tok_proj_b, d->tok_proj_b, 2 * D * f);
        if (e == cudaSuccess) e = upload_sync(g->lbl_proj_w, d->lbl_proj_w, 2 * D * D * f);
        if (e == cudaSuccess) e = upload_sync(g->lbl_proj_b, d->lbl_proj_b, 2 * D * f);
        if (e == cudaSuccess) e = upload_sync(g->tok_mlp_w0, d->tok_mlp_w0, 4 * D * 3 * D * f);
        if (e == cudaSuccess) e = upload_sync(g->tok_mlp_b0, d->tok_mlp_b0, 4 * D * f);
        if (e == cudaSuccess) e = upload_sync(g->tok_mlp_w1, d->tok_mlp_w1, 3 * 4 * D * f);
        if (e == cudaSuccess) e = upload_sync(g->tok_mlp_b1, d->tok_mlp_b1, 3 * f);
    }
    if (e != cudaSuccess) {
        delete g;
        return failed(e, "copying GLiNER head weights to the device", msg, len);
    }
    *out = g;
    return HEAD_OK;
}

void turbo_cuda_gliner_free(turbo_cuda_gliner *g) {
    if (!g) return;
    Scope scope(g->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    delete g;
}

void turbo_cuda_gliner_work_free(turbo_cuda_gliner_work *w) {
    if (!w) return;
    Scope scope(w->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    if (w->stream) cudaStreamDestroy(w->stream);
    delete w;
}

static int ensure_gliner_work_and_fit(const turbo_cuda_gliner *g, turbo_cuda_gliner_work **work,
                                      const turbo_cuda_gliner_run_args *args, bool do_compact, char *msg, size_t len) {
    const int32_t L = args->n_labels, N = args->n_words, S = args->num_spans;
    if (L < 0 || N < 0 || S < 0) return invalid_dim("GLiNER negative input dimension", msg, len);
    const int64_t total_rows64 = (int64_t)L + (int64_t)N;
    if (total_rows64 > INT32_MAX || (int64_t)N * (int64_t)L > INT32_MAX || (int64_t)S * (int64_t)L > INT32_MAX) {
        return invalid_dim("GLiNER dimension sum or product exceeds i32", msg, len);
    }
    turbo_cuda_gliner_work *w = *work;
    if (w && w->ordinal != g->ordinal) {
        turbo_cuda_gliner_work_free(w);
        w = *work = nullptr;
        TURBO_HEAD_TRY(cudaSetDevice(g->ordinal), "cudaSetDevice");
    }
    if (!w) {
        w = new turbo_cuda_gliner_work();
        w->ordinal = g->ordinal;
        cudaError_t e;
        {
            std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
            e = cudaStreamCreateWithFlags(&w->stream, cudaStreamNonBlocking);
        }
        if (e != cudaSuccess) {
            delete w;
            return failed(e, "cudaStreamCreateWithFlags", msg, len);
        }
        *work = w;
    }

    const int32_t E = g->enc_hidden, D = g->hidden, H = D / 2, total_rows = (int32_t)total_rows64;
    const size_t f = sizeof(float);
    const size_t mid_rows = (size_t)std::max(L, N);
    const size_t mid_cols = (size_t)std::max(g->prompt_inter, g->boundary_inter);

    TURBO_HEAD_TRY(fit_elems(w->states, (size_t)total_rows * E, f), "allocating GLiNER states");
    TURBO_HEAD_TRY(fit_elems(w->pairs, (size_t)S * 2, sizeof(int32_t)), "allocating GLiNER pairs");
    TURBO_HEAD_TRY(fit_elems(w->projected, (size_t)total_rows * D, f), "allocating GLiNER projected");
    TURBO_HEAD_TRY(fit_elems(w->prompts, (size_t)L * D, f), "allocating GLiNER prompts");
    TURBO_HEAD_TRY(fit_elems(w->mid, mid_rows, std::max<size_t>(mid_cols, 1) * f), "allocating GLiNER mid");
    TURBO_HEAD_TRY(fit_elems(w->lstm_proj, (size_t)N * 8 * H, f), "allocating GLiNER LSTM proj");
    TURBO_HEAD_TRY(fit_elems(w->lstm_large, (size_t)6 * H, f), "allocating GLiNER LSTM state");
    TURBO_HEAD_TRY(fit_elems(w->words, (size_t)N * D, f), "allocating GLiNER words");
    TURBO_HEAD_TRY(fit_elems(w->logits, (size_t)S * L, f), "allocating GLiNER logits");
    TURBO_HEAD_TRY(fit_elems(w->scores, (size_t)S * L, f), "allocating GLiNER scores");
    TURBO_HEAD_TRY(fit_outside_capture(w->flags, 2 * sizeof(uint32_t)), "allocating GLiNER flags");

    if (!g->token_level) {
        const size_t F_s = (size_t)g->span_inter;
        TURBO_HEAD_TRY(fit_elems(w->starts, (size_t)N * D, f), "allocating GLiNER starts");
        TURBO_HEAD_TRY(fit_elems(w->ends, (size_t)N * D, f), "allocating GLiNER ends");
        TURBO_HEAD_TRY(fit_elems(w->start_f, (size_t)N * F_s, f), "allocating GLiNER start_f");
        TURBO_HEAD_TRY(fit_elems(w->end_f, (size_t)N * F_s, f), "allocating GLiNER end_f");
        if (g->out_project_mlp) {
            TURBO_HEAD_TRY(fit_elems(w->folded_prompts, (size_t)L * F_s, f), "allocating GLiNER folded_prompts");
            TURBO_HEAD_TRY(fit_elems(w->folded_bias, (size_t)L, f), "allocating GLiNER folded_bias");
        }
    } else {
        const size_t NL = (size_t)N * L;
        TURBO_HEAD_TRY(fit_elems(w->starts, (size_t)N * 2 * D, f), "allocating GLiNER tok_proj");
        TURBO_HEAD_TRY(fit_elems(w->ends, (size_t)L * 2 * D, f), "allocating GLiNER lbl_proj");
        TURBO_HEAD_TRY(fit_elems(w->tok_feat, NL, (size_t)3 * D * f), "allocating GLiNER tok_feat");
        TURBO_HEAD_TRY(fit_elems(w->tok_mid, NL, (size_t)4 * D * f), "allocating GLiNER tok_mid");
        TURBO_HEAD_TRY(fit_elems(w->tok_logits3, NL, 3 * f), "allocating GLiNER tok_logits3");
    }
    if (do_compact) {
        TURBO_HEAD_TRY(fit_elems(w->compact, (size_t)args->compact_cap, sizeof(CompactCandidate)),
                       "allocating GLiNER compact candidates");
    }
    return HEAD_OK;
}

static int run_gliner_marker_spans(const turbo_cuda_gliner *g, turbo_cuda_gliner_work *w, const float *prompts_dev,
                                   int32_t L, int32_t N, int32_t S, uint32_t *bad_dev, char *msg, size_t len) {
    cudaStream_t st = w->stream;
    const int32_t D = g->hidden;
    if (N > 0) {
        const int32_t B = g->boundary_inter;
        TURBO_HEAD_TRY(launch_gemm<true>(w->words.as<float>(), g->start_w0.as<float>(), g->start_b0.as<float>(),
                                         w->mid.as<float>(), N, B, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER start MLP 0");
        TURBO_HEAD_TRY(launch_gemm<true>(w->mid.as<float>(), g->start_w1.as<float>(), g->start_b1.as<float>(),
                                         w->starts.as<float>(), N, D, B, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER start MLP 1");
        TURBO_HEAD_TRY(launch_gemm<true>(w->words.as<float>(), g->end_w0.as<float>(), g->end_b0.as<float>(),
                                         w->mid.as<float>(), N, B, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER end MLP 0");
        TURBO_HEAD_TRY(launch_gemm<true>(w->mid.as<float>(), g->end_w1.as<float>(), g->end_b1.as<float>(),
                                         w->ends.as<float>(), N, D, B, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER end MLP 1");

        const int32_t F_s = g->span_inter;
        TURBO_HEAD_TRY(launch_gemm<false>(w->starts.as<float>(), g->first_start_w.as<float>(), nullptr,
                                          w->start_f.as<float>(), N, F_s, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER first_start");
        TURBO_HEAD_TRY(launch_gemm<false>(w->ends.as<float>(), g->first_end_w.as<float>(), nullptr,
                                          w->end_f.as<float>(), N, F_s, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER first_end");
    }
    if (S > 0 && L > 0) {
        if (g->out_project_mlp) {
            const int32_t F_s = g->span_inter;
            TURBO_HEAD_TRY(launch_gemm<false>(prompts_dev, g->fold_w.as<float>(), nullptr, w->folded_prompts.as<float>(),
                                              L, F_s, D, bad_dev, BAD_ACTIVATION, st),
                           "launching GLiNER prompt fold");
            TURBO_HEAD_TRY(launch_gemm<false>(g->last_b.as<float>(), prompts_dev, nullptr, w->folded_bias.as<float>(),
                                              1, L, D, bad_dev, BAD_ACTIVATION, st),
                           "launching GLiNER folded bias");
            TURBO_HEAD_TRY((launch_score_factored_pairs<true, true, false>(
                               w->start_f.as<float>(), w->end_f.as<float>(), g->first_b.as<float>(),
                               w->pairs.as<int32_t>(), S, w->folded_prompts.as<float>(), w->folded_bias.as<float>(), L,
                               F_s, w->logits.as<float>(), w->scores.as<float>(), bad_dev, BAD_SCORE, st)),
                           "launching GLiNER factored MLP span scorer");
        } else {
            TURBO_HEAD_TRY((launch_score_factored_pairs<false, true, false>(
                               w->start_f.as<float>(), w->end_f.as<float>(), g->first_b.as<float>(),
                               w->pairs.as<int32_t>(), S, prompts_dev, nullptr, L, D, w->logits.as<float>(),
                               w->scores.as<float>(), bad_dev, BAD_SCORE, st)),
                           "launching GLiNER factored linear span scorer");
        }
    }
    return HEAD_OK;
}

static int run_gliner_token_spans(const turbo_cuda_gliner *g, turbo_cuda_gliner_work *w, const float *prompts_dev,
                                  int32_t L, int32_t N, int32_t S, uint32_t *bad_dev, char *msg, size_t len) {
    if (N <= 0 || L <= 0) return HEAD_OK;
    const int64_t nl64 = (int64_t)N * (int64_t)L;
    if (nl64 > INT32_MAX) return invalid_dim("GLiNER words * labels exceeds i32", msg, len);
    cudaStream_t st = w->stream;
    const int32_t D = g->hidden, NL = (int32_t)nl64;
    TURBO_HEAD_TRY(launch_gemm<false>(w->words.as<float>(), g->tok_proj_w.as<float>(), g->tok_proj_b.as<float>(),
                                      w->starts.as<float>(), N, 2 * D, D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER proj_token");
    TURBO_HEAD_TRY(launch_gemm<false>(prompts_dev, g->lbl_proj_w.as<float>(), g->lbl_proj_b.as<float>(),
                                      w->ends.as<float>(), L, 2 * D, D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER proj_label");
    const unsigned feat_blocks = (unsigned)std::min<size_t>(((size_t)NL * 3 * D + 255) / 256, 1024);
    build_token_features<<<feat_blocks, 256, 0, st>>>(w->starts.as<float>(), w->ends.as<float>(), w->tok_feat.as<float>(),
                                                      N, L, D);
    TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER token features");
    TURBO_HEAD_TRY(launch_gemm<true>(w->tok_feat.as<float>(), g->tok_mlp_w0.as<float>(), g->tok_mlp_b0.as<float>(),
                                     w->tok_mid.as<float>(), NL, 4 * D, 3 * D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER token out_mlp 0");
    TURBO_HEAD_TRY(launch_gemm<false>(w->tok_mid.as<float>(), g->tok_mlp_w1.as<float>(), g->tok_mlp_b1.as<float>(),
                                      w->tok_logits3.as<float>(), NL, 3, 4 * D, bad_dev, BAD_SCORE, st),
                   "launching GLiNER token out_mlp 1");
    if (S > 0) {
        const unsigned red_blocks = (unsigned)std::min<size_t>(((size_t)S * L + 255) / 256, 1024);
        reduce_token_spans<<<red_blocks, 256, 0, st>>>(w->tok_logits3.as<float>(), w->pairs.as<int32_t>(), S, L,
                                                       w->logits.as<float>(), w->scores.as<float>(), bad_dev);
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER token span reduction");
    }
    return HEAD_OK;
}

static int finish_gliner_outputs(turbo_cuda_gliner_work *w, const turbo_cuda_gliner_run_args *args, bool do_compact,
                                 char *msg, size_t len) {
    cudaStream_t st = w->stream;
    const int32_t S = args->num_spans, L = args->n_labels;
    uint32_t *count_dev = w->flags.as<uint32_t>() + 1;
    uint32_t host_flags[2] = {0, 0};
    if (do_compact) {
        if (S > 0 && L > 0) {
            const unsigned c_blocks = (unsigned)std::min<size_t>(((size_t)S * L + 255) / 256, 1024);
            compact_threshold_candidates<<<c_blocks, 256, 0, st>>>(w->logits.as<float>(), w->scores.as<float>(), S, L,
                                                                   args->filter_threshold,
                                                                   w->compact.as<CompactCandidate>(), count_dev,
                                                                   args->compact_cap);
            TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER candidate compaction");
        }
        TURBO_HEAD_TRY(cudaMemcpyAsync(host_flags, w->flags.p, sizeof(host_flags), cudaMemcpyDeviceToHost, st),
                       "copying GLiNER flags");
        TURBO_HEAD_TRY(cudaStreamSynchronize(st), "synchronizing GLiNER candidate count");
        if (host_flags[0] != 0) return HEAD_NOT_FINITE;
        const uint32_t kept = std::min<uint32_t>(host_flags[1], args->compact_cap);
        *args->compact_count = host_flags[1];
        if (kept > 0) {
            TURBO_HEAD_TRY(cudaMemcpyAsync(args->compact_out, w->compact.p, (size_t)kept * sizeof(CompactCandidate),
                                           cudaMemcpyDeviceToHost, st),
                           "copying GLiNER compact candidates");
            TURBO_HEAD_TRY(cudaStreamSynchronize(st), "synchronizing GLiNER compact copy");
        }
        return HEAD_OK;
    }

    const size_t out_bytes = (size_t)S * L * sizeof(float);
    if (out_bytes > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_logits, w->logits.p, out_bytes, cudaMemcpyDeviceToHost, st),
                       "copying GLiNER logits");
        TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_scores, w->scores.p, out_bytes, cudaMemcpyDeviceToHost, st),
                       "copying GLiNER scores");
    }
    TURBO_HEAD_TRY(cudaMemcpyAsync(host_flags, w->flags.p, sizeof(host_flags), cudaMemcpyDeviceToHost, st),
                   "copying GLiNER flags");
    TURBO_HEAD_TRY(cudaStreamSynchronize(st), "running GLiNER head");
    return host_flags[0] != 0 ? HEAD_NOT_FINITE : HEAD_OK;
}

int turbo_cuda_gliner_run(const turbo_cuda_gliner *g, turbo_cuda_gliner_work **work,
                          const turbo_cuda_gliner_run_args *args, char *msg, size_t len) {
    Scope scope(g->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    const bool do_compact = args->filter_threshold >= 0.0f && args->compact_out != nullptr;
    int rc = ensure_gliner_work_and_fit(g, work, args, do_compact, msg, len);
    if (rc != HEAD_OK) return rc;
    turbo_cuda_gliner_work *w = *work;

    const int32_t E = g->enc_hidden, D = g->hidden, H = D / 2;
    const int32_t L = args->n_labels, N = args->n_words, S = args->num_spans;
    const int32_t total_rows = (int32_t)((int64_t)L + (int64_t)N);
    cudaStream_t st = w->stream;
    uint32_t *bad_dev = w->flags.as<uint32_t>();
    TURBO_HEAD_TRY(cudaMemsetAsync(w->flags.p, 0, 2 * sizeof(uint32_t), st), "clearing GLiNER flags");
    if (total_rows > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->states.p, args->states, (size_t)total_rows * E * sizeof(float),
                                       cudaMemcpyHostToDevice, st),
                       "copying GLiNER states");
        TURBO_HEAD_TRY(launch_check_finite(w->states.as<float>(), (size_t)total_rows * E, bad_dev, BAD_INPUT, st),
                       "checking GLiNER states");
    }
    if (S > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->pairs.p, args->pairs, (size_t)S * 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                                       st),
                       "copying GLiNER pairs");
    }

    TURBO_HEAD_TRY(launch_gemm<false>(w->states.as<float>(), g->proj_w.as<float>(), g->proj_b.as<float>(),
                                      w->projected.as<float>(), total_rows, D, E, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER projection");
    const float *prompts_dev = w->projected.as<float>();
    if (g->has_prompt_mlp && L > 0) {
        TURBO_HEAD_TRY(launch_gemm<true>(w->projected.as<float>(), g->prompt_w0.as<float>(), g->prompt_b0.as<float>(),
                                         w->mid.as<float>(), L, g->prompt_inter, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER prompt MLP 0");
        TURBO_HEAD_TRY(launch_gemm<false>(w->mid.as<float>(), g->prompt_w1.as<float>(), g->prompt_b1.as<float>(),
                                          w->prompts.as<float>(), L, D, g->prompt_inter, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER prompt MLP 1");
        prompts_dev = w->prompts.as<float>();
    }
    if (N > 0) {
        const float *word_in = w->projected.as<float>() + (size_t)L * D;
        TURBO_HEAD_TRY(launch_bilstm_seq(word_in, g->lstm_w.as<float>(), g->lstm_u.as<float>(), g->lstm_b.as<float>(),
                                         w->lstm_proj.as<float>(), w->lstm_large.as<float>(), w->words.as<float>(), N,
                                         H, bad_dev, BAD_RECURRENT, st),
                       "launching GLiNER BiLSTM");
    }
    rc = g->token_level ? run_gliner_token_spans(g, w, prompts_dev, L, N, S, bad_dev, msg, len)
                        : run_gliner_marker_spans(g, w, prompts_dev, L, N, S, bad_dev, msg, len);
    if (rc != HEAD_OK) return rc;
    return finish_gliner_outputs(w, args, do_compact, msg, len);
}

} /* extern "C" */
