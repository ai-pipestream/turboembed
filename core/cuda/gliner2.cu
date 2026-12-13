/* SPDX-License-Identifier: Apache-2.0
 *
 * The GLiNER2 count_lstm_v2 and factored SpanMarkerV0 head pipeline on an
 * NVIDIA GPU (turbo::device::gliner2, #2924).
 */

#include <vector>

#include "gliner2_kernels.cuh"

using namespace turbo_span_heads;
using namespace turbo_gliner2_kernels;

struct turbo_cuda_gliner2_layer_desc {
    const float *in_proj_w, *in_proj_b, *out_proj_w, *out_proj_b;
    const float *linear1_w, *linear1_b, *linear2_w, *linear2_b;
    const float *norm1_w, *norm1_b, *norm2_w, *norm2_b;
};

struct turbo_cuda_gliner2_desc {
    const float *count_w0, *count_b0, *count_w1, *count_b1;
    const float *pos_gi, *gru_hh_w, *gru_hh_b, *tr_in_w, *tr_in_b;
    turbo_cuda_gliner2_layer_desc layers[2];
    const float *out_w0, *out_b0, *out_w1, *out_b1, *out_w2, *out_b2;
    const float *start_w0, *start_b0, *start_w1, *start_b1;
    const float *end_w0, *end_b0, *end_w1, *end_b1;
    const float *first_start_w, *first_end_w, *first_bias, *fold_w, *last_b;
    int32_t ordinal, width, max_width, count_inter, count_classes, max_pos;
    int32_t tr_width, tr_ffn, out_inter0, out_inter1, start_inter, end_inter, span_inter;
};

struct turbo_cuda_gliner2_run_args {
    const float *words, *p_rows, *field_rows;
    const int32_t *task_field_counts, *task_instance_caps;
    int32_t *out_counts, *out_instances;
    float *out_logits;
    int32_t n_words, n_tasks, total_fields, logits_cap_floats;
};

struct Gliner2LayerBuf {
    Buffer in_proj_w, in_proj_b, out_proj_w, out_proj_b;
    Buffer linear1_w, linear1_b, linear2_w, linear2_b;
    Buffer norm1_w, norm1_b, norm2_w, norm2_b;
};

struct turbo_cuda_gliner2 {
    int ordinal;
    int32_t width, max_width, count_inter, count_classes, max_pos;
    int32_t tr_width, tr_ffn, out_inter0, out_inter1, start_inter, end_inter, span_inter;
    Buffer count_w0, count_b0, count_w1, count_b1;
    Buffer pos_gi, gru_hh_w, gru_hh_b, tr_in_w, tr_in_b;
    Gliner2LayerBuf layers[2];
    Buffer out_w0, out_b0, out_w1, out_b1, out_w2, out_b2;
    Buffer start_w0, start_b0, start_w1, start_b1;
    Buffer end_w0, end_b0, end_w1, end_b1;
    Buffer first_start_w, first_end_w, first_bias, fold_w, last_b;
};

struct turbo_cuda_gliner2_work {
    int ordinal = -1;
    cudaStream_t stream = nullptr;
    Buffer words, p_rows, field_rows, count_mid, count_logits, counts_dev;
    Buffer word_mid, proj_s, proj_e, start_f, end_f, span_pairs;
    Buffer jobs_dev, inst_spans_dev, step_y, x_tr, qkv, ctx, tr_tmp, ffn_mid;
    Buffer cats, out_mid0, out_mid1, queries, folded_queries, folded_bias, logits, flags;
    std::vector<FieldJob> host_jobs;
    std::vector<InstanceSpan> host_spans;
};

static int launch_gliner2_words_and_counts(const turbo_cuda_gliner2 *g, turbo_cuda_gliner2_work *w,
                                           const turbo_cuda_gliner2_run_args *args, int32_t num_spans, char *msg,
                                           size_t len) {
    const int32_t D = g->width, W = g->max_width, SpanF = g->span_inter;
    const int32_t N = args->n_words, T = args->n_tasks, F_tot = args->total_fields;
    const size_t f = sizeof(float);
    cudaStream_t st = w->stream;
    uint32_t *bad_dev = w->flags.as<uint32_t>();

    TURBO_HEAD_TRY(cudaMemsetAsync(bad_dev, 0, sizeof(uint32_t), st), "clearing GLiNER2 flags");
    if (N > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->words.p, args->words, (size_t)N * D * f, cudaMemcpyHostToDevice, st),
                       "copying GLiNER2 words");
        TURBO_HEAD_TRY(launch_check_finite(w->words.as<float>(), (size_t)N * D, bad_dev, BAD_INPUT, st),
                       "checking GLiNER2 words");
    }
    if (T > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->p_rows.p, args->p_rows, (size_t)T * D * f, cudaMemcpyHostToDevice, st),
                       "copying GLiNER2 p_rows");
        TURBO_HEAD_TRY(launch_check_finite(w->p_rows.as<float>(), (size_t)T * D, bad_dev, BAD_INPUT, st),
                       "checking GLiNER2 p_rows");
    }
    if (F_tot > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(w->field_rows.p, args->field_rows, (size_t)F_tot * D * f, cudaMemcpyHostToDevice,
                                       st),
                       "copying GLiNER2 field_rows");
        TURBO_HEAD_TRY(launch_check_finite(w->field_rows.as<float>(), (size_t)F_tot * D, bad_dev, BAD_INPUT, st),
                       "checking GLiNER2 field_rows");
    }
    if (T > 0) {
        TURBO_HEAD_TRY(launch_gemm<true>(w->p_rows.as<float>(), g->count_w0.as<float>(), g->count_b0.as<float>(),
                                         w->count_mid.as<float>(), T, g->count_inter, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 count_pred 0");
        TURBO_HEAD_TRY(launch_gemm<false>(w->count_mid.as<float>(), g->count_w1.as<float>(), g->count_b1.as<float>(),
                                          w->count_logits.as<float>(), T, g->count_classes, g->count_inter, bad_dev,
                                          BAD_ACTIVATION, st),
                       "launching GLiNER2 count_pred 1");
        argmax_counts_kernel<<<(unsigned)(((size_t)T + 255) / 256), 256, 0, st>>>(w->count_logits.as<float>(), T,
                                                                                  g->count_classes, g->max_pos,
                                                                                  w->counts_dev.as<int32_t>());
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 count argmax");
    }
    if (N > 0) {
        TURBO_HEAD_TRY(launch_gemm<true>(w->words.as<float>(), g->start_w0.as<float>(), g->start_b0.as<float>(),
                                         w->word_mid.as<float>(), N, g->start_inter, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 start MLP 0");
        TURBO_HEAD_TRY(launch_gemm<true>(w->word_mid.as<float>(), g->start_w1.as<float>(), g->start_b1.as<float>(),
                                         w->proj_s.as<float>(), N, D, g->start_inter, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 start MLP 1");
        TURBO_HEAD_TRY(launch_gemm<false>(w->proj_s.as<float>(), g->first_start_w.as<float>(), nullptr,
                                          w->start_f.as<float>(), N, SpanF, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 first_start");
        TURBO_HEAD_TRY(launch_gemm<true>(w->words.as<float>(), g->end_w0.as<float>(), g->end_b0.as<float>(),
                                         w->word_mid.as<float>(), N, g->end_inter, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 end MLP 0");
        TURBO_HEAD_TRY(launch_gemm<true>(w->word_mid.as<float>(), g->end_w1.as<float>(), g->end_b1.as<float>(),
                                         w->proj_e.as<float>(), N, D, g->end_inter, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 end MLP 1");
        TURBO_HEAD_TRY(launch_gemm<false>(w->proj_e.as<float>(), g->first_end_w.as<float>(), nullptr,
                                          w->end_f.as<float>(), N, SpanF, D, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 first_end");
        const unsigned sp_blocks = (unsigned)std::min<size_t>(((size_t)num_spans + 255) / 256, 1024);
        build_gliner2_span_pairs<<<sp_blocks, 256, 0, st>>>(w->span_pairs.as<int32_t>(), N, W);
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 span pair index build");
    }
    return HEAD_OK;
}

static int launch_gliner2_queries_and_scores(const turbo_cuda_gliner2 *g, turbo_cuda_gliner2_work *w, int32_t Q,
                                             int32_t num_spans, char *msg, size_t len) {
    const int32_t D = g->width, M_tr = g->tr_width, F_tr = g->tr_ffn, SpanF = g->span_inter;
    const int32_t num_jobs = (int32_t)w->host_jobs.size(), num_inst = (int32_t)w->host_spans.size();
    const size_t f = sizeof(float);
    cudaStream_t st = w->stream;
    uint32_t *bad_dev = w->flags.as<uint32_t>();

    TURBO_HEAD_TRY(fit_elems(w->jobs_dev, (size_t)num_jobs, sizeof(FieldJob)), "allocating GLiNER2 jobs");
    TURBO_HEAD_TRY(fit_elems(w->inst_spans_dev, (size_t)num_inst, sizeof(InstanceSpan)),
                   "allocating GLiNER2 instance spans");
    TURBO_HEAD_TRY(fit_elems(w->step_y, (size_t)Q * D, f), "allocating GLiNER2 step_y");
    TURBO_HEAD_TRY(fit_elems(w->x_tr, (size_t)Q * M_tr, f), "allocating GLiNER2 x_tr");
    TURBO_HEAD_TRY(fit_elems(w->qkv, (size_t)Q * 3 * M_tr, f), "allocating GLiNER2 qkv");
    TURBO_HEAD_TRY(fit_elems(w->ctx, (size_t)Q * M_tr, f), "allocating GLiNER2 ctx");
    TURBO_HEAD_TRY(fit_elems(w->tr_tmp, (size_t)Q * M_tr, f), "allocating GLiNER2 tr_tmp");
    TURBO_HEAD_TRY(fit_elems(w->ffn_mid, (size_t)Q * F_tr, f), "allocating GLiNER2 ffn_mid");
    TURBO_HEAD_TRY(fit_elems(w->cats, (size_t)Q * ((size_t)M_tr + D), f), "allocating GLiNER2 cats");
    TURBO_HEAD_TRY(fit_elems(w->out_mid0, (size_t)Q * g->out_inter0, f), "allocating GLiNER2 out_mid0");
    TURBO_HEAD_TRY(fit_elems(w->out_mid1, (size_t)Q * g->out_inter1, f), "allocating GLiNER2 out_mid1");
    TURBO_HEAD_TRY(fit_elems(w->queries, (size_t)Q * D, f), "allocating GLiNER2 queries");
    TURBO_HEAD_TRY(fit_elems(w->folded_queries, (size_t)Q * SpanF, f), "allocating GLiNER2 folded_queries");
    TURBO_HEAD_TRY(fit_elems(w->folded_bias, (size_t)Q, f), "allocating GLiNER2 folded_bias");
    TURBO_HEAD_TRY(fit_elems(w->logits, (size_t)Q * num_spans, f), "allocating GLiNER2 logits");

    TURBO_HEAD_TRY(cudaMemcpyAsync(w->jobs_dev.p, w->host_jobs.data(), (size_t)num_jobs * sizeof(FieldJob),
                                   cudaMemcpyHostToDevice, st),
                   "copying GLiNER2 jobs");
    TURBO_HEAD_TRY(cudaMemcpyAsync(w->inst_spans_dev.p, w->host_spans.data(), (size_t)num_inst * sizeof(InstanceSpan),
                                   cudaMemcpyHostToDevice, st),
                   "copying GLiNER2 instance spans");

    gru_fields_kernel<<<(unsigned)num_jobs, 256, (size_t)2 * D * f, st>>>(
        w->jobs_dev.as<FieldJob>(), w->field_rows.as<float>(), g->pos_gi.as<float>(), g->gru_hh_w.as<float>(),
        g->gru_hh_b.as<float>(), w->step_y.as<float>(), D, bad_dev);
    TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 count GRU");

    TURBO_HEAD_TRY(launch_gemm<false>(w->step_y.as<float>(), g->tr_in_w.as<float>(), g->tr_in_b.as<float>(),
                                      w->x_tr.as<float>(), Q, M_tr, D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER2 in_projector");
    const unsigned ln_blocks = (unsigned)std::min<int32_t>(Q, 65535);
    const unsigned inst_gy = (unsigned)std::min<int32_t>(num_inst, 65535);
    for (int l = 0; l < 2; l++) {
        const auto &ly = g->layers[l];
        TURBO_HEAD_TRY(launch_gemm<false>(w->x_tr.as<float>(), ly.in_proj_w.as<float>(), ly.in_proj_b.as<float>(),
                                          w->qkv.as<float>(), Q, 3 * M_tr, M_tr, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 self_attn in_proj");
        instance_mha_kernel<<<dim3(ATTENTION_HEADS, inst_gy), 32, 0, st>>>(
            w->qkv.as<float>(), w->inst_spans_dev.as<InstanceSpan>(), num_inst, w->ctx.as<float>(), M_tr);
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 self_attn");
        TURBO_HEAD_TRY(launch_gemm<false>(w->ctx.as<float>(), ly.out_proj_w.as<float>(), ly.out_proj_b.as<float>(),
                                          w->tr_tmp.as<float>(), Q, M_tr, M_tr, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 self_attn out_proj");
        residual_layernorm_f64<<<ln_blocks, 128, 0, st>>>(w->x_tr.as<float>(), w->tr_tmp.as<float>(),
                                                          ly.norm1_w.as<float>(), ly.norm1_b.as<float>(), Q, M_tr,
                                                          bad_dev);
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 norm1");
        TURBO_HEAD_TRY(launch_gemm<true>(w->x_tr.as<float>(), ly.linear1_w.as<float>(), ly.linear1_b.as<float>(),
                                         w->ffn_mid.as<float>(), Q, F_tr, M_tr, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 linear1");
        TURBO_HEAD_TRY(launch_gemm<false>(w->ffn_mid.as<float>(), ly.linear2_w.as<float>(), ly.linear2_b.as<float>(),
                                          w->tr_tmp.as<float>(), Q, M_tr, F_tr, bad_dev, BAD_ACTIVATION, st),
                       "launching GLiNER2 linear2");
        residual_layernorm_f64<<<ln_blocks, 128, 0, st>>>(w->x_tr.as<float>(), w->tr_tmp.as<float>(),
                                                          ly.norm2_w.as<float>(), ly.norm2_b.as<float>(), Q, M_tr,
                                                          bad_dev);
        TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 norm2");
    }

    const unsigned cat_blocks = (unsigned)std::min<size_t>(((size_t)Q * (M_tr + D) + 255) / 256, 1024);
    concat_two_rows<<<cat_blocks, 256, 0, st>>>(w->x_tr.as<float>(), M_tr, w->step_y.as<float>(), D,
                                                w->cats.as<float>(), Q);
    TURBO_HEAD_TRY(cudaGetLastError(), "launching GLiNER2 query concat");
    TURBO_HEAD_TRY(launch_gemm<true>(w->cats.as<float>(), g->out_w0.as<float>(), g->out_b0.as<float>(),
                                     w->out_mid0.as<float>(), Q, g->out_inter0, M_tr + D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER2 out_projector 0");
    TURBO_HEAD_TRY(launch_gemm<true>(w->out_mid0.as<float>(), g->out_w1.as<float>(), g->out_b1.as<float>(),
                                     w->out_mid1.as<float>(), Q, g->out_inter1, g->out_inter0, bad_dev, BAD_ACTIVATION,
                                     st),
                   "launching GLiNER2 out_projector 1");
    TURBO_HEAD_TRY(launch_gemm<false>(w->out_mid1.as<float>(), g->out_w2.as<float>(), g->out_b2.as<float>(),
                                      w->queries.as<float>(), Q, D, g->out_inter1, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER2 out_projector 2");
    TURBO_HEAD_TRY(launch_gemm<false>(w->queries.as<float>(), g->fold_w.as<float>(), nullptr,
                                      w->folded_queries.as<float>(), Q, SpanF, D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER2 query fold");
    TURBO_HEAD_TRY(launch_gemm<false>(g->last_b.as<float>(), w->queries.as<float>(), nullptr,
                                      w->folded_bias.as<float>(), 1, Q, D, bad_dev, BAD_ACTIVATION, st),
                   "launching GLiNER2 query folded bias");
    TURBO_HEAD_TRY((launch_score_factored_pairs<true, false, true>(
                       w->start_f.as<float>(), w->end_f.as<float>(), g->first_bias.as<float>(),
                       w->span_pairs.as<int32_t>(), num_spans, w->folded_queries.as<float>(),
                       w->folded_bias.as<float>(), Q, SpanF, w->logits.as<float>(), nullptr, bad_dev, BAD_SCORE, st)),
                   "launching GLiNER2 span scorer");
    return HEAD_OK;
}

extern "C" {

int turbo_cuda_gliner2_new(const turbo_cuda_gliner2_desc *d, turbo_cuda_gliner2 **out, char *msg, size_t len) {
    Scope scope(d->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    auto *g = new turbo_cuda_gliner2();
    g->ordinal = d->ordinal;
    g->width = d->width;
    g->max_width = d->max_width;
    g->count_inter = d->count_inter;
    g->count_classes = d->count_classes;
    g->max_pos = d->max_pos;
    g->tr_width = d->tr_width;
    g->tr_ffn = d->tr_ffn;
    g->out_inter0 = d->out_inter0;
    g->out_inter1 = d->out_inter1;
    g->start_inter = d->start_inter;
    g->end_inter = d->end_inter;
    g->span_inter = d->span_inter;

    const size_t D = (size_t)d->width, M = (size_t)d->tr_width, F_tr = (size_t)d->tr_ffn, f = sizeof(float);
    const size_t Sf = (size_t)d->start_inter, Ef = (size_t)d->end_inter, SpanF = (size_t)d->span_inter;
    struct Upload {
        Buffer *dst;
        const float *src;
        size_t count;
    };
    std::vector<Upload> items = {
        {&g->count_w0, d->count_w0, (size_t)d->count_inter * D},
        {&g->count_b0, d->count_b0, (size_t)d->count_inter},
        {&g->count_w1, d->count_w1, (size_t)d->count_classes * d->count_inter},
        {&g->count_b1, d->count_b1, (size_t)d->count_classes},
        {&g->pos_gi, d->pos_gi, (size_t)d->max_pos * 3 * D},
        {&g->gru_hh_w, d->gru_hh_w, 3 * D * D},
        {&g->gru_hh_b, d->gru_hh_b, 3 * D},
        {&g->tr_in_w, d->tr_in_w, M * D},
        {&g->tr_in_b, d->tr_in_b, M},
        {&g->out_w0, d->out_w0, (size_t)d->out_inter0 * (M + D)},
        {&g->out_b0, d->out_b0, (size_t)d->out_inter0},
        {&g->out_w1, d->out_w1, (size_t)d->out_inter1 * d->out_inter0},
        {&g->out_b1, d->out_b1, (size_t)d->out_inter1},
        {&g->out_w2, d->out_w2, D * d->out_inter1},
        {&g->out_b2, d->out_b2, D},
        {&g->start_w0, d->start_w0, Sf * D},
        {&g->start_b0, d->start_b0, Sf},
        {&g->start_w1, d->start_w1, D * Sf},
        {&g->start_b1, d->start_b1, D},
        {&g->end_w0, d->end_w0, Ef * D},
        {&g->end_b0, d->end_b0, Ef},
        {&g->end_w1, d->end_w1, D * Ef},
        {&g->end_b1, d->end_b1, D},
        {&g->first_start_w, d->first_start_w, SpanF * D},
        {&g->first_end_w, d->first_end_w, SpanF * D},
        {&g->first_bias, d->first_bias, SpanF},
        {&g->fold_w, d->fold_w, SpanF * D},
        {&g->last_b, d->last_b, D},
    };
    for (int l = 0; l < 2; l++) {
        const auto &src = d->layers[l];
        auto &dst = g->layers[l];
        items.push_back({&dst.in_proj_w, src.in_proj_w, 3 * M * M});
        items.push_back({&dst.in_proj_b, src.in_proj_b, 3 * M});
        items.push_back({&dst.out_proj_w, src.out_proj_w, M * M});
        items.push_back({&dst.out_proj_b, src.out_proj_b, M});
        items.push_back({&dst.linear1_w, src.linear1_w, F_tr * M});
        items.push_back({&dst.linear1_b, src.linear1_b, F_tr});
        items.push_back({&dst.linear2_w, src.linear2_w, M * F_tr});
        items.push_back({&dst.linear2_b, src.linear2_b, M});
        items.push_back({&dst.norm1_w, src.norm1_w, M});
        items.push_back({&dst.norm1_b, src.norm1_b, M});
        items.push_back({&dst.norm2_w, src.norm2_w, M});
        items.push_back({&dst.norm2_b, src.norm2_b, M});
    }
    for (const auto &it : items) {
        const cudaError_t e = upload_sync(*it.dst, it.src, it.count * f);
        if (e != cudaSuccess) {
            delete g;
            return failed(e, "copying GLiNER2 head weights to the device", msg, len);
        }
    }
    *out = g;
    return HEAD_OK;
}

void turbo_cuda_gliner2_free(turbo_cuda_gliner2 *g) {
    if (!g) return;
    Scope scope(g->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    delete g;
}

void turbo_cuda_gliner2_work_free(turbo_cuda_gliner2_work *w) {
    if (!w) return;
    Scope scope(w->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    if (w->stream) cudaStreamDestroy(w->stream);
    delete w;
}

static int ensure_gliner2_work_and_fit(const turbo_cuda_gliner2 *g, turbo_cuda_gliner2_work **work,
                                       const turbo_cuda_gliner2_run_args *args, int32_t num_spans, char *msg,
                                       size_t len) {
    turbo_cuda_gliner2_work *w = *work;
    if (w && w->ordinal != g->ordinal) {
        turbo_cuda_gliner2_work_free(w);
        w = *work = nullptr;
        TURBO_HEAD_TRY(cudaSetDevice(g->ordinal), "cudaSetDevice");
    }
    if (!w) {
        w = new turbo_cuda_gliner2_work();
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

    const int32_t D = g->width, SpanF = g->span_inter;
    const int32_t N = args->n_words, T = args->n_tasks, F_tot = args->total_fields;
    const size_t f = sizeof(float);
    TURBO_HEAD_TRY(fit_elems(w->words, (size_t)N * D, f), "allocating GLiNER2 words");
    TURBO_HEAD_TRY(fit_elems(w->p_rows, (size_t)T * D, f), "allocating GLiNER2 p_rows");
    TURBO_HEAD_TRY(fit_elems(w->field_rows, (size_t)F_tot * D, f), "allocating GLiNER2 field_rows");
    TURBO_HEAD_TRY(fit_elems(w->count_mid, (size_t)T * g->count_inter, f), "allocating GLiNER2 count_mid");
    TURBO_HEAD_TRY(fit_elems(w->count_logits, (size_t)T * g->count_classes, f), "allocating GLiNER2 count_logits");
    TURBO_HEAD_TRY(fit_elems(w->counts_dev, (size_t)T, sizeof(int32_t)), "allocating GLiNER2 counts");
    TURBO_HEAD_TRY(fit_outside_capture(w->flags, sizeof(uint32_t)), "allocating GLiNER2 flags");
    if (N > 0) {
        const size_t mid_c = (size_t)std::max(g->start_inter, g->end_inter);
        TURBO_HEAD_TRY(fit_elems(w->word_mid, (size_t)N * mid_c, f), "allocating GLiNER2 word_mid");
        TURBO_HEAD_TRY(fit_elems(w->proj_s, (size_t)N * D, f), "allocating GLiNER2 proj_s");
        TURBO_HEAD_TRY(fit_elems(w->proj_e, (size_t)N * D, f), "allocating GLiNER2 proj_e");
        TURBO_HEAD_TRY(fit_elems(w->start_f, (size_t)N * SpanF, f), "allocating GLiNER2 start_f");
        TURBO_HEAD_TRY(fit_elems(w->end_f, (size_t)N * SpanF, f), "allocating GLiNER2 end_f");
        TURBO_HEAD_TRY(fit_elems(w->span_pairs, (size_t)num_spans * 2, sizeof(int32_t)),
                       "allocating GLiNER2 span_pairs");
    }
    return HEAD_OK;
}

int turbo_cuda_gliner2_run(const turbo_cuda_gliner2 *g, turbo_cuda_gliner2_work **work,
                           const turbo_cuda_gliner2_run_args *args, char *msg, size_t len) {
    const int32_t N = args->n_words, T = args->n_tasks, F_tot = args->total_fields;
    if (N < 0 || T < 0 || F_tot < 0 || args->logits_cap_floats < 0) {
        return invalid_dim("GLiNER2 negative input dimension", msg, len);
    }
    const int64_t num_spans64 = (int64_t)N * (int64_t)g->max_width;
    if (num_spans64 > INT32_MAX) return invalid_dim("GLiNER2 words * max_width exceeds i32", msg, len);
    const int32_t num_spans = (int32_t)num_spans64;

    Scope scope(g->ordinal);
    TURBO_HEAD_TRY(scope.status(), "cudaSetDevice");
    int rc = ensure_gliner2_work_and_fit(g, work, args, num_spans, msg, len);
    if (rc != HEAD_OK) return rc;
    turbo_cuda_gliner2_work *w = *work;

    rc = launch_gliner2_words_and_counts(g, w, args, num_spans, msg, len);
    if (rc != HEAD_OK) return rc;

    cudaStream_t st = w->stream;
    uint32_t *bad_dev = w->flags.as<uint32_t>();
    uint32_t host_bad = 0;
    if (T > 0) {
        TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_counts, w->counts_dev.p, (size_t)T * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, st),
                       "copying GLiNER2 counts");
    }
    TURBO_HEAD_TRY(cudaMemcpyAsync(&host_bad, bad_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, st),
                   "copying GLiNER2 flags");
    TURBO_HEAD_TRY(cudaStreamSynchronize(st), "synchronizing GLiNER2 counts");
    if (host_bad != 0) return HEAD_NOT_FINITE;

    w->host_jobs.clear();
    w->host_spans.clear();
    int64_t field_cursor = 0, q_cursor = 0;
    for (int32_t t = 0; t < T; t++) {
        const int32_t n_f = args->task_field_counts[t], cap = args->task_instance_caps[t];
        if (n_f < 0 || cap < 0 || field_cursor + n_f > F_tot) return invalid_dim("GLiNER2 bad task fields", msg, len);
        const int32_t inst = std::min<int32_t>(std::max<int32_t>(args->out_counts[t], 0), cap);
        args->out_instances[t] = inst;
        if (inst > 0 && n_f > 0) {
            const int64_t add_q = (int64_t)inst * (int64_t)n_f;
            if (q_cursor + add_q > INT32_MAX) return invalid_dim("GLiNER2 active queries exceed i32", msg, len);
            for (int32_t m = 0; m < n_f; m++) {
                w->host_jobs.push_back(FieldJob{(int32_t)(field_cursor + m), inst, (int32_t)q_cursor, m, n_f});
            }
            for (int32_t k = 0; k < inst; k++) {
                w->host_spans.push_back(InstanceSpan{(int32_t)(q_cursor + (int64_t)k * n_f), n_f});
            }
            q_cursor += add_q;
        }
        field_cursor += n_f;
    }

    const int32_t Q = (int32_t)q_cursor;
    if (Q == 0 || num_spans == 0) return HEAD_OK;
    if ((int64_t)Q * num_spans > args->logits_cap_floats) {
        snprintf(msg, len, "GLiNER2 query-span output (%d * %d) exceeds caller buffer (%d)", Q, num_spans,
                 args->logits_cap_floats);
        return HEAD_FAILED;
    }

    rc = launch_gliner2_queries_and_scores(g, w, Q, num_spans, msg, len);
    if (rc != HEAD_OK) return rc;

    TURBO_HEAD_TRY(cudaMemcpyAsync(args->out_logits, w->logits.p, (size_t)Q * num_spans * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "copying GLiNER2 logits");
    TURBO_HEAD_TRY(cudaMemcpyAsync(&host_bad, bad_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, st),
                   "copying GLiNER2 flags");
    TURBO_HEAD_TRY(cudaStreamSynchronize(st), "running GLiNER2 head");
    if (host_bad != 0) return HEAD_NOT_FINITE;
    return HEAD_OK;
}

} /* extern "C" */
