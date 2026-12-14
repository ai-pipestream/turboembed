/* SPDX-License-Identifier: Apache-2.0
 *
 * Device kernels for GLiNER2 count_pred argmax, count_lstm_v2 GRU, 4-head
 * instance self-attention, F64 post-norm LayerNorm, row concatenation, and
 * span pair table generation (included by core/cuda/gliner2.cu).
 */

#ifndef TURBO_CUDA_GLINER2_KERNELS_CUH
#define TURBO_CUDA_GLINER2_KERNELS_CUH

#include "span_heads.cuh"

namespace turbo_gliner2_kernels {

using namespace turbo_span_heads;

constexpr int ATTENTION_HEADS = 4;

struct FieldJob {
    int32_t field_idx;
    int32_t k_steps;
    int32_t out_base;
    int32_t field_offset;
    int32_t n_fields;
};

struct InstanceSpan {
    int32_t q_start;
    int32_t n_fields;
};

__global__ static void argmax_counts_kernel(const float *__restrict__ logits, int32_t n_tasks, int32_t n_classes,
                                            int32_t max_pos, int32_t *__restrict__ out_counts) {
    const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tasks) return;
    const float *row = logits + (size_t)t * n_classes;
    int32_t best = 0;
    float best_v = row[0];
    for (int32_t i = 1; i < n_classes; i++) {
        if (row[i] > best_v) {
            best_v = row[i];
            best = i;
        }
    }
    out_counts[t] = best < max_pos ? best : max_pos;
}

/* One block (256 threads = 8 warps) per active (task, field) runs `k_steps`
 * of the count_lstm_v2 GRU starting from `field_vec [D]`, writing
 * `step_y[(out_base + t * n_fields + field_offset), D] = h + field_vec`. */
__global__ __launch_bounds__(256) static void gru_fields_kernel(const FieldJob *__restrict__ jobs,
                                                                const float *__restrict__ fields,
                                                                const float *__restrict__ pos_gi,
                                                                const float *__restrict__ hh_w,
                                                                const float *__restrict__ hh_b,
                                                                float *__restrict__ step_y, int32_t D,
                                                                uint32_t *__restrict__ bad_flag) {
    extern __shared__ float smem[];
    float *h = smem;
    float *next_h = smem + D;

    const FieldJob job = jobs[blockIdx.x];
    const float *fvec = fields + (size_t)job.field_idx * D;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int32_t j = tid; j < D; j += 256) h[j] = fvec[j];
    __syncthreads();

    for (int32_t t = 0; t < job.k_steps; t++) {
        const float *gi = pos_gi + (size_t)t * (3 * (size_t)D);
        const int64_t dst_row = (int64_t)job.out_base + (int64_t)t * job.n_fields + job.field_offset;
        float *y_row = step_y + (size_t)dst_row * D;

        for (int32_t j = warp; j < D; j += 8) {
            const float *w_r = hh_w + (size_t)j * D;
            const float *w_z = hh_w + (size_t)(D + j) * D;
            const float *w_n = hh_w + (size_t)(2 * D + j) * D;
            float ar = 0.0f, az = 0.0f, an = 0.0f;
            for (int32_t k = lane; k < D; k += 32) {
                const float hv = h[k];
                ar = fmaf(w_r[k], hv, ar);
                az = fmaf(w_z[k], hv, az);
                an = fmaf(w_n[k], hv, an);
            }
            for (int off = 16; off > 0; off >>= 1) {
                ar += __shfl_down_sync(0xffffffffu, ar, off);
                az += __shfl_down_sync(0xffffffffu, az, off);
                an += __shfl_down_sync(0xffffffffu, an, off);
            }
            if (lane == 0) {
                const float gh_r = ar + hh_b[j];
                const float gh_z = az + hh_b[D + j];
                const float gh_n = an + hh_b[2 * D + j];
                const float r = dev_sigmoid(gi[j] + gh_r);
                const float z = dev_sigmoid(gi[D + j] + gh_z);
                const float g = tanhf(gi[2 * D + j] + r * gh_n);
                const float nh = (1.0f - z) * g + z * h[j];
                const float yv = nh + fvec[j];
                if (!isfinite(yv)) atomicOr(bad_flag, BAD_RECURRENT);
                next_h[j] = nh;
                y_row[j] = yv;
            }
        }
        __syncthreads();
        float *tmp = h;
        h = next_h;
        next_h = tmp;
    }
}

/* Exact F32 multi-head self-attention across the `n_fields` tokens of each
 * instance (`1` warp of 32 threads per `(head, instance)`). */
__global__ __launch_bounds__(32) static void instance_mha_kernel(const float *__restrict__ qkv,
                                                                 const InstanceSpan *__restrict__ spans,
                                                                 int32_t num_inst, float *__restrict__ ctx,
                                                                 int32_t M_tr) {
    const int head = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int hd = M_tr / ATTENTION_HEADS;
    const float scale = rsqrtf((float)hd);

    for (int64_t inst = (int64_t)blockIdx.y; inst < num_inst; inst += (int64_t)gridDim.y) {
        const InstanceSpan sp = spans[inst];
        const size_t stride3 = (size_t)3 * (size_t)M_tr;
        const size_t h_off = (size_t)head * (size_t)hd;
        for (int32_t i = 0; i < sp.n_fields; i++) {
            const size_t qi_row = (size_t)sp.q_start + (size_t)i;
            const float *q_i = qkv + qi_row * stride3 + h_off;
            float top = -CUDART_INF_F;
            for (int32_t j = 0; j < sp.n_fields; j++) {
                const float *k_j = qkv + ((size_t)sp.q_start + (size_t)j) * stride3 + (size_t)M_tr + h_off;
                float dot = 0.0f;
                for (int d = lane; d < hd; d += 32) dot = fmaf(q_i[d], k_j[d], dot);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                dot = __shfl_sync(0xffffffffu, dot, 0) * scale;
                top = fmaxf(top, dot);
            }
            float denom = 0.0f;
            for (int d = lane; d < hd; d += 32) {
                ctx[qi_row * (size_t)M_tr + h_off + d] = 0.0f;
            }
            for (int32_t j = 0; j < sp.n_fields; j++) {
                const size_t qj_base = ((size_t)sp.q_start + (size_t)j) * stride3;
                const float *k_j = qkv + qj_base + (size_t)M_tr + h_off;
                const float *v_j = qkv + qj_base + (size_t)2 * (size_t)M_tr + h_off;
                float dot = 0.0f;
                for (int d = lane; d < hd; d += 32) dot = fmaf(q_i[d], k_j[d], dot);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
                const float s = __shfl_sync(0xffffffffu, dot, 0) * scale;
                const float w = expf(s - top);
                denom += w;
                for (int d = lane; d < hd; d += 32) {
                    ctx[qi_row * (size_t)M_tr + h_off + d] += w * v_j[d];
                }
            }
            const float inv = 1.0f / denom;
            for (int d = lane; d < hd; d += 32) {
                ctx[qi_row * (size_t)M_tr + h_off + d] *= inv;
            }
        }
    }
}

__device__ inline double warp_sum_f64(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

/* Post-norm residual + F64 LayerNorm (eps = 1e-5), matching Norm::apply in
 * analysis/relation/src/gliner2/heads.rs. 128 threads (4 warps) per row. */
__global__ __launch_bounds__(128) static void residual_layernorm_f64(float *__restrict__ x,
                                                                     const float *__restrict__ add,
                                                                     const float *__restrict__ weight,
                                                                     const float *__restrict__ bias, int32_t rows,
                                                                     int32_t cols, uint32_t *__restrict__ bad_flag) {
    __shared__ double smem[4];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int64_t r = (int64_t)blockIdx.x; r < rows; r += (int64_t)gridDim.x) {
        float *row = x + (size_t)r * cols;
        const float *arow = add + (size_t)r * cols;
        double sum = 0.0;
        for (int32_t j = tid; j < cols; j += 128) {
            const float v = row[j] + arow[j];
            row[j] = v;
            sum += (double)v;
        }
        sum = warp_sum_f64(sum);
        if (lane == 0) smem[warp] = sum;
        __syncthreads();
        double total = tid < 4 ? smem[tid] : 0.0;
        if (warp == 0) {
            total = warp_sum_f64(total);
            if (lane == 0) smem[0] = total;
        }
        __syncthreads();
        const double mean = smem[0] / (double)cols;
        __syncthreads();

        double sq = 0.0;
        for (int32_t j = tid; j < cols; j += 128) {
            const double d = (double)row[j] - mean;
            sq += d * d;
        }
        sq = warp_sum_f64(sq);
        if (lane == 0) smem[warp] = sq;
        __syncthreads();
        double var_tot = tid < 4 ? smem[tid] : 0.0;
        if (warp == 0) {
            var_tot = warp_sum_f64(var_tot);
            if (lane == 0) smem[0] = var_tot;
        }
        __syncthreads();
        const double scale = 1.0 / sqrt(smem[0] / (double)cols + 1e-5);
        __syncthreads();

        for (int32_t j = tid; j < cols; j += 128) {
            const float out_v = (float)(((double)row[j] - mean) * scale * (double)weight[j] + (double)bias[j]);
            if (!isfinite(out_v)) atomicOr(bad_flag, BAD_ACTIVATION);
            row[j] = out_v;
        }
    }
}

__global__ static void concat_two_rows(const float *__restrict__ a, int32_t ca, const float *__restrict__ b, int32_t cb,
                                       float *__restrict__ dst, int32_t rows) {
    const size_t total_cols = (size_t)ca + (size_t)cb;
    const size_t total = (size_t)rows * total_cols;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t r = idx / total_cols;
        const int32_t c = (int32_t)(idx % total_cols);
        dst[idx] = c < ca ? a[r * (size_t)ca + c] : b[r * (size_t)cb + (c - ca)];
    }
}

__global__ static void build_gliner2_span_pairs(int32_t *__restrict__ pairs, int32_t n_words, int32_t max_width) {
    const size_t mw = (size_t)max_width;
    const size_t total = (size_t)n_words * mw;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t i = (int32_t)(idx / mw);
        const int32_t w = (int32_t)(idx % mw);
        pairs[idx * 2] = i;
        pairs[idx * 2 + 1] = ((int64_t)i + w < n_words) ? (i + w) : -1;
    }
}

} // namespace turbo_gliner2_kernels

#endif /* TURBO_CUDA_GLINER2_KERNELS_CUH */
