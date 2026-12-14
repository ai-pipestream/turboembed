/* SPDX-License-Identifier: Apache-2.0
 *
 * Shared-memory tiled bilinear-MLP scorer over (left, right) index pairs and
 * folded query vectors for GLiNER, GLiNER2, and GLiREL CUDA heads.
 */

#ifndef TURBO_CUDA_SPAN_SCORER_CUH
#define TURBO_CUDA_SPAN_SCORER_CUH

namespace turbo_span_heads {

template <bool APPLY_RELU>
__device__ inline void load_pair_feature_chunk(const float *__restrict__ left, const float *__restrict__ right,
                                               const float *__restrict__ pb, int2 ab, int32_t F, int32_t k0, int load_r,
                                               int load_c, bool full_k, float (&sp)[32][33]) {
    if (ab.x >= 0 && ab.y >= 0) {
        if (full_k) {
            const float4 lv = *reinterpret_cast<const float4 *>(left + (size_t)ab.x * F + k0 + load_c);
            const float4 rv = *reinterpret_cast<const float4 *>(right + (size_t)ab.y * F + k0 + load_c);
            float v0 = lv.x + rv.x + pb[load_c + 0];
            float v1 = lv.y + rv.y + pb[load_c + 1];
            float v2 = lv.z + rv.z + pb[load_c + 2];
            float v3 = lv.w + rv.w + pb[load_c + 3];
            if (APPLY_RELU) {
                v0 = fmaxf(v0, 0.0f);
                v1 = fmaxf(v1, 0.0f);
                v2 = fmaxf(v2, 0.0f);
                v3 = fmaxf(v3, 0.0f);
            }
            sp[load_r][load_c + 0] = v0;
            sp[load_r][load_c + 1] = v1;
            sp[load_r][load_c + 2] = v2;
            sp[load_r][load_c + 3] = v3;
        } else {
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int32_t gk = k0 + load_c + u;
                float v =
                    gk < F ? (left[(size_t)ab.x * F + gk] + right[(size_t)ab.y * F + gk] + pb[load_c + u]) : 0.0f;
                if (APPLY_RELU) v = fmaxf(v, 0.0f);
                sp[load_r][load_c + u] = v;
            }
        }
    } else {
        sp[load_r][load_c + 0] = 0.0f;
        sp[load_r][load_c + 1] = 0.0f;
        sp[load_r][load_c + 2] = 0.0f;
        sp[load_r][load_c + 3] = 0.0f;
    }
}

__device__ inline void load_query_feature_chunk(const float *__restrict__ queries, int32_t num_queries, int32_t F,
                                                int64_t gq_load, int32_t k0, int load_r, int load_c, bool full_k,
                                                float (&qs)[32][33]) {
    if (full_k && gq_load < num_queries) {
        const float4 qv = *reinterpret_cast<const float4 *>(queries + (size_t)gq_load * F + k0 + load_c);
        qs[load_c + 0][load_r] = qv.x;
        qs[load_c + 1][load_r] = qv.y;
        qs[load_c + 2][load_r] = qv.z;
        qs[load_c + 3][load_r] = qv.w;
    } else {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int32_t gk = k0 + load_c + u;
            qs[load_c + u][load_r] = (gq_load < num_queries && gk < F) ? queries[(size_t)gq_load * F + gk] : 0.0f;
        }
    }
}

/* Fused tiled scorer over `num_pairs` index pairs `(a, b)` into `left [*, F]`
 * and `right [*, F]`, scored against `num_queries` folded query rows `[Q, F]`:
 *   val(p, q) = query_bias[q] + sum_{k=0..F-1} act(left[a, k] + right[b, k] + pair_bias[k]) * queries[q, k]
 * When `b < 0`, writes `-CUDART_INF_F` (used for GLiNER2 trailing invalid spans). */
template <bool APPLY_RELU, bool WRITE_SCORES, bool QUERY_MAJOR>
__global__ __launch_bounds__(256) void score_factored_pairs_kernel(
    const float *__restrict__ left, const float *__restrict__ right, const float *__restrict__ pair_bias,
    const int32_t *__restrict__ pairs, int32_t num_pairs, const float *__restrict__ queries,
    const float *__restrict__ query_bias, int32_t num_queries, int32_t F, float *__restrict__ out_logits,
    float *__restrict__ out_scores, uint32_t *__restrict__ bad_flag, uint32_t bad_bit) {
    __shared__ float sp[32][33];
    __shared__ float qs[32][33];
    __shared__ int2 pair_ab[32];
    __shared__ float pb[32];

    const int tid = (int)threadIdx.x;
    const int ty = tid >> 5;
    const int tx = tid & 31;
    const int load_r = tid >> 3;
    const int load_c = (tid & 7) << 2;
    const bool f_vec = (F & 3) == 0;
    const int64_t q0 = (int64_t)blockIdx.x * 32;
    const int32_t p_tiles = (int32_t)(((int64_t)num_pairs + 31) / 32);

    for (int32_t pt = (int32_t)blockIdx.y; pt < p_tiles; pt += (int32_t)gridDim.y) {
        const int64_t p0 = (int64_t)pt * 32;
        if (tid < 32) {
            const int64_t gp = p0 + tid;
            pair_ab[tid] = gp < num_pairs ? make_int2(pairs[(size_t)gp * 2], pairs[(size_t)gp * 2 + 1])
                                          : make_int2(-1, -1);
        }
        const float qb = (query_bias && (q0 + tx) < num_queries) ? query_bias[q0 + tx] : 0.0f;
        float acc[4] = {qb, qb, qb, qb};
        __syncthreads();

        for (int64_t k0 = 0; k0 < F; k0 += 32) {
            const int32_t k0_i = (int32_t)k0;
            if (tid < 32) pb[tid] = (pair_bias && (k0 + tid) < F) ? pair_bias[k0 + tid] : 0.0f;
            __syncthreads();

            const bool full_k = f_vec && (k0 + 32 <= F);
            load_pair_feature_chunk<APPLY_RELU>(left, right, pb, pair_ab[load_r], F, k0_i, load_r, load_c, full_k, sp);
            load_query_feature_chunk(queries, num_queries, F, q0 + load_r, k0_i, load_r, load_c, full_k, qs);
            __syncthreads();

#pragma unroll
            for (int k = 0; k < 32; k++) {
                const float qv = qs[k][tx];
                acc[0] = fmaf(sp[ty * 4 + 0][k], qv, acc[0]);
                acc[1] = fmaf(sp[ty * 4 + 1][k], qv, acc[1]);
                acc[2] = fmaf(sp[ty * 4 + 2][k], qv, acc[2]);
                acc[3] = fmaf(sp[ty * 4 + 3][k], qv, acc[3]);
            }
            __syncthreads();
        }

        const int64_t gq = q0 + tx;
        if (gq < num_queries) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int m = ty * 4 + i;
                const int64_t gp = p0 + m;
                if (gp < num_pairs) {
                    const size_t idx = QUERY_MAJOR ? ((size_t)gq * (size_t)num_pairs + (size_t)gp)
                                                   : ((size_t)gp * (size_t)num_queries + (size_t)gq);
                    if (pair_ab[m].y < 0) {
                        out_logits[idx] = -CUDART_INF_F;
                        if (WRITE_SCORES && out_scores) out_scores[idx] = 0.0f;
                    } else {
                        const float logit = acc[i];
                        if (bad_flag && !isfinite(logit)) atomicOr(bad_flag, bad_bit);
                        out_logits[idx] = logit;
                        if (WRITE_SCORES && out_scores) out_scores[idx] = dev_sigmoid(logit);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool APPLY_RELU, bool WRITE_SCORES, bool QUERY_MAJOR>
inline cudaError_t launch_score_factored_pairs(const float *left, const float *right, const float *pair_bias,
                                               const int32_t *pairs, int32_t num_pairs, const float *queries,
                                               const float *query_bias, int32_t num_queries, int32_t F,
                                               float *out_logits, float *out_scores, uint32_t *bad_flag,
                                               uint32_t bad_bit, cudaStream_t st) {
    if (num_pairs <= 0 || num_queries <= 0) return cudaSuccess;
    const unsigned gx = (unsigned)(((int64_t)num_queries + 31) / 32);
    const unsigned gy = (unsigned)std::min<int64_t>(((int64_t)num_pairs + 31) / 32, 65535);
    score_factored_pairs_kernel<APPLY_RELU, WRITE_SCORES, QUERY_MAJOR><<<dim3(gx, gy), 256, 0, st>>>(
        left, right, pair_bias, pairs, num_pairs, queries, query_bias, num_queries, F, out_logits, out_scores, bad_flag,
        bad_bit);
    return cudaGetLastError();
}

} // namespace turbo_span_heads

#endif /* TURBO_CUDA_SPAN_SCORER_CUH */
