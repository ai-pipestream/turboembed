/* SPDX-License-Identifier: Apache-2.0
 *
 * Shared CUDA building blocks for the span and relation head ops
 * (turbo::device::{gliner, gliner2, glirel}):
 *   - device ordinal RAII scope and capture-safe grow-only device buffers,
 *   - 256-thread (8-warp) F32 NT GEMM with optional ReLU and finiteness check,
 *   - multi-SM float4 bidirectional LSTM over a word sequence,
 *   - fused tiled bilinear-MLP scorer (`span_scorer.cuh`) over (left, right)
 *     index pairs and folded query vectors.
 */

#ifndef TURBO_CUDA_SPAN_HEADS_CUH
#define TURBO_CUDA_SPAN_HEADS_CUH

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#include <cuda_runtime.h>

#include <math_constants.h>

#include "kernels.h"

namespace turbo_span_heads {

enum Status : int {
    HEAD_OK = 0,
    HEAD_NOT_FINITE = 1,
    HEAD_NO_DEVICE = 2,
    HEAD_NO_MEMORY = 3,
    HEAD_FAILED = 4,
};

enum BadBits : uint32_t {
    BAD_INPUT = 1u << 0,
    BAD_ACTIVATION = 1u << 1,
    BAD_RECURRENT = 1u << 2,
    BAD_SCORE = 1u << 3,
};

inline int failed(cudaError_t e, const char *what, char *msg, size_t len) {
    (void)cudaGetLastError();
    snprintf(msg, len, "%s: %s", what, cudaGetErrorString(e));
    if (e == cudaErrorMemoryAllocation) return HEAD_NO_MEMORY;
    if (e == cudaErrorNoDevice || e == cudaErrorInvalidDevice || e == cudaErrorInsufficientDriver) {
        return HEAD_NO_DEVICE;
    }
    return HEAD_FAILED;
}

#define TURBO_HEAD_TRY(expr, what)                                                                                     \
    do {                                                                                                               \
        const cudaError_t e_ = (expr);                                                                                 \
        if (e_ != cudaSuccess) return ::turbo_span_heads::failed(e_, what, msg, len);                                  \
    } while (0)

class Scope {
  public:
    explicit Scope(int ordinal) {
        if (cudaGetDevice(&prev_) != cudaSuccess) {
            (void)cudaGetLastError();
            prev_ = -1;
        }
        status_ = prev_ == ordinal ? cudaSuccess : cudaSetDevice(ordinal);
        changed_ = prev_ != ordinal && status_ == cudaSuccess;
    }
    ~Scope() {
        if (changed_ && prev_ >= 0) (void)cudaSetDevice(prev_);
    }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
    cudaError_t status() const { return status_; }

  private:
    int prev_ = -1;
    cudaError_t status_ = cudaSuccess;
    bool changed_ = false;
};

struct Buffer {
    void *p = nullptr;
    size_t bytes = 0;
    cudaError_t fit(size_t want) {
        const size_t alloc_bytes = want ? want : 4;
        if (alloc_bytes <= bytes) return cudaSuccess;
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
        const cudaError_t e = cudaMalloc(&p, alloc_bytes);
        if (e == cudaSuccess) bytes = alloc_bytes;
        return e;
    }
    void release() {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
    }
    ~Buffer() { release(); }
    template <typename T> T *as() const { return static_cast<T *>(p); }
};

inline int invalid_dim(const char *detail, char *msg, size_t len) {
    snprintf(msg, len, "%s", detail);
    return HEAD_FAILED;
}

inline cudaError_t fit_outside_capture(Buffer &b, size_t want) {
    const size_t alloc_bytes = want ? want : 4;
    if (alloc_bytes <= b.bytes) return cudaSuccess;
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    return b.fit(alloc_bytes);
}

inline cudaError_t fit_elems(Buffer &b, size_t count, size_t elem_bytes) {
    if (elem_bytes != 0 && count > SIZE_MAX / elem_bytes) return cudaErrorMemoryAllocation;
    return fit_outside_capture(b, count * elem_bytes);
}

inline cudaError_t upload_sync(Buffer &dst, const void *src, size_t bytes) {
    cudaError_t e = dst.fit(bytes);
    if (e == cudaSuccess && bytes > 0) e = cudaMemcpy(dst.p, src, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return e;
}

__device__ inline float dev_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

__global__ static void check_finite_f32(const float *__restrict__ data, size_t n, uint32_t *__restrict__ bad_flag,
                                        uint32_t bit) {
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        if (!isfinite(data[i])) atomicOr(bad_flag, bit);
    }
}

static inline cudaError_t launch_check_finite(const float *data, size_t n, uint32_t *bad_flag, uint32_t bit,
                                              cudaStream_t st) {
    if (n == 0) return cudaSuccess;
    const unsigned blocks = (unsigned)std::min<size_t>((n + 255) / 256, 1024);
    check_finite_f32<<<blocks, 256, 0, st>>>(data, n, bad_flag, bit);
    return cudaGetLastError();
}

template <int ROWS>
__device__ inline void load_gemm_tile(const float *__restrict__ mat, int64_t row0, int32_t max_rows, int32_t K,
                                      int32_t k0, int load_r, int load_c, bool full_k, float (&smem)[32][ROWS + 1]) {
#pragma unroll
    for (int w = 0; w < ROWS; w += 32) {
        const int r = w + load_r;
        if (r < ROWS) {
            const int64_t gr = row0 + r;
            if (full_k && gr < max_rows) {
                const float4 v = *reinterpret_cast<const float4 *>(mat + (size_t)gr * K + k0 + load_c);
                smem[load_c + 0][r] = v.x;
                smem[load_c + 1][r] = v.y;
                smem[load_c + 2][r] = v.z;
                smem[load_c + 3][r] = v.w;
            } else {
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int32_t gk = k0 + load_c + q;
                    smem[load_c + q][r] = (gr < max_rows && gk < K) ? mat[(size_t)gr * K + gk] : 0.0f;
                }
            }
        }
    }
}

/* C[M, N] = epilogue(A[M, K] * B[N, K]^T + (bias ? bias[N] : 0.0f)) on 256 threads. */
template <int BM, int BN, int BK, int TM, bool RELU>
__global__ __launch_bounds__(256) void gemm_nt_f32(const float *__restrict__ a, const float *__restrict__ b,
                                                   const float *__restrict__ bias, float *__restrict__ c, int32_t M,
                                                   int32_t N, int32_t K, uint32_t *__restrict__ bad_flag,
                                                   uint32_t bad_bit) {
    static_assert(BK == 32 && BN == 128 && (BM / TM) == 8, "tile geometry");
    __shared__ float as[BK][BM + 1];
    __shared__ float bs[BK][BN + 1];

    const int tid = (int)threadIdx.x;
    const int ty = tid >> 5;
    const int tx = tid & 31;
    const int load_r = tid >> 3;
    const int load_c = (tid & 7) << 2;
    const bool k_vec = (K & 3) == 0;
    const int32_t m_tiles = (int32_t)(((int64_t)M + BM - 1) / BM);
    const int64_t n0 = (int64_t)blockIdx.x * BN;

    for (int32_t bm = (int32_t)blockIdx.y; bm < m_tiles; bm += (int32_t)gridDim.y) {
        const int64_t m0 = (int64_t)bm * BM;
        float acc[TM][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int64_t col = n0 + tx + j * 32;
            const float bval = (bias && col < N) ? bias[col] : 0.0f;
#pragma unroll
            for (int i = 0; i < TM; i++) acc[i][j] = bval;
        }

        for (int64_t k0 = 0; k0 < K; k0 += BK) {
            const int32_t k0_i = (int32_t)k0;
            const bool full_k = k_vec && (k0 + BK <= K);
            load_gemm_tile<BM>(a, m0, M, K, k0_i, load_r, load_c, full_k, as);
            load_gemm_tile<BN>(b, n0, N, K, k0_i, load_r, load_c, full_k, bs);
            __syncthreads();

#pragma unroll
            for (int k = 0; k < BK; k++) {
                float a_frag[TM];
                float b_frag[4];
#pragma unroll
                for (int i = 0; i < TM; i++) a_frag[i] = as[k][ty * TM + i];
#pragma unroll
                for (int j = 0; j < 4; j++) b_frag[j] = bs[k][tx + j * 32];
#pragma unroll
                for (int i = 0; i < TM; i++) {
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a_frag[i], b_frag[j], acc[i][j]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int64_t gm = m0 + ty * TM + i;
            if (gm < M) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int64_t gn = n0 + tx + j * 32;
                    if (gn < N) {
                        float val = acc[i][j];
                        if (bad_flag && !isfinite(val)) atomicOr(bad_flag, bad_bit);
                        if (RELU) val = fmaxf(val, 0.0f);
                        c[(size_t)gm * N + (size_t)gn] = val;
                    }
                }
            }
        }
    }
}

template <bool RELU>
inline cudaError_t launch_gemm(const float *a, const float *b, const float *bias, float *c, int32_t M, int32_t N,
                               int32_t K, uint32_t *bad_flag, uint32_t bad_bit, cudaStream_t st) {
    if (M <= 0 || N <= 0) return cudaSuccess;
    const unsigned gx = (unsigned)(((int64_t)N + 127) / 128);
    if (M <= 16) {
        const unsigned gy = (unsigned)std::min<int64_t>(((int64_t)M + 15) / 16, 65535);
        gemm_nt_f32<16, 128, 32, 2, RELU><<<dim3(gx, gy), 256, 0, st>>>(a, b, bias, c, M, N, K, bad_flag, bad_bit);
    } else if (M <= 32) {
        const unsigned gy = (unsigned)std::min<int64_t>(((int64_t)M + 31) / 32, 65535);
        gemm_nt_f32<32, 128, 32, 4, RELU><<<dim3(gx, gy), 256, 0, st>>>(a, b, bias, c, M, N, K, bad_flag, bad_bit);
    } else {
        const unsigned gy = (unsigned)std::min<int64_t>(((int64_t)M + 63) / 64, 65535);
        gemm_nt_f32<64, 128, 32, 8, RELU><<<dim3(gx, gy), 256, 0, st>>>(a, b, bias, c, M, N, K, bad_flag, bad_bit);
    }
    return cudaGetLastError();
}

/* Multi-SM bidirectional LSTM step kernel (`grid = dim3((H + 7) / 8, 2)`,
 * 256 threads = 8 warps = 8 hidden units per block, 64 blocks at H=256 and 96
 * blocks at H=384 across all GPU SMs). Uses 128-bit `float4` loads over `u_hh`
 * (resident in L2 cache) and shared-memory broadcast of `state_in[0..H]`. */
__global__ __launch_bounds__(256) static void bilstm_step_fast(const float *__restrict__ proj,
                                                               const float *__restrict__ u_hh,
                                                               const float *__restrict__ state_in,
                                                               float *__restrict__ state_out, float *__restrict__ cell,
                                                               float *__restrict__ out, int32_t n, int32_t H,
                                                               int32_t step, uint32_t *__restrict__ bad_flag,
                                                               uint32_t bad_bit) {
    extern __shared__ float s_state[];
    const int dir = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t j = (int32_t)blockIdx.x * 8 + warp;
    const float *st_dir = state_in + (size_t)dir * H;

    if (step > 0) {
        for (int32_t k = tid; k < H; k += 256) {
            s_state[k] = st_dir[k];
        }
    }
    __syncthreads();
    if (j >= H) return;

    const int32_t t = (dir == 0) ? step : (n - 1 - step);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (step > 0) {
        const float *u_dir = u_hh + (size_t)dir * 4 * H * H;
        const float *u0 = u_dir + (size_t)j * H;
        const float *u1 = u_dir + (size_t)(H + j) * H;
        const float *u2 = u_dir + (size_t)(2 * H + j) * H;
        const float *u3 = u_dir + (size_t)(3 * H + j) * H;
        if ((H & 3) == 0) {
            const int32_t h4 = H >> 2;
            const float4 *s4 = reinterpret_cast<const float4 *>(s_state);
            const float4 *u0_4 = reinterpret_cast<const float4 *>(u0);
            const float4 *u1_4 = reinterpret_cast<const float4 *>(u1);
            const float4 *u2_4 = reinterpret_cast<const float4 *>(u2);
            const float4 *u3_4 = reinterpret_cast<const float4 *>(u3);
            for (int32_t k4 = lane; k4 < h4; k4 += 32) {
                const float4 sv = s4[k4];
                const float4 w0 = u0_4[k4];
                const float4 w1 = u1_4[k4];
                const float4 w2 = u2_4[k4];
                const float4 w3 = u3_4[k4];
                a0 = fmaf(w0.x, sv.x, fmaf(w0.y, sv.y, fmaf(w0.z, sv.z, fmaf(w0.w, sv.w, a0))));
                a1 = fmaf(w1.x, sv.x, fmaf(w1.y, sv.y, fmaf(w1.z, sv.z, fmaf(w1.w, sv.w, a1))));
                a2 = fmaf(w2.x, sv.x, fmaf(w2.y, sv.y, fmaf(w2.z, sv.z, fmaf(w2.w, sv.w, a2))));
                a3 = fmaf(w3.x, sv.x, fmaf(w3.y, sv.y, fmaf(w3.z, sv.z, fmaf(w3.w, sv.w, a3))));
            }
        } else {
            for (int32_t k = lane; k < H; k += 32) {
                const float s = s_state[k];
                a0 = fmaf(u0[k], s, a0);
                a1 = fmaf(u1[k], s, a1);
                a2 = fmaf(u2[k], s, a2);
                a3 = fmaf(u3[k], s, a3);
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_down_sync(0xffffffffu, a0, off);
            a1 += __shfl_down_sync(0xffffffffu, a1, off);
            a2 += __shfl_down_sync(0xffffffffu, a2, off);
            a3 += __shfl_down_sync(0xffffffffu, a3, off);
        }
    }
    if (lane == 0) {
        const float *p_row = proj + (size_t)t * (8 * H) + (size_t)dir * (4 * H);
        const float gi = p_row[j] + a0;
        const float gf = p_row[H + j] + a1;
        const float gg = p_row[2 * H + j] + a2;
        const float go = p_row[3 * H + j] + a3;
        const int64_t at = (int64_t)dir * H + j;
        const float c = dev_sigmoid(gf) * cell[at] + dev_sigmoid(gi) * tanhf(gg);
        const float st = dev_sigmoid(go) * tanhf(c);
        if (!(isfinite(gi) && isfinite(gf) && isfinite(gg) && isfinite(go) && isfinite(st))) {
            atomicOr(bad_flag, bad_bit);
        }
        cell[at] = c;
        state_out[at] = st;
        out[(size_t)t * (2 * H) + (size_t)dir * H + j] = st;
    }
}

static inline cudaError_t launch_bilstm_seq(const float *x, const float *w_ih, const float *u_hh, const float *bias,
                                            float *proj_scratch, float *state_scratch, float *out, int32_t n, int32_t H,
                                            uint32_t *bad_flag, uint32_t bad_bit, cudaStream_t st) {
    if (n <= 0) return cudaSuccess;
    cudaError_t e = launch_gemm<false>(x, w_ih, bias, proj_scratch, n, 8 * H, 2 * H, bad_flag, bad_bit, st);
    if (e != cudaSuccess) return e;
    float *st0 = state_scratch;
    float *st1 = st0 + (size_t)2 * H;
    float *cell = st1 + (size_t)2 * H;
    e = cudaMemsetAsync(state_scratch, 0, (size_t)6 * H * sizeof(float), st);
    if (e != cudaSuccess) return e;
    const unsigned blocks_x = (unsigned)((H + 7) / 8);
    const size_t smem = (size_t)((H + 3) & ~3) * sizeof(float);
    for (int32_t step = 0; step < n; step++) {
        float *sin = (step & 1) ? st1 : st0;
        float *sout = (step & 1) ? st0 : st1;
        bilstm_step_fast<<<dim3(blocks_x, 2), 256, smem, st>>>(proj_scratch, u_hh, sin, sout, cell, out, n, H, step,
                                                               bad_flag, bad_bit);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

} // namespace turbo_span_heads

#include "span_scorer.cuh"

#endif /* TURBO_CUDA_SPAN_HEADS_CUH */
