/* SPDX-License-Identifier: Apache-2.0
 *
 * The masked language model head and SPLADE max-pool of turbo::device::mlm
 * on an NVIDIA GPU (#2612): BERT's cls.predictions (dense + GELU erf +
 * LayerNorm + vocabulary decoder) pooled over contiguous token spans as
 * each term's peak relu(logit).
 *
 * Transform and decoder weights stay in device memory, narrowed once to
 * F16 at FASTEST while biases, LayerNorm parameters and every sum stay F32.
 * A run checks active token rows for finiteness, transforms and normalizes
 * them in F64 mean/variance matching core/src/mlm.rs, streams the decoder
 * in token chunks of at most TOKEN_CHUNK rows so the logit scratch buffer
 * stays bounded, reduces each span's peak relu(logit) on the device, and
 * copies only [num_spans, vocab] peaks back to the host.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels.h"

namespace {

constexpr int32_t TOKEN_CHUNK = 512;

enum Status {
    OK = 0,
    NOT_FINITE_STATE = 1,
    NOT_FINITE_TERM = 2,
    NO_DEVICE = 3,
    NO_MEMORY = 4,
    FAILED = 5,
};

struct __align__(8) Half4 {
    __half2 a;
    __half2 b;
};

__device__ inline float ld_scalar(const float *p, size_t i) { return p[i]; }
__device__ inline float ld_scalar(const __half *p, size_t i) { return __half2float(p[i]); }

__device__ inline float4 ld_vec4(const float *p) { return *reinterpret_cast<const float4 *>(p); }
__device__ inline float4 ld_vec4(const __half *p) {
    const Half4 v = *reinterpret_cast<const Half4 *>(p);
    const float2 f0 = __half22float2(v.a);
    const float2 f1 = __half22float2(v.b);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ inline float gelu_erf(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f)); }

__global__ void narrow_f16(const float *src, __half *dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void check_states_finite(const float *states, const uint8_t *active, int32_t rows, int32_t hidden,
                                    uint32_t *bad_row) {
    const size_t total = (size_t)rows * hidden;
    const size_t stride = (size_t)blockDim.x * gridDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int32_t r = (int32_t)(idx / (size_t)hidden);
        if (active && !active[r]) continue;
        if (!isfinite(states[idx])) atomicMin(bad_row, (uint32_t)r);
    }
}

__device__ inline double warp_reduce_sum(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ inline double block_reduce_sum(double v, double smem[8]) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    double total = threadIdx.x < 8 ? smem[threadIdx.x] : 0.0;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const double res = smem[0];
    __syncthreads();
    return res;
}

__global__ __launch_bounds__(256) void layer_norm_rows(float *x, const uint8_t *active, const float *ln_w,
                                                       const float *ln_b, float eps, int32_t rows, int32_t hidden) {
    __shared__ double smem[8];
    for (int32_t r = (int32_t)blockIdx.x; r < rows; r += (int32_t)gridDim.x) {
        if (active && !active[r]) continue;
        float *row = x + (size_t)r * hidden;
        double sum = 0.0;
        for (int32_t j = (int32_t)threadIdx.x; j < hidden; j += (int32_t)blockDim.x) {
            sum += (double)row[j];
        }
        const double mean = block_reduce_sum(sum, smem) / (double)hidden;
        double sq = 0.0;
        for (int32_t j = (int32_t)threadIdx.x; j < hidden; j += (int32_t)blockDim.x) {
            const double d = (double)row[j] - mean;
            sq += d * d;
        }
        const double var = block_reduce_sum(sq, smem) / (double)hidden;
        const double inv = 1.0 / sqrt(var + (double)eps);
        for (int32_t j = (int32_t)threadIdx.x; j < hidden; j += (int32_t)blockDim.x) {
            row[j] = (float)(((double)row[j] - mean) * inv) * ln_w[j] + ln_b[j];
        }
    }
}

/* C[M, N] = epilogue(A[M, K] * B[N, K]^T + bias[N]) on 256 threads (8 warps).
 * Stride BM + 1 and BN + 1 (129 mod 32 == 1) avoids shared-memory bank
 * conflicts on both vectorized 4-wide transpose stores and warp reads. */
template <typename W, int BM, int BN, int BK, int TM, bool GELU>
__global__ __launch_bounds__(256) void gemm_nt(const float *__restrict__ a, const W *__restrict__ b,
                                               const float *__restrict__ bias, float *__restrict__ c, int32_t M,
                                               int32_t N, int32_t K) {
    static_assert(BK == 32 && BN == 128 && (BM / TM) == 8, "tile geometry");
    __shared__ float as[BK][BM + 1];
    __shared__ float bs[BK][BN + 1];

    const int tid = (int)threadIdx.x;
    const int ty = tid >> 5;
    const int tx = tid & 31;
    const int load_r = tid >> 3;
    const int load_c = (tid & 7) << 2;
    const bool k_vec = (K & 3) == 0;
    const int32_t m_tiles = (M + BM - 1) / BM;
    const int32_t n0 = (int32_t)blockIdx.x * BN;

    for (int32_t bm = (int32_t)blockIdx.y; bm < m_tiles; bm += (int32_t)gridDim.y) {
        const int32_t m0 = bm * BM;
        float acc[TM][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int32_t col = n0 + tx + j * 32;
            const float bval = col < N ? bias[col] : 0.0f;
#pragma unroll
            for (int i = 0; i < TM; i++) acc[i][j] = bval;
        }

        for (int32_t k0 = 0; k0 < K; k0 += BK) {
            const bool full_k = k_vec && (k0 + BK <= K);
#pragma unroll
            for (int w = 0; w < BM; w += 32) {
                const int r = w + load_r;
                if (r < BM) {
                    const int32_t gm = m0 + r;
                    if (full_k && gm < M) {
                        const float4 v = ld_vec4(a + (size_t)gm * K + k0 + load_c);
                        as[load_c + 0][r] = v.x;
                        as[load_c + 1][r] = v.y;
                        as[load_c + 2][r] = v.z;
                        as[load_c + 3][r] = v.w;
                    } else {
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            const int32_t gk = k0 + load_c + q;
                            as[load_c + q][r] = (gm < M && gk < K) ? a[(size_t)gm * K + gk] : 0.0f;
                        }
                    }
                }
            }

#pragma unroll
            for (int w = 0; w < BN; w += 32) {
                const int r = w + load_r;
                const int32_t gn = n0 + r;
                if (full_k && gn < N) {
                    const float4 v = ld_vec4(b + (size_t)gn * K + k0 + load_c);
                    bs[load_c + 0][r] = v.x;
                    bs[load_c + 1][r] = v.y;
                    bs[load_c + 2][r] = v.z;
                    bs[load_c + 3][r] = v.w;
                } else {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const int32_t gk = k0 + load_c + q;
                        bs[load_c + q][r] = (gn < N && gk < K) ? ld_scalar(b, (size_t)gn * K + gk) : 0.0f;
                    }
                }
            }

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
                    for (int j = 0; j < 4; j++) {
                        acc[i][j] = fmaf(a_frag[i], b_frag[j], acc[i][j]);
                    }
                }
            }

            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int32_t gm = m0 + ty * TM + i;
            if (gm < M) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int32_t gn = n0 + tx + j * 32;
                    if (gn < N) {
                        const float val = GELU ? gelu_erf(acc[i][j]) : acc[i][j];
                        c[(size_t)gm * N + gn] = val;
                    }
                }
            }
        }
    }
}

template <typename W, bool GELU>
cudaError_t launch_gemm_typed(const float *a, const W *b, const float *bias, float *c, int32_t M, int32_t N, int32_t K,
                              cudaStream_t st) {
    const unsigned gx = (unsigned)((N + 127) / 128);
    if (M <= 16) {
        const unsigned gy = (unsigned)std::min<int32_t>((M + 15) / 16, 65535);
        gemm_nt<W, 16, 128, 32, 2, GELU><<<dim3(gx, gy), 256, 0, st>>>(a, b, bias, c, M, N, K);
    } else if (M <= 32) {
        const unsigned gy = (unsigned)std::min<int32_t>((M + 31) / 32, 65535);
        gemm_nt<W, 32, 128, 32, 4, GELU><<<dim3(gx, gy), 256, 0, st>>>(a, b, bias, c, M, N, K);
    } else {
        const unsigned gy = (unsigned)std::min<int32_t>((M + 63) / 64, 65535);
        gemm_nt<W, 64, 128, 32, 8, GELU><<<dim3(gx, gy), 256, 0, st>>>(a, b, bias, c, M, N, K);
    }
    return cudaGetLastError();
}

template <bool GELU>
cudaError_t launch_gemm(bool f16, const float *a, const void *b, const float *bias, float *c, int32_t M, int32_t N,
                        int32_t K, cudaStream_t st) {
    if (f16) return launch_gemm_typed<__half, GELU>(a, static_cast<const __half *>(b), bias, c, M, N, K, st);
    return launch_gemm_typed<float, GELU>(a, static_cast<const float *>(b), bias, c, M, N, K, st);
}

__global__ __launch_bounds__(256) void reduce_spans_relu_max(const float *__restrict__ logits,
                                                             const int32_t *__restrict__ spans, int32_t num_spans,
                                                             int32_t vocab, int32_t m0, int32_t chunk_m,
                                                             float *__restrict__ peaks,
                                                             uint32_t *__restrict__ bad_term) {
    const int32_t col = (int32_t)blockIdx.x * 256 + (int32_t)threadIdx.x;
    if (col >= vocab) return;
    const int32_t m1 = m0 + chunk_m;
    for (int32_t s = (int32_t)blockIdx.y; s < num_spans; s += (int32_t)gridDim.y) {
        const int32_t start = spans[(size_t)s * 2];
        const int32_t end = spans[(size_t)s * 2 + 1];
        const int32_t lo = (start > m0 ? start : m0) - m0;
        const int32_t hi = (end < m1 ? end : m1) - m0;
        if (lo >= hi) continue;
        float peak = peaks[(size_t)s * vocab + col];
        for (int32_t r = lo; r < hi; r++) {
            const float x = logits[(size_t)r * vocab + col];
            if (!isfinite(x)) {
                atomicMin(bad_term, (uint32_t)col);
            } else if (x > peak) {
                peak = x;
            }
        }
        peaks[(size_t)s * vocab + col] = peak;
    }
}

int failed(cudaError_t e, const char *what, char *msg, size_t len) {
    (void)cudaGetLastError();
    snprintf(msg, len, "%s: %s", what, cudaGetErrorString(e));
    if (e == cudaErrorMemoryAllocation) return NO_MEMORY;
    if (e == cudaErrorNoDevice || e == cudaErrorInvalidDevice || e == cudaErrorInsufficientDriver) return NO_DEVICE;
    return FAILED;
}

#define TRY(expr, what)                                                                                                \
    do {                                                                                                               \
        const cudaError_t e_ = (expr);                                                                                 \
        if (e_ != cudaSuccess) return failed(e_, what, msg, len);                                                      \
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
        if (want <= bytes) return cudaSuccess;
        if (p) cudaFree(p);
        p = nullptr;
        bytes = 0;
        const cudaError_t e = cudaMalloc(&p, want);
        if (e == cudaSuccess) bytes = want;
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

cudaError_t fit_outside_capture(Buffer &b, size_t want) {
    if (want <= b.bytes) return cudaSuccess;
    std::lock_guard<std::mutex> g(turbo_cuda::capture_lock());
    return b.fit(want);
}

cudaError_t upload_sync(Buffer &dst, const void *src, size_t bytes) {
    cudaError_t e = dst.fit(bytes);
    if (e == cudaSuccess) e = cudaMemcpy(dst.p, src, bytes, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    return e;
}

cudaError_t upload_weight(Buffer &f32_dst, Buffer &f16_dst, const float *src, size_t count, bool f16) {
    cudaError_t e = upload_sync(f32_dst, src, count * sizeof(float));
    if (e != cudaSuccess || !f16) return e;
    e = f16_dst.fit(count * sizeof(__half));
    if (e == cudaSuccess) {
        narrow_f16<<<(unsigned)((count + 255) / 256), 256>>>(f32_dst.as<float>(), f16_dst.as<__half>(), count);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaDeviceSynchronize();
    f32_dst.release();
    return e;
}

} // namespace

struct turbo_cuda_mlm_desc {
    const float *tw;
    const float *tb;
    const float *ln_w;
    const float *ln_b;
    const float *dw;
    const float *db;
    int32_t ordinal;
    int32_t hidden;
    int32_t vocab;
    int32_t f16;
    float ln_eps;
};

struct turbo_cuda_mlm_run_args {
    const float *states;
    const uint8_t *active;
    const int32_t *spans;
    float *peaks;
    int32_t *bad_term;
    int32_t rows;
    int32_t num_spans;
};

struct turbo_cuda_mlm {
    int ordinal;
    int32_t hidden;
    int32_t vocab;
    bool f16;
    float ln_eps;
    Buffer tw, tw16, tb, ln_w, ln_b, dw, dw16, db;
};

struct turbo_cuda_mlm_work {
    int ordinal = -1;
    cudaStream_t stream = nullptr;
    Buffer states, active, spans, normed, logits, peaks, flags;
};

extern "C" {

int turbo_cuda_mlm_new(const turbo_cuda_mlm_desc *d, turbo_cuda_mlm **out, char *msg, size_t len) {
    Scope scope(d->ordinal);
    TRY(scope.status(), "cudaSetDevice");
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    auto *m = new turbo_cuda_mlm{d->ordinal, d->hidden, d->vocab, d->f16 != 0, d->ln_eps, {}, {}, {}, {}, {}, {}, {}, {}};
    const size_t h = (size_t)d->hidden, v = (size_t)d->vocab;
    cudaError_t e = upload_weight(m->tw, m->tw16, d->tw, h * h, m->f16);
    if (e == cudaSuccess) e = upload_sync(m->tb, d->tb, h * sizeof(float));
    if (e == cudaSuccess) e = upload_sync(m->ln_w, d->ln_w, h * sizeof(float));
    if (e == cudaSuccess) e = upload_sync(m->ln_b, d->ln_b, h * sizeof(float));
    if (e == cudaSuccess) e = upload_weight(m->dw, m->dw16, d->dw, v * h, m->f16);
    if (e == cudaSuccess) e = upload_sync(m->db, d->db, v * sizeof(float));
    if (e != cudaSuccess) {
        delete m;
        return failed(e, "copying the MLM head weights to the device", msg, len);
    }
    *out = m;
    return OK;
}

void turbo_cuda_mlm_free(turbo_cuda_mlm *m) {
    if (!m) return;
    Scope scope(m->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    delete m;
}

void turbo_cuda_mlm_work_free(turbo_cuda_mlm_work *w) {
    if (!w) return;
    Scope scope(w->ordinal);
    std::lock_guard<std::mutex> guard(turbo_cuda::capture_lock());
    if (w->stream) cudaStreamDestroy(w->stream);
    delete w;
}

int turbo_cuda_mlm_run(const turbo_cuda_mlm *m, turbo_cuda_mlm_work **work, const turbo_cuda_mlm_run_args *args,
                       char *msg, size_t len) {
    Scope scope(m->ordinal);
    TRY(scope.status(), "cudaSetDevice");
    turbo_cuda_mlm_work *w = *work;
    if (w && w->ordinal != m->ordinal) {
        turbo_cuda_mlm_work_free(w);
        TRY(cudaSetDevice(m->ordinal), "cudaSetDevice");
        w = *work = nullptr;
    }
    if (!w) {
        w = new turbo_cuda_mlm_work();
        w->ordinal = m->ordinal;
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

    const int32_t h = m->hidden, v = m->vocab, rows = args->rows, num_spans = args->num_spans;
    const int32_t chunk_cap = std::min<int32_t>(rows, TOKEN_CHUNK);
    const size_t states_bytes = (size_t)rows * h * sizeof(float);
    const size_t spans_bytes = (size_t)num_spans * 2 * sizeof(int32_t);
    const size_t peaks_bytes = (size_t)num_spans * v * sizeof(float);

    TRY(fit_outside_capture(w->states, states_bytes), "allocating the MLM states");
    TRY(fit_outside_capture(w->normed, states_bytes), "allocating the MLM normed states");
    TRY(fit_outside_capture(w->spans, spans_bytes), "allocating the MLM spans");
    TRY(fit_outside_capture(w->logits, (size_t)chunk_cap * v * sizeof(float)), "allocating the MLM logits");
    TRY(fit_outside_capture(w->peaks, peaks_bytes), "allocating the MLM peaks");
    TRY(fit_outside_capture(w->flags, 2 * sizeof(uint32_t)), "allocating the MLM flags");

    cudaStream_t st = w->stream;
    const uint8_t *active_dev = nullptr;
    if (args->active) {
        TRY(fit_outside_capture(w->active, (size_t)rows * sizeof(uint8_t)), "allocating the MLM active mask");
        TRY(cudaMemcpyAsync(w->active.p, args->active, (size_t)rows * sizeof(uint8_t), cudaMemcpyHostToDevice, st),
            "copying the MLM active mask");
        active_dev = w->active.as<uint8_t>();
    }
    TRY(cudaMemcpyAsync(w->states.p, args->states, states_bytes, cudaMemcpyHostToDevice, st), "copying the MLM states");
    TRY(cudaMemcpyAsync(w->spans.p, args->spans, spans_bytes, cudaMemcpyHostToDevice, st), "copying the MLM spans");
    TRY(cudaMemsetAsync(w->flags.p, 0xff, 2 * sizeof(uint32_t), st), "clearing the MLM flags");
    TRY(cudaMemsetAsync(w->peaks.p, 0, peaks_bytes, st), "clearing the MLM peaks");

    const size_t total_in = (size_t)rows * h;
    const unsigned check_blocks = (unsigned)std::min<size_t>((total_in + 255) / 256, 1024);
    check_states_finite<<<check_blocks, 256, 0, st>>>(w->states.as<float>(), active_dev, rows, h,
                                                      w->flags.as<uint32_t>());
    TRY(cudaGetLastError(), "launching the MLM state check");

    TRY(launch_gemm<true>(m->f16, w->states.as<float>(), m->f16 ? m->tw16.p : m->tw.p, m->tb.as<float>(),
                          w->normed.as<float>(), rows, h, h, st),
        "launching the MLM transform");

    const unsigned ln_blocks = (unsigned)std::min<int32_t>(rows, 65535);
    layer_norm_rows<<<ln_blocks, 256, 0, st>>>(w->normed.as<float>(), active_dev, m->ln_w.as<float>(),
                                               m->ln_b.as<float>(), m->ln_eps, rows, h);
    TRY(cudaGetLastError(), "launching the MLM LayerNorm");

    const dim3 rgrid((unsigned)((v + 255) / 256), (unsigned)std::min<int32_t>(num_spans, 65535));
    for (int32_t m0 = 0; m0 < rows; m0 += TOKEN_CHUNK) {
        const int32_t chunk_m = std::min<int32_t>(TOKEN_CHUNK, rows - m0);
        TRY(launch_gemm<false>(m->f16, w->normed.as<float>() + (size_t)m0 * h, m->f16 ? m->dw16.p : m->dw.p,
                               m->db.as<float>(), w->logits.as<float>(), chunk_m, v, h, st),
            "launching the MLM decoder");
        reduce_spans_relu_max<<<rgrid, 256, 0, st>>>(w->logits.as<float>(), w->spans.as<int32_t>(), num_spans, v, m0,
                                                     chunk_m, w->peaks.as<float>(), w->flags.as<uint32_t>() + 1);
        TRY(cudaGetLastError(), "launching the MLM span pool");
    }

    uint32_t host_flags[2] = {0, 0};
    TRY(cudaMemcpyAsync(args->peaks, w->peaks.p, peaks_bytes, cudaMemcpyDeviceToHost, st), "copying the MLM peaks");
    TRY(cudaMemcpyAsync(host_flags, w->flags.p, sizeof(host_flags), cudaMemcpyDeviceToHost, st),
        "copying the MLM flags");
    TRY(cudaStreamSynchronize(st), "running the MLM head");

    if (host_flags[0] != 0xffffffffu) return NOT_FINITE_STATE;
    if (host_flags[1] != 0xffffffffu) {
        *args->bad_term = (int32_t)host_flags[1];
        return NOT_FINITE_TERM;
    }
    return OK;
}

} /* extern "C" */
