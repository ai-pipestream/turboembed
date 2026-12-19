/* SPDX-License-Identifier: Apache-2.0
 *
 * The BERT encoder's kernels for the levelzero backend, in OpenCL C,
 * compiled to SPIR-V by build.rs and built for the device by its driver:
 * the linear layers, the embedding lookup, LayerNorm, GELU, attention and
 * pooling.
 *
 * The rows of a batch are packed: row r's positions up to its last live
 * token sit one after another with the other rows', from rows[2r] for
 * rows[2r + 1] tokens, so padding past that token is never computed. No
 * output depends on it: attention skips masked keys, and no pooling reads
 * past the last live token. Positions are the row's own column indices.
 *
 * In F32, the arithmetic follows the CPU encoder where the order matters:
 * LayerNorm's mean and variance are summed in F64 and its scale and shift
 * are two F32 operations; mean pooling sums each dimension over the row's
 * positions in order, then scales by 1 / count; the L2 norm is summed in
 * F64 and floored at 1e-12. Softmax runs online over the keys, rescaling
 * as a larger score arrives, which equals subtracting the largest. At
 * FASTEST the linear layers and attention run on the matrix engines from
 * F16 operands with F32 sums, and the LayerNorms after the projections
 * sum in F32 in their epilogues; the rest is as in F32.
 */

#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
/* Products and sums round separately, as on the CPU, unless fma says so. */
#pragma OPENCL FP_CONTRACT OFF

/* Work-items per group for the row kernels. */
#define BLOCK 128

#define POOLING_MEAN 1
#define POOLING_CLS 2
#define POOLING_LAST 3

/* The linear kernel's epilogue. */
#define LINEAR_BIAS 1
#define LINEAR_GELU 2

float gelu(float v) { return 0.5f * v * (1.0f + erf(v * 0.70710678118654752440f)); }

/* GELU for the XMX kernels, which the host calls with it only where they
 * write F16: erf(v / sqrt 2) as v Q(v^2), a least-squares fit for |v| <=
 * 3 sqrt 2, scaled to pass +-1 there so the clamp holds it at +-1 past it;
 * within 4.5e-5 of erf everywhere, far inside an F16 output's rounding.
 * Multiply-adds only, where erf takes an exponential and a division. */
float gelu_f16(float v) {
    const float c = clamp(v, -4.2426406871f, 4.2426406871f), u = c * c;
    return 0.5f * v * (1.0f + clamp(c * fma(fma(fma(fma(fma(fma(fma(fma(1.124930235e-10f, u, -1.075038494e-08f), u, 4.542513633e-07f), u, -1.131040558e-05f), u, 1.874531714e-04f), u, -2.221024817e-03f), u, 1.964596200e-02f), u, -1.327153964e-01f), u, 7.978386872e-01f), -1.0f, 1.0f));
}


/* ---- Linear layers ------------------------------------------------------
 *
 * y[t, o] = sum_i x[t, i] w[o, i] (+ bias[o], then GELU, as flags say), x
 * [tokens, n_in] and w [n_out, n_in] row-major. A split of the terms
 * (group z of n_in / k_len) writes its partial sums to its own [tokens,
 * n_out] slice of y, for the next kernel to add; the epilogue runs only
 * unsplit. Each group of 16 x 16
 * work-items computes a 64 x 64 tile of y, 4 x 4 values each, stepping
 * through n_in 16 at a time with both operands' slices in local memory. */

#define TILE 64
#define STEP 16

__kernel __attribute__((reqd_work_group_size(16, 16, 1))) void linear(__global const float *x,
                                                                    __global const float *w,
                                                                    __global const float *bias,
                                                                    __global float *y, int tokens,
                                                                    int n_out, int n_in, int flags,
                                                                    int k_len) {
    __local float xs[STEP][TILE + 1];
    __local float ws[STEP][TILE + 1];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const int tid = ty * 16 + tx;
    const int t0 = get_group_id(1) * TILE, o0 = get_group_id(0) * TILE;
    const int k_start = get_group_id(2) * k_len, k_end = min(n_in, k_start + k_len);
    y += (size_t)get_group_id(2) * tokens * n_out;
    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int k0 = k_start; k0 < k_end; k0 += STEP) {
        for (int e = tid; e < TILE * STEP; e += 256) {
            const int r = e / STEP, c = e % STEP;
            const int t = t0 + r, o = o0 + r, k = k0 + c;
            xs[c][r] = t < tokens && k < k_end ? x[(size_t)t * n_in + k] : 0.0f;
            ws[c][r] = o < n_out && k < k_end ? w[(size_t)o * n_in + k] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = 0; kk < STEP; kk++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) a[i] = xs[kk][ty + 16 * i];
            for (int j = 0; j < 4; j++) b[j] = ws[kk][tx + 16 * j];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        const int t = t0 + ty + 16 * i;
        if (t >= tokens) continue;
        for (int j = 0; j < 4; j++) {
            const int o = o0 + tx + 16 * j;
            if (o >= n_out) continue;
            float v = acc[i][j];
            if (flags & LINEAR_BIAS) v = v + bias[o];
            if (flags & LINEAR_GELU) v = gelu(v);
            y[(size_t)t * n_out + o] = v;
        }
    }
}

/* The same in F32 by sub-group: 16 lanes compute 8 tokens by 64 outputs,
 * each lane four outputs 16 apart, 16 terms at a time: a block read gives
 * each lane one term of a token's row, which a shuffle hands to every
 * lane, and each lane reads its outputs' weights itself. n_in is a
 * multiple of 16; the split of the terms is as in linear. */

__attribute__((overloadable)) float intel_sub_group_shuffle(float x, uint c);
__attribute__((overloadable)) uint intel_sub_group_block_read(const __global uint *p);

#define SG_T 8
#define SG_N 64

__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, 1, 1))) void
linear_sg(__global const float *x, __global const float *w, __global const float *bias, __global float *y,
          int tokens, int n_out, int n_in, int flags, int k_len) {
    const int lane = get_sub_group_local_id();
    const int o0 = get_group_id(0) * SG_N, t0 = get_group_id(1) * SG_T;
    x += get_group_id(2) * k_len;
    w += get_group_id(2) * k_len;
    y += (size_t)get_group_id(2) * tokens * n_out;
    float acc[SG_T][4];
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < SG_T; m++)
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) acc[m][j] = 0.0f;
    __global const float *wr[4];
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++)
        wr[j] = w + (size_t)min(o0 + 16 * j + lane, n_out - 1) * n_in;
    for (int k0 = 0; k0 < k_len; k0 += 16) {
        float a[SG_T];
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < SG_T; m++) {
            const int t = t0 + m;
            a[m] = t < tokens ? as_float(intel_sub_group_block_read((__global const uint *)(x + (size_t)t * n_in + k0)))
                              : 0.0f;
        }
        float16 b[4];
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) b[j] = vload16(0, wr[j] + k0);
        __attribute__((opencl_unroll_hint)) for (int kk = 0; kk < 16; kk++) {
            __attribute__((opencl_unroll_hint)) for (int m = 0; m < SG_T; m++) {
                const float am = intel_sub_group_shuffle(a[m], kk);
                __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) acc[m][j] = fma(am, b[j][kk], acc[m][j]);
            }
        }
    }
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) {
        const int o = o0 + 16 * j + lane;
        if (o >= n_out) continue;
        const float bo = flags & LINEAR_BIAS ? bias[o] : 0.0f;
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < SG_T; m++) {
            const int t = t0 + m;
            if (t >= tokens) continue;
            float v = acc[m][j];
            if (flags & LINEAR_BIAS) v = v + bo;
            if (flags & LINEAR_GELU) v = gelu(v);
            y[(size_t)t * n_out + o] = v;
        }
    }
}

/* The same for a handful of tokens, 8 at most: a group of GV sub-groups
 * computes 8 tokens by 32 outputs, each summing its own k_sub of the
 * terms, and the sums meet in local memory. */
#define GV 8
__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * GV, 1, 1))) void
linear_gemv(__global const float *x, __global const float *w, __global const float *bias, __global float *y,
            int tokens, int n_out, int n_in, int flags, int k_len, int k_sub) {
    __local float part[GV][2][8][16];
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int o0 = get_group_id(0) * 32;
    x += get_group_id(2) * k_len + sg * k_sub;
    w += get_group_id(2) * k_len + sg * k_sub;
    y += (size_t)get_group_id(2) * tokens * n_out;
    float acc[8][2];
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) acc[m][0] = acc[m][1] = 0.0f;
    __global const float *w0 = w + (size_t)min(o0 + lane, n_out - 1) * n_in;
    __global const float *w1 = w + (size_t)min(o0 + 16 + lane, n_out - 1) * n_in;
    if (sg * k_sub < k_len) {
        for (int k0 = 0; k0 < k_sub; k0 += 16) {
            float a[8];
            __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) a[m] =
                m < tokens ? as_float(intel_sub_group_block_read((__global const uint *)(x + (size_t)m * n_in + k0))) : 0.0f;
            const float16 b0 = vload16(0, w0 + k0), b1 = vload16(0, w1 + k0);
            __attribute__((opencl_unroll_hint)) for (int kk = 0; kk < 16; kk++) {
                __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {
                    const float am = intel_sub_group_shuffle(a[m], kk);
                    acc[m][0] = fma(am, b0[kk], acc[m][0]);
                    acc[m][1] = fma(am, b1[kk], acc[m][1]);
                }
            }
        }
    }
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {
        part[sg][0][m][lane] = acc[m][0];
        part[sg][1][m][lane] = acc[m][1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    /* Sub-group g finishes token g. */
    if (sg >= tokens) return;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++) {
        const int o = o0 + j * 16 + lane;
        if (o >= n_out) continue;
        float v = part[0][j][sg][lane];
        __attribute__((opencl_unroll_hint)) for (int s = 1; s < GV; s++) v = v + part[s][j][sg][lane];
        if (flags & LINEAR_BIAS) v = v + bias[o];
        if (flags & LINEAR_GELU) v = gelu(v);
        y[(size_t)sg * n_out + o] = v;
    }
}

/* The same in F32 from weights transposed to wt [n_in, n_out], for more
 * than a handful of tokens: a sub-group computes 8 tokens by 32 outputs,
 * a lane each two outputs 16 apart, 16 terms a step. A 2D block read gives
 * each lane its outputs' 16 weights, and each token's 16 terms are one
 * load the whole sub-group shares, so every multiply-add takes its token's
 * term as a scalar operand. A group of 4 x 2 sub-groups computes 32
 * tokens by 64 outputs, sharing its rows of x and wt in cache. The sums
 * are never split: each output adds its products in term order. n_in is
 * a multiple of 16, n_out of 32, and wt 64-byte aligned. */

__attribute__((overloadable)) void intel_sub_group_2d_block_read_32b_16r16x1c(__global void *base, int width,
                                                                              int height, int pitch, int2 coord,
                                                                              __private uint *dst);

#define SGEMM_TM 8
#define SGEMM_TN 32
#define SGEMM_WM 4
#define SGEMM_WN 2

__kernel __attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * SGEMM_WM * SGEMM_WN, 1, 1))) void
linear_sgemm(__global const float *x, __global const float *wt, __global const float *bias, __global float *y,
             int tokens, int n_out, int n_in, int flags) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int o0 = (get_group_id(0) * SGEMM_WN + sg % SGEMM_WN) * SGEMM_TN;
    const int t0 = (get_group_id(1) * SGEMM_WM + sg / SGEMM_WN) * SGEMM_TM;
    if (o0 >= n_out || t0 >= tokens) return;
    float acc[SGEMM_TM][2];
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < SGEMM_TM; m++) acc[m][0] = acc[m][1] = 0.0f;
    __global const float *xr[SGEMM_TM];
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < SGEMM_TM; m++)
        xr[m] = x + (size_t)min(t0 + m, tokens - 1) * n_in;
    for (int k = 0; k < n_in; k += 16) {
        float16 a[SGEMM_TM];
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < SGEMM_TM; m++) a[m] = vload16(0, xr[m] + k);
        float b[2][16];
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++)
            intel_sub_group_2d_block_read_32b_16r16x1c((__global void *)wt, n_out * 4, n_in, n_out * 4,
                                                       (int2)(o0 + 16 * j, k), (__private uint *)b[j]);
        __attribute__((opencl_unroll_hint)) for (int kk = 0; kk < 16; kk++)
            __attribute__((opencl_unroll_hint)) for (int m = 0; m < SGEMM_TM; m++)
                __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++) acc[m][j] =
                    fma(a[m][kk], b[j][kk], acc[m][j]);
    }
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++) {
        const int o = o0 + 16 * j + lane;
        const float bo = flags & LINEAR_BIAS ? bias[o] : 0.0f;
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < SGEMM_TM; m++) {
            const int t = t0 + m;
            if (t >= tokens) break;
            float v = acc[m][j];
            if (flags & LINEAR_BIAS) v = v + bo;
            if (flags & LINEAR_GELU) v = gelu(v);
            y[(size_t)t * n_out + o] = v;
        }
    }
}

/* The linear layers at FASTEST, on the matrix engines (XMX,
 * cl_intel_subgroup_matrix_multiply_accumulate): the same y, from F16
 * activations and F16 weights transposed to wt [n_in, n_out], with F32
 * sums, written as F32 or F16. A product takes 8 x 16 of A (a lane per
 * term, 8 tokens' values each) times 16 x 16 of B (a lane per output, its
 * 16 terms in pairs) into 8 x 16 sums (a lane per output, 8 tokens each).
 *
 * Both operands arrive by 2D block reads (cl_intel_subgroup_2d_block_io),
 * already in the product's layout: A as rows of x, B through the read's
 * VNNI transform, which pairs two rows of wt in each lane. A read past the
 * last token gives zeros and a write past it is dropped, so a tile needs
 * no bounds of its own. n_in and n_out are multiples of 32, and the
 * buffers 64-byte aligned.
 *
 * A sub-group computes TM tokens by TN outputs, 32 terms a step; a group
 * of WM x WN sub-groups computes a TM * WM by TN * WN tile, so the group's
 * sub-groups read the same rows of x and wt from cache. The sums are never
 * split, so each output is summed in one order at every batch size. */

__attribute__((overloadable)) float8 intel_sub_group_f16_f16_matrix_mad_k16(short8 a, int8 b, float8 acc);
__attribute__((overloadable)) void intel_sub_group_2d_block_read_16b_8r16x2c(__global void *base, int width,
                                                                             int height, int pitch, int2 coord,
                                                                             __private ushort *dst);
__attribute__((overloadable)) void intel_sub_group_2d_block_read_16b_16r16x2c(__global void *base, int width,
                                                                              int height, int pitch, int2 coord,
                                                                              __private ushort *dst);
__attribute__((overloadable)) void intel_sub_group_2d_block_read_transform_16b_32r16x1c(__global void *base,
                                                                                        int width, int height,
                                                                                        int pitch, int2 coord,
                                                                                        __private uint *dst);
__attribute__((overloadable)) void intel_sub_group_2d_block_write_32b_8r16x1c(__global void *base, int width,
                                                                              int height, int pitch, int2 coord,
                                                                              __private uint *src);
__attribute__((overloadable)) void intel_sub_group_2d_block_write_16b_8r16x1c(__global void *base, int width,
                                                                              int height, int pitch, int2 coord,
                                                                              __private ushort *src);

/* A's two k-halves for 8 or 16 tokens: a 2D read of 8 or 16 rows by two
 * 16-term blocks, block by block, 8 rows a short8. A LINEAR_DPAS instance
 * names the one for its TM. */
#define DPAS_READ_A8(x, w, h, k, t, a)                                                                              \
    do {                                                                                                            \
        short8 r_[2];                                                                                               \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)(x), w, h, w, (int2)(k, t), (__private ushort *)r_); \
        a[0][0] = r_[0];                                                                                            \
        a[1][0] = r_[1];                                                                                            \
    } while (0)
#define DPAS_READ_A16(x, w, h, k, t, a, i)                                                                          \
    do {                                                                                                            \
        short8 r_[4];                                                                                               \
        intel_sub_group_2d_block_read_16b_16r16x2c((__global void *)(x), w, h, w, (int2)(k, t), (__private ushort *)r_); \
        a[0][i] = r_[0];                                                                                            \
        a[0][i + 1] = r_[1];                                                                                        \
        a[1][i] = r_[2];                                                                                            \
        a[1][i + 1] = r_[3];                                                                                        \
    } while (0)

#define DPAS_READ_A_16(x, w, h, k, t, a) DPAS_READ_A16(x, w, h, k, t, a, 0)
#define DPAS_READ_A_8(x, w, h, k, t, a) DPAS_READ_A8(x, w, h, k, t, a)

#define DPAS_STORE_F32(y, n_out, tokens, o, t, v)                                                                   \
    intel_sub_group_2d_block_write_32b_8r16x1c((__global void *)(y), (n_out) * 4, tokens, (n_out) * 4, (int2)(o, t), \
                                               (__private uint *)&(v))
#define DPAS_STORE_F16(y, n_out, tokens, o, t, v)                                                                   \
    do {                                                                                                            \
        ushort8 h_ = as_ushort8(convert_half8(v));                                                                  \
        intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)(y), (n_out) * 2, tokens, (n_out) * 2,          \
                                                   (int2)(o, t), (__private ushort *)&h_);                          \
    } while (0)

#define LINEAR_DPAS(NAME, TM, TN, WM, WN, READ_A, Y, STORE)                                                         \
    __kernel __attribute__((intel_reqd_sub_group_size(16)))                                                         \
    __attribute__((reqd_work_group_size(16 * (WM) * (WN), 1, 1))) void                                              \
    NAME(__global const half *x, __global const half *wt, __global const float *bias, __global Y *y, int tokens,    \
         int n_out, int n_in, int flags) {                                                                          \
        const int sg = get_sub_group_id(), lane = get_sub_group_local_id();                                         \
        const int o0 = (get_group_id(0) * (WN) + sg % (WN)) * (TN);                                                 \
        const int t0 = (get_group_id(1) * (WM) + sg / (WN)) * (TM);                                                 \
        if (o0 >= n_out || t0 >= tokens) return;                                                                    \
        float8 acc[(TM) / 8][(TN) / 16];                                                                            \
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++)                                      \
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) acc[i][j] = (float8)(0.0f);     \
        for (int k = 0; k < n_in; k += 32) {                                                                        \
            short8 a[2][(TM) / 8];                                                                                  \
            int8 b[2][(TN) / 16];                                                                                   \
            READ_A(x, n_in * 2, tokens, k, t0, a);                                                                  \
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) {                               \
                int8 r[2];                                                                                          \
                intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void *)wt, n_out * 2, n_in,          \
                                                                     n_out * 2, (int2)(o0 + 16 * j, k),             \
                                                                     (__private uint *)r);                          \
                b[0][j] = r[0];                                                                                     \
                b[1][j] = r[1];                                                                                     \
            }                                                                                                       \
            __attribute__((opencl_unroll_hint)) for (int h = 0; h < 2; h++)                                         \
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++)                              \
                    __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) acc[i][j] =             \
                        intel_sub_group_f16_f16_matrix_mad_k16(a[h][i], b[h][j], acc[i][j]);                        \
        }                                                                                                           \
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) {                                   \
            const float bo = flags & LINEAR_BIAS ? bias[o0 + 16 * j + lane] : 0.0f;                                 \
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++) {                                \
                float8 v = acc[i][j];                                                                               \
                __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {                                   \
                    if (flags & LINEAR_BIAS) v[m] = v[m] + bo;                                                      \
                    if (flags & LINEAR_GELU) v[m] = gelu_f16(v[m]);                                                 \
                }                                                                                                   \
                STORE(y, n_out, tokens, o0 + 16 * j, t0 + 8 * i, v);                                                \
            }                                                                                                       \
        }                                                                                                           \
    }

/* A group of 8 x 2 sub-groups of 16 tokens by 32 outputs; and for at most
 * 8 tokens, 1 x 4 sub-groups of 8 by 32. */
LINEAR_DPAS(linear_dpas, 16, 32, 8, 2, DPAS_READ_A_16, float, DPAS_STORE_F32)
LINEAR_DPAS(linear_dpas_to_half, 16, 32, 8, 2, DPAS_READ_A_16, half, DPAS_STORE_F16)
LINEAR_DPAS(linear_dpas_few, 8, 32, 1, 4, DPAS_READ_A_8, float, DPAS_STORE_F32)
LINEAR_DPAS(linear_dpas_few_to_half, 8, 32, 1, 4, DPAS_READ_A_8, half, DPAS_STORE_F16)

/* For the wide models (a hidden width of 768 or more, encoder/mod.rs's
 * WIDE_HIDDEN), a sub-group computes 32 tokens by 64 outputs, a group 4 x 1
 * sub-groups: twice the products for each byte read, in the large register
 * file the driver's compiler gives the kernel. */
#define DPAS_READ_A_32(x, w, h, k, t, a)                                                                            \
    do {                                                                                                            \
        DPAS_READ_A16(x, w, h, k, t, a, 0);                                                                         \
        DPAS_READ_A16(x, w, h, k, (t) + 16, a, 2);                                                                  \
    } while (0)
LINEAR_DPAS(linear_dpas_32x64, 32, 64, 4, 1, DPAS_READ_A_32, float, DPAS_STORE_F32)
LINEAR_DPAS(linear_dpas_32x64_to_half, 32, 64, 4, 1, DPAS_READ_A_32, half, DPAS_STORE_F16)

/* The attention output and the feed-forward output at FASTEST, with the
 * LayerNorm after them: xh = LayerNorm(xh + (y + bias)) as add_layer_norm,
 * the residual stream in F16, y = act . wt as in LINEAR_DPAS with n_out =
 * hidden; and the same in F32 to x where that is given, for the pooling
 * after the last layer.
 * A sub-group computes TM tokens by TN outputs. A group has hidden / TN
 * sub-groups for each of its blocks of TM tokens, up to DPAS_LN_BLOCKS, so
 * it holds whole rows, the rows' sums meet in local memory, and each block
 * after the first reads its columns' weights from cache. The sums are F32,
 * each row's in one order whatever the blocks. hidden / TN times the
 * blocks is at most DPAS_LN_SUBGROUPS. */

__attribute__((overloadable)) void intel_sub_group_2d_block_read_16b_8r16x1c(__global void *base, int width,
                                                                             int height, int pitch, int2 coord,
                                                                             __private ushort *dst);
__attribute__((overloadable)) void intel_sub_group_2d_block_read_32b_8r16x1c(__global void *base, int width,
                                                                             int height, int pitch, int2 coord,
                                                                             __private uint *dst);

#define DPAS_LN_SUBGROUPS 64
#define DPAS_LN_BLOCKS 4

/* The sum over a sub-group's lanes of each of v's 8 values. */
float8 sub_group_sum8(float8 v) {
    float8 s;
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) s[m] = sub_group_reduce_add(v[m]);
    return s;
}

/* LINEAR_DPAS_LN's epilogue, which the one-kernel feed-forward block shares:
 * the residual and bias added to acc, then the rows' LayerNorm, to xh and,
 * where given, x. */
#define DPAS_LN_EPILOGUE(TM, TN)                                                                                     \
        /* The residual and the bias, then each row's mean. */                                                      \
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) {                                    \
            const float bo = bias[o0 + 16 * j + lane];                                                              \
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++) {                                \
                ushort8 r;                                                                                          \
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)xh, hidden * 2, tokens, hidden * 2,      \
                                                          (int2)(o0 + 16 * j, t0 + 8 * i), (__private ushort *)&r); \
                acc[i][j] = convert_float8(as_half8(r)) + (acc[i][j] + bo);                                         \
            }                                                                                                       \
        }                                                                                                           \
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++) {                                    \
            float8 t = acc[i][0];                                                                                   \
            __attribute__((opencl_unroll_hint)) for (int j = 1; j < (TN) / 16; j++) t += acc[i][j];                 \
            const float8 s = sub_group_sum8(t);                                                                     \
            if (lane == 0) vstore8(s, 0, &part[col][row + 8 * i]);                                                  \
        }                                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
        if (lid < rows) {                                                                                           \
            float s = 0.0f;                                                                                         \
            for (int g = 0; g < cols; g++) s += part[g][lid];                                                       \
            mean[lid] = s / hidden;                                                                                 \
        }                                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
        /* The biased variance about it. */                                                                         \
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++) {                                    \
            const float8 mu = vload8(0, &mean[row + 8 * i]);                                                        \
            float8 d = (float8)(0.0f);                                                                              \
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) {                               \
                const float8 dj = acc[i][j] - mu;                                                                   \
                d += dj * dj;                                                                                       \
            }                                                                                                       \
            const float8 s = sub_group_sum8(d);                                                                     \
            if (lane == 0) vstore8(s, 0, &part[col][row + 8 * i]);                                                  \
        }                                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
        if (lid < rows) {                                                                                           \
            float s = 0.0f;                                                                                         \
            for (int g = 0; g < cols; g++) s += part[g][lid];                                                       \
            inv[lid] = 1.0f / sqrt(s / hidden + eps);                                                               \
        }                                                                                                           \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                               \
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) {                                    \
            const int o = o0 + 16 * j;                                                                              \
            const float w = ln_w[o + lane], sh = ln_b[o + lane];                                                    \
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++) {                                \
                float8 y = (acc[i][j] - vload8(0, &mean[row + 8 * i])) * vload8(0, &inv[row + 8 * i]) * w + sh;     \
                if (x) DPAS_STORE_F32(x, hidden, tokens, o, t0 + 8 * i, y);                                         \
                DPAS_STORE_F16(xh, hidden, tokens, o, t0 + 8 * i, y);                                               \
            }                                                                                                       \
        }

#define LINEAR_DPAS_LN(NAME, TM, TN)                                                                               \
    __kernel __attribute__((intel_reqd_sub_group_size(16))) void NAME(                                              \
        __global const half *act, __global const half *wt, __global const float *bias, __global float *x,           \
        __global half *xh, __global const float *ln_w, __global const float *ln_b, float eps, int tokens,           \
        int hidden, int n_in) {                                                                                     \
        __local float part[DPAS_LN_SUBGROUPS][DPAS_LN_BLOCKS * (TM)];                                               \
        __local float mean[DPAS_LN_BLOCKS * (TM)], inv[DPAS_LN_BLOCKS * (TM)];                                      \
        const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);                  \
        const int cols = hidden / (TN), blocks = get_num_sub_groups() / cols;                                      \
        const int col = sg % cols, row = sg / cols * (TM), rows = blocks * (TM);                                    \
        const int o0 = col * (TN), t0 = get_group_id(0) * rows + row;                                              \
        float8 acc[(TM) / 8][(TN) / 16];                                                                           \
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++)                                     \
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) acc[i][j] = (float8)(0.0f);    \
        for (int k = 0; k < n_in; k += 32) {                                                                        \
            short8 a[2][(TM) / 8];                                                                                  \
            int8 b[2][(TN) / 16];                                                                                  \
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i += 2)                               \
                DPAS_READ_A16(act, n_in * 2, tokens, k, t0 + 8 * i, a, i);                                          \
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) {                              \
                int8 r[2];                                                                                          \
                intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void *)wt, hidden * 2, n_in,         \
                                                                     hidden * 2, (int2)(o0 + 16 * j, k),            \
                                                                     (__private uint *)r);                          \
                b[0][j] = r[0];                                                                                     \
                b[1][j] = r[1];                                                                                     \
            }                                                                                                       \
            __attribute__((opencl_unroll_hint)) for (int h = 0; h < 2; h++)                                         \
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < (TM) / 8; i++)                              \
                    __attribute__((opencl_unroll_hint)) for (int j = 0; j < (TN) / 16; j++) acc[i][j] =            \
                        intel_sub_group_f16_f16_matrix_mad_k16(a[h][i], b[h][j], acc[i][j]);                        \
        }                                                                                                           \
        DPAS_LN_EPILOGUE(TM, TN);                                                                                  \
    }

LINEAR_DPAS_LN(linear_dpas_layer_norm, 16, 32)
/* The wide models' instance: 32 tokens by 64 outputs a sub-group. */
LINEAR_DPAS_LN(linear_dpas_layer_norm_32x64, 32, 64)

__attribute__((overloadable)) ushort8 intel_sub_group_block_read_us8(const __local ushort *p);
__attribute__((overloadable)) void intel_sub_group_block_write_us8(__local ushort *p, ushort8 v);

#define MLP_TM 16
#define MLP_ROWS (DPAS_LN_BLOCKS * MLP_TM)
/* The whole feed-forward block at FASTEST in one kernel: xh = LayerNorm(xh
 * + (GELU(xh w1t + b1) w2t + bias)), laid out as LINEAR_DPAS_LN, its middle
 * in local memory, never in global memory. The group works through the
 * intermediate width hidden columns at a time: each sub-group computes its
 * block's tokens by 32 of them (the same products, GELU and F16 rounding
 * as LINEAR_DPAS), writes them to hs in the layout a DPAS A operand reads
 * with one block read, [column / 16][row][16], and after a barrier adds
 * their products with w2t into its outputs, as LINEAR_DPAS_LN sums its
 * terms in order; then the epilogue is LINEAR_DPAS_LN's. So a row's bits
 * are the two kernels'. hs holds blocks * 16 * hidden halves; the
 * intermediate width is a multiple of hidden. */
__kernel __attribute__((intel_reqd_sub_group_size(16))) void linear_dpas_mlp(
    __global const half *w1t, __global const float *b1, __global const half *w2t, __global const float *bias,
    __global float *x, __global half *xh, __global const float *ln_w, __global const float *ln_b, float eps,
    int tokens, int hidden, int inter, __local ushort *hs) {
    const int TM = MLP_TM;
    __local float part[DPAS_LN_SUBGROUPS][MLP_ROWS];
    __local float mean[MLP_ROWS], inv[MLP_ROWS];
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
    const int cols = hidden / 32, blocks = get_num_sub_groups() / cols;
    const int col = sg % cols, row = sg / cols * TM, rows = blocks * TM;
    const int o0 = col * 32, t0 = get_group_id(0) * rows + row;
    const int ic = hidden;
    float8 acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (int c0 = 0; c0 < inter; c0 += ic) {
        /* The chunk's middle: this sub-group's 16 tokens by 32 of its columns. */
        float8 h[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        for (int k = 0; k < hidden; k += 32) {
            short8 a[2][2];
            DPAS_READ_A16(xh, hidden * 2, tokens, k, t0, a, 0);
            int8 b[2][2];
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++) {
                int8 r[2];
                intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void *)w1t, inter * 2, hidden, inter * 2,
                                                                     (int2)(c0 + o0 + 16 * j, k), (__private uint *)r);
                b[0][j] = r[0];
                b[1][j] = r[1];
            }
            __attribute__((opencl_unroll_hint)) for (int hh = 0; hh < 2; hh++)
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < 2; i++)
                    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++)
                        h[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[hh][i], b[hh][j], h[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE); /* the previous chunk's middle is read */
        __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++) {
            const float bo = b1[c0 + o0 + 16 * j + lane];
            __attribute__((opencl_unroll_hint)) for (int i = 0; i < 2; i++) {
                float8 v = h[i][j];
                __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) v[m] = gelu_f16(v[m] + bo);
                intel_sub_group_block_write_us8(hs + (((o0 + 16 * j) / 16) * rows + row + 8 * i) * 16,
                                                as_ushort8(convert_half8(v)));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        /* This sub-group's 32 outputs from the chunk's middle. */
        for (int k = 0; k < ic; k += 32) {
            short8 a[2][2];
            __attribute__((opencl_unroll_hint)) for (int hh = 0; hh < 2; hh++)
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < 2; i++)
                    a[hh][i] = as_short8(intel_sub_group_block_read_us8(hs + ((k / 16 + hh) * rows + row + 8 * i) * 16));
            int8 b[2][2];
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++) {
                int8 r[2];
                intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void *)w2t, hidden * 2, inter, hidden * 2,
                                                                     (int2)(o0 + 16 * j, c0 + k), (__private uint *)r);
                b[0][j] = r[0];
                b[1][j] = r[1];
            }
            __attribute__((opencl_unroll_hint)) for (int hh = 0; hh < 2; hh++)
                __attribute__((opencl_unroll_hint)) for (int i = 0; i < 2; i++)
                    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 2; j++)
                        acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(a[hh][i], b[hh][j], acc[i][j]);
        }
    }
    DPAS_LN_EPILOGUE(TM, 32);
}

/* ---- Rows ---------------------------------------------------------------- */

/* Rows run a sub-group a token, ROWS tokens a group, so the LayerNorm's
 * sums are sub-group reductions with no barrier. */
#define ROWS 8

/* row = (row - mean) / sqrt(var + eps) * w + b, with the mean, then the
 * biased variance about it, summed in F32 by one sub-group; and the same
 * in F16 to half_row where that is given. Each lane touches only the columns it
 * wrote, so nothing need be waited for before this. */
void layer_norm_row(__global float *row, int n, __global const float *w, __global const float *b, float eps,
                    __global half *half_row) {
    const int lane = get_sub_group_local_id();
    float s = 0;
    for (int d = lane; d < n; d += 16) s += row[d];
    const float mean = sub_group_reduce_add(s) / n;
    float v = 0;
    for (int d = lane; d < n; d += 16) {
        const float c = row[d] - mean;
        v += c * c;
    }
    const float var = sub_group_reduce_add(v) / n;
    const float inv = 1.0f / sqrt(var + eps);
    for (int d = lane; d < n; d += 16) {
        const float xn = (float)((row[d] - mean) * inv);
        const float y = xn * w[d] + b[d];
        row[d] = y;
        if (half_row) half_row[d] = convert_half(y);
    }
}

/* One sub-group per packed token: word + position + type, then LayerNorm;
 * and the token's mask entry. ids, positions, types (when has_types is set;
 * else every type is 0) and mask are packed by the host into memory the
 * device reads directly, with the row table, which the first tokens copy
 * to device memory for the kernels after this one. At FASTEST xh takes
 * the rows in F16 as well, for the linear layers. */
__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * ROWS, 1, 1))) void
embed_layer_norm(__global const int *ids, __global const int *positions, __global const int *types, int has_types,
                 __global const int *mask, __global const int *rows, int batch, __global const float *word,
                 __global const float *position, __global const float *type, __global const float *ln_w,
                 __global const float *ln_b, float eps, int hidden, __global float *x, __global int *packed_mask,
                 __global int *device_rows, int tokens, __global half *xh) {
    const int t = get_group_id(0) * ROWS + get_sub_group_id();
    if (t >= tokens) return;
    const int lane = get_sub_group_local_id();
    __global const float *wr = word + (size_t)ids[t] * hidden;
    __global const float *pr = position + (size_t)positions[t] * hidden;
    __global const float *tr = type + (size_t)(has_types ? types[t] : 0) * hidden;
    __global float *row = x + (size_t)t * hidden;
    for (int d = lane; d < hidden; d += 16) row[d] = wr[d] + pr[d] + tr[d];
    if (lane == 0) packed_mask[t] = mask[t];
    if (t < batch && lane < 2) device_rows[2 * t + lane] = rows[2 * t + lane];
    layer_norm_row(row, hidden, ln_w, ln_b, eps, xh ? xh + (size_t)t * hidden : 0);
}

/* x = LayerNorm(x + (y + bias)), one sub-group per packed token. y is the
 * sum of parts partial sums, each [tokens, hidden], one after another. */
__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * ROWS, 1, 1))) void
add_layer_norm(__global float *x, __global const float *y, __global const float *bias, __global const float *ln_w,
               __global const float *ln_b, float eps, int hidden, int parts, int tokens, __global half *xh) {
    const int t = get_group_id(0) * ROWS + get_sub_group_id();
    if (t >= tokens) return;
    const int lane = get_sub_group_local_id();
    const size_t part = (size_t)tokens * hidden;
    __global float *row = x + (size_t)t * hidden;
    __global const float *yr = y + (size_t)t * hidden;
    for (int d = lane; d < hidden; d += 16) {
        float sum = yr[d];
        for (int p = 1; p < parts; p++) sum = sum + yr[p * part + d];
        row[d] = row[d] + (sum + bias[d]);
    }
    layer_norm_row(row, hidden, ln_w, ln_b, eps, xh ? xh + (size_t)t * hidden : 0);
}

/* add_layer_norm for a hidden width that is a multiple of 64, up to
 * 16 * 64: each lane holds its columns of the row in registers, four at a
 * time, so the row is read once from memory and written once, where
 * add_layer_norm reads it back for each of its three passes. The same
 * F32 arithmetic for each element, with the sums taken four columns at a
 * time. With parts 0, y already holds the sum with the residual and the
 * bias added, and x is only written: x = LayerNorm(y). */
#define LN_V4_MOST 16
__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * ROWS, 1, 1))) void
add_layer_norm_v4(__global float *x, __global const float *y, __global const float *bias,
                  __global const float *ln_w, __global const float *ln_b, float eps, int hidden, int parts,
                  int tokens, __global half *xh) {
    const int t = get_group_id(0) * ROWS + get_sub_group_id();
    if (t >= tokens) return;
    const int lane = get_sub_group_local_id();
    const int steps = hidden / 64;
    const size_t part = (size_t)tokens * hidden;
    __global float *row = x + (size_t)t * hidden;
    __global const float *yr = y + (size_t)t * hidden;
    float4 v[LN_V4_MOST];
    float s = 0;
    __attribute__((opencl_unroll_hint(LN_V4_MOST))) for (int j = 0; j < LN_V4_MOST; j++) {
        if (j >= steps) continue;
        const int at = j * 16 + lane;
        float4 r = vload4(at, yr);
        if (parts) {
            for (int p = 1; p < parts; p++) r = r + vload4(at, yr + p * part);
            r = vload4(at, row) + (r + vload4(at, bias));
        }
        v[j] = r;
        s += r.x + r.y + r.z + r.w;
    }
    const float mean = sub_group_reduce_add(s) / hidden;
    float var = 0;
    __attribute__((opencl_unroll_hint(LN_V4_MOST))) for (int j = 0; j < LN_V4_MOST; j++) {
        if (j >= steps) continue;
        const float cx = v[j].x - mean, cy = v[j].y - mean, cz = v[j].z - mean, cw = v[j].w - mean;
        var += cx * cx + cy * cy + cz * cz + cw * cw;
    }
    const float inv = 1.0f / sqrt(sub_group_reduce_add(var) / hidden + eps);
    __global half *hr = xh ? xh + (size_t)t * hidden : 0;
    __attribute__((opencl_unroll_hint(LN_V4_MOST))) for (int j = 0; j < LN_V4_MOST; j++) {
        if (j >= steps) continue;
        const int at = j * 16 + lane;
        const float4 xn = (float4)((float)((v[j].x - mean) * inv), (float)((v[j].y - mean) * inv),
                                   (float)((v[j].z - mean) * inv), (float)((v[j].w - mean) * inv));
        const float4 o = xn * vload4(at, ln_w) + vload4(at, ln_b);
        vstore4(o, at, row);
        if (hr) vstore_half4(o, at, hr);
    }
}

/* The same two kernels for few tokens, where a sub-group's serial walk
 * of a row is the run's latency: a group of BLOCK work-items per token,
 * with group reductions. */

void layer_norm_row_group(__global float *row, int n, __global const float *w, __global const float *b, float eps,
                          __global half *half_row) {
    const int lid = get_local_id(0);
    float s = 0;
    for (int d = lid; d < n; d += BLOCK) s += row[d];
    const float mean = work_group_reduce_add(s) / n;
    float v = 0;
    for (int d = lid; d < n; d += BLOCK) {
        const float c = row[d] - mean;
        v += c * c;
    }
    const float var = work_group_reduce_add(v) / n;
    const float inv = 1.0f / sqrt(var + eps);
    for (int d = lid; d < n; d += BLOCK) {
        const float xn = (float)((row[d] - mean) * inv);
        const float v = xn * w[d] + b[d];
        row[d] = v;
        if (half_row) half_row[d] = convert_half(v);
    }
}

__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void embed_layer_norm_group(
    __global const int *ids, __global const int *positions, __global const int *types, int has_types,
    __global const int *mask, __global const int *rows, int batch, __global const float *word,
    __global const float *position, __global const float *type, __global const float *ln_w,
    __global const float *ln_b, float eps, int hidden, __global float *x, __global int *packed_mask,
    __global int *device_rows, int tokens, __global half *xh) {
    const int t = get_group_id(0);
    __global const float *wr = word + (size_t)ids[t] * hidden;
    __global const float *pr = position + (size_t)positions[t] * hidden;
    __global const float *tr = type + (size_t)(has_types ? types[t] : 0) * hidden;
    __global float *row = x + (size_t)t * hidden;
    for (int d = get_local_id(0); d < hidden; d += BLOCK) row[d] = wr[d] + pr[d] + tr[d];
    if (get_local_id(0) == 0) packed_mask[t] = mask[t];
    if (t < batch && get_local_id(0) < 2) device_rows[2 * t + get_local_id(0)] = rows[2 * t + get_local_id(0)];
    layer_norm_row_group(row, hidden, ln_w, ln_b, eps, xh ? xh + (size_t)t * hidden : 0);
}

__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void add_layer_norm_group(
    __global float *x, __global const float *y, __global const float *bias, __global const float *ln_w,
    __global const float *ln_b, float eps, int hidden, int parts, int tokens, __global half *xh) {
    const size_t t = get_group_id(0);
    const size_t part = (size_t)tokens * hidden;
    __global float *row = x + t * hidden;
    __global const float *yr = y + t * hidden;
    for (int d = get_local_id(0); d < hidden; d += BLOCK) {
        float sum = yr[d];
        for (int p = 1; p < parts; p++) sum = sum + yr[p * part + d];
        row[d] = row[d] + (sum + bias[d]);
    }
    layer_norm_row_group(row, hidden, ln_w, ln_b, eps, xh ? xh + (size_t)t * hidden : 0);
}

/* ---- Attention ------------------------------------------------------------
 *
 * qkv is [tokens, 3 * hidden], each token's query, key and value with their
 * biases, heads side by side in each. ctx is [tokens, hidden].
 *
 * The tiled kernels: one work-item per query of a row and head, up to 256
 * queries a group, the query and its running context in registers. The
 * row's keys and values stream through local memory 64 at a time, and
 * each work-item keeps an online softmax over them, so every key and value
 * is read from global memory once per group. One kernel per head width, so
 * the registers are sized at compile time. Every attention kernel walks
 * the batch's rows newest first: the projection wrote them in order, and
 * a batch's projections can outgrow the cache, so the rows written last
 * are the ones still in it. */

#define KEYS 64
#define QUERIES 256

/* Limited lookahead (architecture.lookahead): each attention kernel comes
 * twice, as is and with a band, whose extra argument `ahead` is the most
 * keys a query sees past itself; the host picks the banded one for a
 * banded model. In the kernel without it the band is -1, a constant, so
 * every band check folds away and the kernel is the whole-row one. */
#define NO_BAND_ARG
#define NO_BAND -1
#define BAND_ARG , int ahead
#define BAND ahead

#define FLASH(NAME, HD, CT, STORE4, ARG, AHEAD)                                                                    \
    __kernel __attribute__((reqd_work_group_size(QUERIES, 1, 1))) void NAME(                                          \
        __global const float *qkv, __global const int *mask, __global const int *rows, int hidden, float scale,    \
        __global CT *ctx ARG) {                                                                                 \
        const int band = AHEAD;                                                                                    \
        __local float4 ks[KEYS][HD / 4];                                                                           \
        __local float4 vs[KEYS][HD / 4];                                                                           \
        __local int live[KEYS];                                                                                    \
        const int head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);                                                     \
        const int start = rows[2 * r], len = rows[2 * r + 1];                                                      \
        const int i = get_group_id(0) * QUERIES + get_local_id(0);                                                    \
        if (get_group_id(0) * QUERIES >= len) return;                                                                 \
        const int lid = get_local_id(0);                                                                           \
        const int stride = 3 * hidden, col = head * HD;                                                            \
        const bool mine = i < len;                                                                                 \
        float4 q[HD / 4], acc[HD / 4];                                                                             \
        __global const float *qrow = qkv + (size_t)(start + (mine ? i : 0)) * stride + col;                        \
        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) {                                     \
            q[d] = vload4(d, qrow) * scale;                                                                        \
            acc[d] = (float4)(0.0f);                                                                               \
        }                                                                                                          \
        float m = -INFINITY, l = 0.0f;                                                                             \
        /* With a band, the keys the group's last query sees. */                                                   \
        const int keys = band < 0 ? len : min(len, (int)(get_group_id(0) + 1) * QUERIES + band);                  \
        for (int j0 = 0; j0 < keys; j0 += KEYS) {                                                                  \
            const int n = min(KEYS, keys - j0);                                                                    \
            for (int e = lid; e < n * (HD / 4); e += QUERIES) {                                                       \
                const int j = e / (HD / 4), d = e % (HD / 4);                                                      \
                __global const float *kv = qkv + (size_t)(start + j0 + j) * stride + col;                          \
                ks[j][d] = vload4(d, kv + hidden);                                                                 \
                vs[j][d] = vload4(d, kv + 2 * hidden);                                                             \
            }                                                                                                      \
            for (int j = lid; j < n; j += QUERIES) live[j] = mask[start + j0 + j];                                                       \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (mine) {                                                                                            \
                for (int j = 0; j < n; j++) {                                                                      \
                    if (live[j] == 0 || (band >= 0 && j0 + j > i + band)) continue;                                \
                    float4 s4 = q[0] * ks[j][0];                                                                   \
                    __attribute__((opencl_unroll_hint)) for (int d = 1; d < HD / 4; d++) s4 = fma(q[d], ks[j][d], s4); \
                    const float s = (s4.x + s4.y) + (s4.z + s4.w);                                                 \
                    if (s > m) {                                                                                   \
                        const float c = exp(m - s);                                                                \
                        l *= c;                                                                                    \
                        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) acc[d] *= c;          \
                        m = s;                                                                                     \
                    }                                                                                              \
                    const float p = exp(s - m);                                                                    \
                    l += p;                                                                                        \
                    __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) acc[d] = fma(p, vs[j][d], acc[d]); \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        if (!mine) return;                                                                                         \
        const float inv = 1.0f / l;                                                                                \
        __global CT *out = ctx + (size_t)(start + i) * hidden + col;                                               \
        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) STORE4(acc[d] * inv, d, out);         \
    }

FLASH(attention_32, 32, float, vstore4, NO_BAND_ARG, NO_BAND)
FLASH(attention_64, 64, float, vstore4, NO_BAND_ARG, NO_BAND)
FLASH(attention_128, 128, float, vstore4, NO_BAND_ARG, NO_BAND)
/* At FASTEST, for the next layer's F16 operand. */
FLASH(attention_128_to_half, 128, half, vstore_half4, NO_BAND_ARG, NO_BAND)
FLASH(attention_32_band, 32, float, vstore4, BAND_ARG, BAND)
FLASH(attention_64_band, 64, float, vstore4, BAND_ARG, BAND)
FLASH(attention_128_band, 128, float, vstore4, BAND_ARG, BAND)
FLASH(attention_128_to_half_band, 128, half, vstore_half4, BAND_ARG, BAND)

/* At FASTEST, on the matrix engines: a sub-group takes 16 queries of a row
 * and head, a lane each, and walks the row's keys 32 at a time; a group's
 * ATT_SUBGROUPS sub-groups take consecutive blocks of queries, so they
 * read the row's keys and values from cache between them. The scores are K
 * times Q transposed, so a lane holds its own query's 32 scores (K as A,
 * 8 keys a product and a lane per term; Q as B, a lane per query), and its
 * online softmax needs no other lane. The context is V transposed times
 * the weights (V as A, 8 of the width a product and a lane per key; the
 * weights as B, a lane per query). K and V arrive by 2D block reads, V's
 * transposed; rows past the row's last token read as zeros. The softmax
 * runs in base 2 on scores scaled by log2(e). qkv and ctx are F16, the
 * sums and the softmax F32. The head width is a multiple of 32, and so is
 * hidden, so a head's keys and values start 64-byte aligned for the 2D
 * reads, and a query's context goes out as whole 64-byte lines, a lane's
 * 32 dims at a time: the same values in 16-byte pieces cost a B70 a
 * tenth of the kernel. */
#define ATT_SUBGROUPS 4

__attribute__((overloadable)) void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(__global void *base, int width,
                                                                                       int height, int pitch,
                                                                                       int2 coord,
                                                                                       __private uint *dst);

/* Two float8s of probabilities, rounded to F16 in pairs: the B operand for
 * 16 keys, a lane per query. */
int8 pack_probabilities(float8 lo, float8 hi) {
    int8 pb;
    __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++) {
        pb[j] = as_int((ushort2)(as_ushort(convert_half(lo[2 * j])), as_ushort(convert_half(lo[2 * j + 1]))));
        pb[j + 4] = as_int((ushort2)(as_ushort(convert_half(hi[2 * j])), as_ushort(convert_half(hi[2 * j + 1]))));
    }
    return pb;
}

/* With a band: every score of keys past `last` masked, in the layout of
 * the XMX kernels' s[4] (s[2c + h], m: key j0 + 16c + 8h + m). */
void band_scores(float8 *s, int j0, int last) {
    __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++)
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) if (j0 + 8 * h + m > last) s[h][m] = -INFINITY;
}

#define FLASH_XMX(NAME, HD, ARG, AHEAD)                                                                            \
    __kernel __attribute__((intel_reqd_sub_group_size(16)))                                                        \
    __attribute__((reqd_work_group_size(16 * ATT_SUBGROUPS, 1, 1))) void                                           \
    NAME(__global const half *qkv, __global const int *mask, __global const int *rows, int hidden, float scale,    \
         __global half *ctx ARG) {                                                                                 \
        const int band = AHEAD;                                                                                    \
        const int lane = get_sub_group_local_id();                                                                 \
        const int q0 = (get_group_id(0) * ATT_SUBGROUPS + get_sub_group_id()) * 16;                                \
        const int head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);                                                     \
        const int start = rows[2 * r], len = rows[2 * r + 1];                                                      \
        if (q0 >= len) return;                                                                                     \
        const int stride = 3 * hidden, col = head * HD;                                                            \
        __global const half *base = qkv + (size_t)start * stride + col;                                           \
        const int query = min(q0 + lane, len - 1);                                                                 \
        int8 qb[HD / 16];                                                                                          \
        __attribute__((opencl_unroll_hint)) for (int b = 0; b < HD / 16; b++) qb[b] =                              \
            as_int8(vload8(0, (__global const uint *)(base + (size_t)query * stride + b * 16)));                   \
        const float scale2 = scale * 1.44269504088896340736f;                                                      \
        float8 acc[HD / 8];                                                                                        \
        __attribute__((opencl_unroll_hint)) for (int b = 0; b < HD / 8; b++) acc[b] = (float8)(0.0f);              \
        float mx = -INFINITY, l = 0.0f;                                                                            \
        const int keys = band < 0 ? len : min(len, q0 + 16 + band);                                                \
        for (int j0 = 0; j0 < keys; j0 += 32) {                                                                    \
            /* s[2c + h]: keys j0 + 16c + 8h .. + 7. */                                                            \
            float8 s[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};                       \
            __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++)                                        \
                __attribute__((opencl_unroll_hint)) for (int b = 0; b < HD / 32; b++) {                            \
                short8 ka[4];                                                                                      \
                intel_sub_group_2d_block_read_16b_16r16x2c((__global void *)(base + hidden), HD * 2, len,          \
                                                           stride * 2, (int2)(32 * b, j0 + 16 * c),                \
                                                           (__private ushort *)ka);                                \
                s[2 * c] = intel_sub_group_f16_f16_matrix_mad_k16(ka[0], qb[2 * b], s[2 * c]);                    \
                s[2 * c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(ka[1], qb[2 * b], s[2 * c + 1]);            \
                s[2 * c] = intel_sub_group_f16_f16_matrix_mad_k16(ka[2], qb[2 * b + 1], s[2 * c]);                \
                s[2 * c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(ka[3], qb[2 * b + 1], s[2 * c + 1]);        \
            }                                                                                                      \
            /* Lane i reads the mask of keys j0 + i and j0 + 16 + i. */                                            \
            const bool live0 = j0 + lane < len && mask[start + min(j0 + lane, len - 1)] != 0;                       \
            const bool live1 = j0 + 16 + lane < len && mask[start + min(j0 + 16 + lane, len - 1)] != 0;             \
            __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++) s[h] *= scale2;                        \
            if (!sub_group_all(live0 && live1)) {                                                                  \
                __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++)                                    \
                    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {                              \
                    const bool live =                                                                              \
                        sub_group_broadcast((int)(h < 2 ? live0 : live1), (h & 1) * 8 + m) != 0;                  \
                    if (!live) s[h][m] = -INFINITY;                                                                \
                }                                                                                                  \
            }                                                                                                      \
            if (band >= 0 && j0 + 31 > q0 + band) band_scores(s, j0, q0 + lane + band);                            \
            const float8 top = fmax(fmax(s[0], s[1]), fmax(s[2], s[3]));                                           \
            const float4 t4 = fmax(top.lo, top.hi);                                                                \
            const float cmax = fmax(fmax(t4.x, t4.y), fmax(t4.z, t4.w));                                           \
            const float newm = fmax(mx, cmax);                                                                     \
            if (newm == -INFINITY) continue;                                                                       \
            const float corr = mx == -INFINITY ? 0.0f : native_exp2(mx - newm);                                    \
            float8 p[4];                                                                                           \
            __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++) p[h] = native_exp2(s[h] - newm);        \
            const float8 p8 = (p[0] + p[1]) + (p[2] + p[3]);                                                       \
            const float4 p4 = p8.lo + p8.hi;                                                                       \
            l = l * corr + ((p4.x + p4.y) + (p4.z + p4.w));                                                        \
            mx = newm;                                                                                             \
            __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {                                      \
                const int8 pb = pack_probabilities(p[2 * c], p[2 * c + 1]);                                        \
                __attribute__((opencl_unroll_hint)) for (int v = 0; v < HD / 16; v++) {                            \
                    uint8 va;                                                                                      \
                    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)(base + 2 * hidden),      \
                                                                        HD * 2, len, stride * 2,                   \
                                                                        (int2)(8 * v, j0 + 16 * c),                \
                                                                        (__private uint *)&va);                    \
                    const float8 a0 = c == 0 ? acc[2 * v] * corr : acc[2 * v];                                     \
                    const float8 a1 = c == 0 ? acc[2 * v + 1] * corr : acc[2 * v + 1];                             \
                    acc[2 * v] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(va.lo), pb, a0);                 \
                    acc[2 * v + 1] = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(va.hi), pb, a1);             \
                }                                                                                                  \
            }                                                                                                      \
        }                                                                                                          \
        if (q0 + lane >= len) return;                                                                              \
        const float inv = 1.0f / l;                                                                                \
        __global half *out = ctx + (size_t)(start + q0 + lane) * hidden + col;                                     \
        __attribute__((opencl_unroll_hint)) for (int b = 0; b < HD / 32; b++) {                                   \
            const half16 h0 = convert_half16((float16)(acc[4 * b] * inv, acc[4 * b + 1] * inv));                   \
            const half16 h1 = convert_half16((float16)(acc[4 * b + 2] * inv, acc[4 * b + 3] * inv));               \
            vstore8((ulong8)(as_ulong4(h0), as_ulong4(h1)), b, (__global ulong *)out);                             \
        }                                                                                                          \
    }

FLASH_XMX(attention_xmx_32, 32, NO_BAND_ARG, NO_BAND)
FLASH_XMX(attention_xmx_64, 64, NO_BAND_ARG, NO_BAND)
FLASH_XMX(attention_xmx_32_band, 32, BAND_ARG, BAND)
FLASH_XMX(attention_xmx_64_band, 64, BAND_ARG, BAND)

/* The same attention with each 32-key tile of K and V staged in local
 * memory once for a group of ATT2_SG sub-groups, which read it from there
 * (K as 4 short8 a lane per 32-dim column block and key half, V as 2
 * short8 a lane per 16-dim block and key half): the group shares the
 * tile's loads instead of each sub-group reading it. Two local buffers,
 * one barrier a step; every sub-group walks the row's keys, one past the
 * row's queries skipping the products. The host runs it for head width
 * 64 when the longest row fills a group, 128 queries: on shorter rows and
 * on head width 32 the plain kernel is faster. Same arithmetic, same bits. */
#define ATT2_SG 8
/* A tile: K as 4 blocks of 4 short8 a lane (keys 0-7 and 8-15 of a half, dims 0-15 and 16-31 of a 32-dim column
 * block), V as 8 blocks of 2 short8 a lane (a key a lane, 8 dims each), two of each in the kernel's local memory.
 * The body of both kernels below, inlined into each with its band (-1 for none) a constant or the argument. */
static inline __attribute__((always_inline)) void
xmx2_64(__global const half *qkv, __global const int *mask, __global const int *rows, int hidden, float scale,
        __global half *ctx, const int band, __local ushort (*Ks)[4 * 4 * 128], __local ushort (*Vs)[8 * 2 * 128]) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int q0 = (get_group_id(0) * ATT2_SG + sg) * 16;
    const int head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);
    const int start = rows[2 * r], len = rows[2 * r + 1];
    const int stride = 3 * hidden, col = head * 64;
    __global const half *base = qkv + (size_t)start * stride + col;
    const bool live_queries = q0 < len;
    const int query = min(q0 + lane, len - 1);
    int8 qb[4];
    __attribute__((opencl_unroll_hint)) for (int b = 0; b < 4; b++)
        qb[b] = as_int8(vload8(0, (__global const uint *)(base + (size_t)query * stride + b * 16)));
    const float scale2 = scale * 1.44269504088896340736f;
    float8 acc[8];
    __attribute__((opencl_unroll_hint)) for (int b = 0; b < 8; b++) acc[b] = (float8)(0.0f);
    float mx = -INFINITY, l = 0.0f;
    /* This sub-group's share of a tile's reads. */
    short8 kr[4];
    uint8 vr;
    const bool k_mine = sg < 4, v_mine = sg < 8;
    const int kc = sg / 2, kbb = sg % 2, vc = sg / 4, vbb = sg % 4;
#define ATT2_LOAD(j0)                                                                                               \
    do {                                                                                                            \
        if (k_mine)                                                                                                  \
            intel_sub_group_2d_block_read_16b_16r16x2c((__global void *)(base + hidden), 64 * 2, len, stride * 2,  \
                                                       (int2)(32 * kbb, (j0) + 16 * kc), (__private ushort *)kr);    \
        if (v_mine)                                                                                                  \
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)(base + 2 * hidden), 64 * 2, len, \
                                                                stride * 2, (int2)(8 * vbb, (j0) + 16 * vc),         \
                                                                (__private uint *)&vr);                              \
    } while (0)
#define ATT2_STORE(b)                                                                                               \
    do {                                                                                                            \
        if (k_mine) {                                                                                               \
            __attribute__((opencl_unroll_hint)) for (int j = 0; j < 4; j++)                                         \
                intel_sub_group_block_write_us8(Ks[b] + (sg * 4 + j) * 128, as_ushort8(kr[j]));                     \
        }                                                                                                           \
        if (v_mine) {                                                                                               \
            intel_sub_group_block_write_us8(Vs[b] + (sg * 2) * 128, as_ushort8(vr.lo));                             \
            intel_sub_group_block_write_us8(Vs[b] + (sg * 2 + 1) * 128, as_ushort8(vr.hi));                         \
        }                                                                                                           \
    } while (0)
    ATT2_LOAD(0);
    ATT2_STORE(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    int cur = 0;
    /* With a band, the keys the group's last query sees; every sub-group walks them. */
    const int keys = band < 0 ? len : min(len, (int)(get_group_id(0) + 1) * ATT2_SG * 16 + band);
    for (int j0 = 0; j0 < keys; j0 += 32) {
        const bool more = j0 + 32 < keys;
        if (more) ATT2_LOAD(j0 + 32);
        if (live_queries) {
            float8 s[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)};
            __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++)
                __attribute__((opencl_unroll_hint)) for (int b = 0; b < 2; b++) {
                    const __local ushort *kp = Ks[cur] + ((c * 2 + b) * 4) * 128;
                    const short8 k0 = as_short8(intel_sub_group_block_read_us8(kp));
                    const short8 k1 = as_short8(intel_sub_group_block_read_us8(kp + 128));
                    const short8 k2 = as_short8(intel_sub_group_block_read_us8(kp + 256));
                    const short8 k3 = as_short8(intel_sub_group_block_read_us8(kp + 384));
                    s[2 * c] = intel_sub_group_f16_f16_matrix_mad_k16(k0, qb[2 * b], s[2 * c]);
                    s[2 * c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(k1, qb[2 * b], s[2 * c + 1]);
                    s[2 * c] = intel_sub_group_f16_f16_matrix_mad_k16(k2, qb[2 * b + 1], s[2 * c]);
                    s[2 * c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(k3, qb[2 * b + 1], s[2 * c + 1]);
                }
            const bool live0 = j0 + lane < len && mask[start + min(j0 + lane, len - 1)] != 0;
            const bool live1 = j0 + 16 + lane < len && mask[start + min(j0 + 16 + lane, len - 1)] != 0;
            __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++) s[h] *= scale2;
            if (!sub_group_all(live0 && live1)) {
                __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++)
                    __attribute__((opencl_unroll_hint)) for (int m = 0; m < 8; m++) {
                        const bool live = sub_group_broadcast((int)(h < 2 ? live0 : live1), (h & 1) * 8 + m) != 0;
                        if (!live) s[h][m] = -INFINITY;
                    }
            }
            if (band >= 0 && j0 + 31 > q0 + band) band_scores(s, j0, q0 + lane + band);
            const float8 top = fmax(fmax(s[0], s[1]), fmax(s[2], s[3]));
            const float4 t4 = fmax(top.lo, top.hi);
            const float cmax = fmax(fmax(t4.x, t4.y), fmax(t4.z, t4.w));
            const float newm = fmax(mx, cmax);
            if (newm != -INFINITY) {
                const float corr = mx == -INFINITY ? 0.0f : native_exp2(mx - newm);
                float8 p[4];
                __attribute__((opencl_unroll_hint)) for (int h = 0; h < 4; h++) p[h] = native_exp2(s[h] - newm);
                const float8 p8 = (p[0] + p[1]) + (p[2] + p[3]);
                const float4 p4 = p8.lo + p8.hi;
                l = l * corr + ((p4.x + p4.y) + (p4.z + p4.w));
                mx = newm;
                __attribute__((opencl_unroll_hint)) for (int c = 0; c < 2; c++) {
                    const int8 pb = pack_probabilities(p[2 * c], p[2 * c + 1]);
                    __attribute__((opencl_unroll_hint)) for (int v = 0; v < 4; v++) {
                        const __local ushort *vp = Vs[cur] + ((c * 4 + v) * 2) * 128;
                        const short8 va0 = as_short8(intel_sub_group_block_read_us8(vp));
                        const short8 va1 = as_short8(intel_sub_group_block_read_us8(vp + 128));
                        const float8 a0 = c == 0 ? acc[2 * v] * corr : acc[2 * v];
                        const float8 a1 = c == 0 ? acc[2 * v + 1] * corr : acc[2 * v + 1];
                        acc[2 * v] = intel_sub_group_f16_f16_matrix_mad_k16(va0, pb, a0);
                        acc[2 * v + 1] = intel_sub_group_f16_f16_matrix_mad_k16(va1, pb, a1);
                    }
                }
            }
        }
        if (more) ATT2_STORE(1 - cur);
        barrier(CLK_LOCAL_MEM_FENCE);
        cur = 1 - cur;
    }
#undef ATT2_LOAD
#undef ATT2_STORE
    if (q0 + lane >= len) return;
    const float inv = 1.0f / l;
    __global half *out = ctx + (size_t)(start + q0 + lane) * hidden + col;
    __attribute__((opencl_unroll_hint)) for (int b = 0; b < 2; b++) {
        const half16 h0 = convert_half16((float16)(acc[4 * b] * inv, acc[4 * b + 1] * inv));
        const half16 h1 = convert_half16((float16)(acc[4 * b + 2] * inv, acc[4 * b + 3] * inv));
        vstore8((ulong8)(as_ulong4(h0), as_ulong4(h1)), b, (__global ulong *)out);
    }
}

__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * ATT2_SG, 1, 1))) void
attention_xmx2_64(__global const half *qkv, __global const int *mask, __global const int *rows, int hidden, float scale,
                  __global half *ctx) {
    __local ushort Ks[2][4 * 4 * 128];
    __local ushort Vs[2][8 * 2 * 128];
    xmx2_64(qkv, mask, rows, hidden, scale, ctx, NO_BAND, Ks, Vs);
}

__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * ATT2_SG, 1, 1))) void
attention_xmx2_64_band(__global const half *qkv, __global const int *mask, __global const int *rows, int hidden,
                       float scale, __global half *ctx, int ahead) {
    __local ushort Ks[2][4 * 4 * 128];
    __local ushort Vs[2][8 * 2 * 128];
    xmx2_64(qkv, mask, rows, hidden, scale, ctx, ahead, Ks, Vs);
}
#undef ATT2_SG

/* Any other head width: one group per (query, head, row), the row's
 * scores in local memory, sized by the host: the query's head, the row's
 * scores, and one partial context per group of work-items. The context
 * goes to ctx_half in F16 instead where that is given, at FASTEST. */
static inline __attribute__((always_inline)) void general_attention(
    __global const float *qkv, __global const int *mask, __global const int *rows, int hidden, int head_dim,
    float scale, __global float *ctx, __global half *ctx_half, const int band, __local float *sm) {
    const int i = get_group_id(0), head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);
    const int start = rows[2 * r], whole = rows[2 * r + 1];
    if (i >= whole) return;
    /* With a band, the keys query i sees: those before it and at most band after. */
    const int len = band < 0 ? whole : min(whole, i + 1 + band);
    __local float *qi = sm;
    __local float *score = qi + head_dim;
    __local float *part = score + len;
    const int lid = get_local_id(0);
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int lanes = get_max_sub_group_size(), groups_of_lanes = get_num_sub_groups();
    const int stride = 3 * hidden, col = head * head_dim;
    __global const int *m = mask + start;
    __global const float *base = qkv + (size_t)start * stride + col;
    for (int d = lid; d < head_dim; d += BLOCK) qi[d] = base[(size_t)i * stride + d];
    barrier(CLK_LOCAL_MEM_FENCE);
    // A sub-group per key: its lanes split the head's width.
    for (int j = sg; j < len; j += groups_of_lanes) {
        if (m[j] == 0) continue;
        __global const float *krow = base + (size_t)j * stride + hidden;
        float s = 0.0f;
        for (int d = lane; d < head_dim; d += lanes) s += qi[d] * krow[d];
        s = sub_group_reduce_add(s);
        if (lane == 0) score[j] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mx = -INFINITY;
    for (int j = lid; j < len; j += BLOCK)
        if (m[j] != 0) mx = fmax(mx, score[j]);
    mx = work_group_reduce_max(mx);
    float sum = 0.0f;
    for (int j = lid; j < len; j += BLOCK) {
        float e = 0.0f;
        if (m[j] != 0) {
            e = exp(score[j] - mx);
            sum += e;
        }
        score[j] = e;
    }
    sum = work_group_reduce_add(sum);
    const float inv = 1.0f / sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t at = (size_t)(start + i) * hidden + col;
    if (head_dim <= BLOCK) {
        const int groups = BLOCK / head_dim;
        const int d = lid % head_dim, g = lid / head_dim;
        if (g < groups) {
            float c = 0.0f;
            for (int j = g; j < len; j += groups) {
                if (m[j] == 0) continue;
                c += score[j] * inv * base[(size_t)j * stride + 2 * hidden + d];
            }
            part[g * head_dim + d] = c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < head_dim) {
            float c = 0.0f;
            for (int gg = 0; gg < groups; gg++) c += part[gg * head_dim + lid];
            if (ctx_half)
                ctx_half[at + lid] = convert_half(c);
            else
                ctx[at + lid] = c;
        }
    } else {
        for (int d = lid; d < head_dim; d += BLOCK) {
            float c = 0.0f;
            for (int j = 0; j < len; j++) {
                if (m[j] == 0) continue;
                c += score[j] * inv * base[(size_t)j * stride + 2 * hidden + d];
            }
            if (ctx_half)
                ctx_half[at + d] = convert_half(c);
            else
                ctx[at + d] = c;
        }
    }
}

__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void attention(
    __global const float *qkv, __global const int *mask, __global const int *rows, int hidden, int head_dim,
    float scale, __global float *ctx, __global half *ctx_half, __local float *sm) {
    general_attention(qkv, mask, rows, hidden, head_dim, scale, ctx, ctx_half, NO_BAND, sm);
}

__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void attention_band(
    __global const float *qkv, __global const int *mask, __global const int *rows, int hidden, int head_dim,
    float scale, __global float *ctx, __global half *ctx_half, int ahead, __local float *sm) {
    general_attention(qkv, mask, rows, hidden, head_dim, scale, ctx, ctx_half, ahead, sm);
}

/* ---- DeBERTa-v2 -------------------------------------------------------------
 *
 * The lookup: each token's word row, LayerNormed, then multiplied by its
 * mask, so a masked position is zero, as upstream's embeddings give it. A
 * group per token, as embed_layer_norm_group, which also copies the mask
 * and the row table to the device. There are no position or type rows. */
__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void deberta_embed(
    __global const int *ids, __global const int *mask, __global const int *rows, int batch,
    __global const float *word, __global const float *ln_w, __global const float *ln_b, float eps, int hidden,
    __global float *x, __global int *packed_mask, __global int *device_rows, __global half *xh) {
    const int t = get_group_id(0), lid = get_local_id(0);
    const int live = mask[t];
    __global float *row = x + (size_t)t * hidden;
    __global half *half_row = xh ? xh + (size_t)t * hidden : 0;
    if (lid == 0) packed_mask[t] = live;
    if (t < batch && lid < 2) device_rows[2 * t + lid] = rows[2 * t + lid];
    if (live == 0) {
        for (int d = lid; d < hidden; d += BLOCK) {
            row[d] = 0.0f;
            if (half_row) half_row[d] = convert_half(0.0f);
        }
        return;
    }
    __global const float *wr = word + (size_t)ids[t] * hidden;
    for (int d = lid; d < hidden; d += BLOCK) row[d] = wr[d];
    layer_norm_row_group(row, hidden, ln_w, ln_b, eps, half_row);
}

/* Each row of x LayerNormed in place, a group a row: the relative table,
 * once a model. */
__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void layer_norm_rows(
    __global float *x, __global const float *ln_w, __global const float *ln_b, float eps, int hidden) {
    layer_norm_row_group(x + (size_t)get_group_id(0) * hidden, hidden, ln_w, ln_b, eps, 0);
}

/* Disentangled attention, as the general kernel walks a query: a group
 * per query, head and row. pos is the layer's relative rows through its own
 * query, key and value projections, [2 * buckets, 3 * hidden];
 * buckets[i - j + span] is the relative row of distance i - j. A visible
 * query's score of a visible key is
 * (q_i . k_j + q_i . pos_key[b] + k_j . pos_query[b]) * scale, b that
 * bucket and scale 1 / sqrt(3 head_dim); it attends to visible keys alone.
 * A masked query attends evenly to every position of its row, as
 * upstream's mask leaves it, and reads every value. */
#define DEBERTA_LOAD_F32(p) (*(p))
#define DEBERTA_STORE_F32(p, v) (*(p) = (v))
#define DEBERTA_LOAD_F16(p) convert_float(*(p))
#define DEBERTA_STORE_F16(p, v) (*(p) = convert_half(v))

#define DEBERTA_GENERAL(NAME, T, LOAD1, STORE1)                                                                    \
    __kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void NAME(                                         \
        __global const T *qkv, __global const int *mask, __global const int *rows, int hidden, int head_dim,       \
        float scale, __global T *ctx, __global const float *pos, __global const int *buckets, int span,            \
        __local float *sm) {                                                                                       \
        const int i = get_group_id(0), head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);        \
        const int start = rows[2 * r], len = rows[2 * r + 1];                                                      \
        if (i >= len) return;                                                                                      \
        __local float *qi = sm;                                                                                    \
        __local float *score = qi + head_dim;                                                                      \
        __local float *part = score + len;                                                                         \
        const int lid = get_local_id(0);                                                                           \
        const int lane = get_sub_group_local_id(), sg = get_sub_group_id();                                        \
        const int lanes = get_max_sub_group_size(), groups_of_lanes = get_num_sub_groups();                        \
        const int stride = 3 * hidden, col = head * head_dim;                                                      \
        __global const int *m = mask + start;                                                                      \
        __global const T *base = qkv + (size_t)start * stride + col;                                               \
        __global const float *pq = pos + col, *pk = pos + hidden + col;                                            \
        const bool live = m[i] != 0;                                                                               \
        for (int d = lid; d < head_dim; d += BLOCK) qi[d] = LOAD1(base + (size_t)i * stride + d);                  \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        /* A sub-group per key: its lanes split the head's width. */                                               \
        for (int j = sg; j < len; j += groups_of_lanes) {                                                          \
            if (!live) {                                                                                           \
                if (lane == 0) score[j] = 0.0f;                                                                    \
                continue;                                                                                          \
            }                                                                                                      \
            if (m[j] == 0) continue;                                                                               \
            __global const T *krow = base + (size_t)j * stride + hidden;                                           \
            const size_t b = (size_t)buckets[i - j + span] * stride;                                               \
            float c2c = 0.0f, c2p = 0.0f, p2c = 0.0f;                                                              \
            for (int d = lane; d < head_dim; d += lanes) {                                                         \
                const float kd = LOAD1(krow + d);                                                                  \
                c2c += qi[d] * kd;                                                                                 \
                c2p += qi[d] * pk[b + d];                                                                          \
                p2c += kd * pq[b + d];                                                                             \
            }                                                                                                      \
            c2c = sub_group_reduce_add(c2c);                                                                       \
            c2p = sub_group_reduce_add(c2p);                                                                       \
            p2c = sub_group_reduce_add(p2c);                                                                       \
            if (lane == 0) score[j] = (c2c + c2p + p2c) * scale;                                                   \
        }                                                                                                          \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        float mx = -INFINITY;                                                                                      \
        for (int j = lid; j < len; j += BLOCK)                                                                     \
            if (!live || m[j] != 0) mx = fmax(mx, score[j]);                                                       \
        mx = work_group_reduce_max(mx);                                                                            \
        float sum = 0.0f;                                                                                          \
        for (int j = lid; j < len; j += BLOCK) {                                                                   \
            float e = 0.0f;                                                                                        \
            if (!live || m[j] != 0) {                                                                              \
                e = exp(score[j] - mx);                                                                            \
                sum += e;                                                                                          \
            }                                                                                                      \
            score[j] = e;                                                                                          \
        }                                                                                                          \
        sum = work_group_reduce_add(sum);                                                                          \
        const float inv = 1.0f / sum;                                                                              \
        barrier(CLK_LOCAL_MEM_FENCE);                                                                              \
        const size_t at = (size_t)(start + i) * hidden + col;                                                      \
        if (head_dim <= BLOCK) {                                                                                   \
            const int groups = BLOCK / head_dim;                                                                   \
            const int d = lid % head_dim, g = lid / head_dim;                                                      \
            if (g < groups) {                                                                                      \
                float c = 0.0f;                                                                                    \
                for (int j = g; j < len; j += groups) {                                                            \
                    if (live && m[j] == 0) continue;                                                               \
                    c += score[j] * inv * LOAD1(base + (size_t)j * stride + 2 * hidden + d);                       \
                }                                                                                                  \
                part[g * head_dim + d] = c;                                                                        \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (lid < head_dim) {                                                                                  \
                float c = 0.0f;                                                                                    \
                for (int gg = 0; gg < groups; gg++) c += part[gg * head_dim + lid];                                \
                STORE1(ctx + at + lid, c);                                                                         \
            }                                                                                                      \
        } else {                                                                                                   \
            for (int d = lid; d < head_dim; d += BLOCK) {                                                          \
                float c = 0.0f;                                                                                    \
                for (int j = 0; j < len; j++) {                                                                    \
                    if (live && m[j] == 0) continue;                                                               \
                    c += score[j] * inv * LOAD1(base + (size_t)j * stride + 2 * hidden + d);                       \
                }                                                                                                  \
                STORE1(ctx + at + d, c);                                                                           \
            }                                                                                                      \
        }                                                                                                          \
    }

DEBERTA_GENERAL(deberta_attention, float, DEBERTA_LOAD_F32, DEBERTA_STORE_F32)
DEBERTA_GENERAL(deberta_attention_half, half, DEBERTA_LOAD_F16, DEBERTA_STORE_F16)

/* The same attention tiled, for head widths 32, 64 and 128: a work-item
 * per query, QD queries of a row and head a group, the query (scaled) and
 * its running context in registers, an online softmax as the BERT tiled
 * kernels keep. The row's keys and values stream through local memory KD
 * at a time, and with them the relative rows the block's distances reach:
 * the group's queries less the block's keys span QD + KD - 1 distances,
 * whose buckets are a run of at most as many rows, staged once for every
 * query (the query rows scaled, so all three terms are), each read at
 * its bucket less the block's first. Rows padded by a float4 keep the
 * work-items' reads of different rows off one bank. */
#define DEBERTA_FLASH(NAME, HD, QD, KD, T, LOAD4, STORE4)                                                          \
    __kernel __attribute__((reqd_work_group_size(QD, 1, 1))) void NAME(                                           \
        __global const T *qkv, __global const int *mask, __global const int *rows, int hidden, float scale,        \
        __global T *ctx, __global const float *pos, __global const int *buckets, int span) {                       \
        __local float4 ks[KD][HD / 4];                                                                             \
        __local float4 vs[KD][HD / 4];                                                                             \
        __local float4 pk[QD + KD - 1][HD / 4 + 1];                                                                \
        __local float4 pq[QD + KD - 1][HD / 4 + 1];                                                                \
        __local int live[KD];                                                                                      \
        const int head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);                             \
        const int start = rows[2 * r], len = rows[2 * r + 1];                                                      \
        const int i0 = get_group_id(0) * QD;                                                                       \
        if (i0 >= len) return;                                                                                     \
        const int lid = get_local_id(0), i = i0 + lid;                                                             \
        const int stride = 3 * hidden, col = head * HD;                                                            \
        const bool mine = i < len;                                                                                 \
        const bool alive = mine && mask[start + i] != 0;                                                           \
        float4 q[HD / 4], acc[HD / 4];                                                                             \
        __global const T *qrow = qkv + (size_t)(start + (mine ? i : 0)) * stride + col;                            \
        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) {                                     \
            q[d] = LOAD4(d, qrow) * scale;                                                                         \
            acc[d] = (float4)(0.0f);                                                                               \
        }                                                                                                          \
        float m = -INFINITY, l = 0.0f;                                                                             \
        for (int j0 = 0; j0 < len; j0 += KD) {                                                                     \
            const int n = min(KD, len - j0);                                                                       \
            const int dlo = i0 - (j0 + KD - 1);                                                                    \
            const int blo = buckets[clamp(dlo, -span, span) + span];                                               \
            /* The host takes this kernel only where nb fits its rows (tiled_reach); never past them. */          \
            const int nb = min(QD + KD - 1, buckets[clamp(dlo + QD + KD - 2, -span, span) + span] - blo + 1);      \
            for (int e = lid; e < n * (HD / 4); e += QD) {                                                         \
                const int j = e / (HD / 4), d = e % (HD / 4);                                                      \
                __global const T *kv = qkv + (size_t)(start + j0 + j) * stride + col;                              \
                ks[j][d] = LOAD4(d, kv + hidden);                                                                  \
                vs[j][d] = LOAD4(d, kv + 2 * hidden);                                                              \
            }                                                                                                      \
            for (int e = lid; e < nb * (HD / 4); e += QD) {                                                        \
                const int b = e / (HD / 4), d = e % (HD / 4);                                                      \
                __global const float *pr = pos + (size_t)(blo + b) * stride + col;                                 \
                pk[b][d] = vload4(d, pr + hidden);                                                                 \
                pq[b][d] = vload4(d, pr) * scale;                                                                  \
            }                                                                                                      \
            for (int j = lid; j < n; j += QD) live[j] = mask[start + j0 + j];                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (mine) {                                                                                            \
                for (int j = 0; j < n; j++) {                                                                      \
                    float s = 0.0f;                                                                                \
                    if (alive) {                                                                                   \
                        if (live[j] == 0) continue;                                                                \
                        const int b = buckets[i - (j0 + j) + span] - blo;                                          \
                        float4 c2c = q[0] * ks[j][0], c2p = q[0] * pk[b][0], p2c = ks[j][0] * pq[b][0];            \
                        __attribute__((opencl_unroll_hint)) for (int d = 1; d < HD / 4; d++) {                     \
                            c2c = fma(q[d], ks[j][d], c2c);                                                        \
                            c2p = fma(q[d], pk[b][d], c2p);                                                        \
                            p2c = fma(ks[j][d], pq[b][d], p2c);                                                    \
                        }                                                                                          \
                        s = ((c2c.x + c2c.y) + (c2c.z + c2c.w)) + ((c2p.x + c2p.y) + (c2p.z + c2p.w)) +            \
                            ((p2c.x + p2c.y) + (p2c.z + p2c.w));                                                   \
                    }                                                                                              \
                    if (s > m) {                                                                                   \
                        const float c = exp(m - s);                                                                \
                        l *= c;                                                                                    \
                        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) acc[d] *= c;          \
                        m = s;                                                                                     \
                    }                                                                                              \
                    const float p = exp(s - m);                                                                    \
                    l += p;                                                                                        \
                    __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) acc[d] = fma(p, vs[j][d], acc[d]); \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        if (!mine) return;                                                                                         \
        const float inv = 1.0f / l;                                                                                \
        __global T *out = ctx + (size_t)(start + i) * hidden + col;                                                \
        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) STORE4(acc[d] * inv, d, out);         \
    }

DEBERTA_FLASH(deberta_attention_32, 32, 128, 32, float, vload4, vstore4)
DEBERTA_FLASH(deberta_attention_64, 64, 64, 32, float, vload4, vstore4)
DEBERTA_FLASH(deberta_attention_128, 128, 32, 16, float, vload4, vstore4)
DEBERTA_FLASH(deberta_attention_32_half, 32, 128, 32, half, vload_half4, vstore_half4)
DEBERTA_FLASH(deberta_attention_64_half, 64, 64, 32, half, vload_half4, vstore_half4)
DEBERTA_FLASH(deberta_attention_128_half, 128, 32, 16, half, vload_half4, vstore_half4)

/* ---- Pooling ----------------------------------------------------------------
 *
 * Each row's vector, cut to output_dim: the mean over the tokens whose mask
 * is 1, the first token, or the last live one. A group takes 16 of a row's
 * dimensions, a lane each, and its 8 sub-groups each sum every eighth of
 * the row's tokens; the eight sums are added in order. Then, when asked,
 * normalize divides each row by its L2 norm, summed in F64 and floored at
 * 1e-12. */

#define POOL_SLICES 8

__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * POOL_SLICES, 1, 1)))
void pool(__global const float *x, __global const int *mask, __global const int *rows, int hidden, int output_dim,
          int pooling, __global float *out) {
    __local float part[POOL_SLICES][16];
    __local uint count[POOL_SLICES];
    const int b = get_group_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int d = get_group_id(1) * 16 + lane;
    const int start = rows[2 * b], len = rows[2 * b + 1];
    __global const int *m = mask + start;
    __global const float *tokens = x + (size_t)start * hidden;
    const int dd = min(d, output_dim - 1);
    float s = 0.0f;
    uint n = 0;
    if (pooling == POOLING_CLS) {
        s = sg == 0 ? tokens[dd] : 0.0f;
    } else if (pooling == POOLING_LAST) {
        s = sg == 0 ? tokens[(size_t)(len - 1) * hidden + dd] : 0.0f;
    } else {
        for (int p = sg; p < len; p += POOL_SLICES) {
            if (m[p] == 0) continue;
            s += tokens[(size_t)p * hidden + dd];
            n++;
        }
    }
    part[sg][lane] = s;
    if (lane == 0) count[sg] = n;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg != 0 || d >= output_dim) return;
    float v = part[0][lane];
    uint total = count[0];
    for (int g = 1; g < POOL_SLICES; g++) {
        v += part[g][lane];
        total += count[g];
    }
    if (pooling != POOLING_CLS && pooling != POOLING_LAST) v = v * (1.0f / (float)total);
    out[(size_t)b * output_dim + d] = v;
}

/* Each range's vector, cut to output_dim, for a run written with ranges:
 * the mean over the tokens of row ranges[3r] from column ranges[3r + 1] up
 * to ranges[3r + 2] whose mask is 1. The ranges are the host's staging,
 * read over the bus. Columns past the row's last live token were never
 * computed and are masked, so the range stops there. The arithmetic is
 * pool's mean with the range's first column in place of the row's first:
 * sub-group g sums every eighth column from the first plus g, the eight
 * sums are added in order and scaled by 1 / count, so a range over a whole
 * row gives that row's bits, and a range's bits do not depend on the
 * other rows of the batch. normalize then takes each range's vector as a
 * row. */
__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * POOL_SLICES, 1, 1)))
void pool_ranges(__global const float *x, __global const int *mask, __global const int *rows,
                 __global const int *ranges, int hidden, int output_dim, __global float *out) {
    __local float part[POOL_SLICES][16];
    __local uint count[POOL_SLICES];
    const int r = get_group_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int d = get_group_id(1) * 16 + lane;
    const int row = ranges[3 * r];
    const int start = rows[2 * row], len = rows[2 * row + 1];
    const int lo = ranges[3 * r + 1], hi = min(ranges[3 * r + 2], len);
    __global const int *m = mask + start;
    __global const float *tokens = x + (size_t)start * hidden;
    const int dd = min(d, output_dim - 1);
    float s = 0.0f;
    uint n = 0;
    for (int p = lo + sg; p < hi; p += POOL_SLICES) {
        if (m[p] == 0) continue;
        s += tokens[(size_t)p * hidden + dd];
        n++;
    }
    part[sg][lane] = s;
    if (lane == 0) count[sg] = n;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg != 0 || d >= output_dim) return;
    float v = part[0][lane];
    uint total = count[0];
    for (int g = 1; g < POOL_SLICES; g++) {
        v += part[g][lane];
        total += count[g];
    }
    v = v * (1.0f / (float)total);
    out[(size_t)r * output_dim + d] = v;
}

__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void normalize(__global float *out, int output_dim) {
    __global float *dst = out + (size_t)get_group_id(0) * output_dim;
    const int lid = get_local_id(0);
    double ss = 0;
    for (int d = lid; d < output_dim; d += BLOCK) ss += (double)dst[d] * (double)dst[d];
    const double norm = fmax(sqrt(work_group_reduce_add(ss)), 1e-12);
    const float inv = (float)(1.0 / norm);
    for (int d = lid; d < output_dim; d += BLOCK) dst[d] *= inv;
}

/* The token head over each range's pooled vector, hidden wide: value v is
 * range v / head_out's output v % head_out, the bias plus the dot product
 * of that output's weight row with the vector, the products and sums in
 * F64 as the CPU path's head computes them. A sub-group a value; the bias
 * is the head_out values after the [head_out, hidden] weight. */
#define HEAD_SUBGROUPS 8

__kernel __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * HEAD_SUBGROUPS, 1, 1)))
void span_head(__global const float *pooled, __global const float *w, int head_out, int hidden, int values,
               __global float *out) {
    const int v = get_group_id(0) * HEAD_SUBGROUPS + get_sub_group_id();
    if (v >= values) return;
    const int lane = get_sub_group_local_id(), i = v / head_out, o = v % head_out;
    __global const float *x = pooled + (size_t)i * hidden;
    __global const float *wo = w + (size_t)o * hidden;
    double acc = 0.0;
    for (int d = lane; d < hidden; d += 16) acc += (double)wo[d] * (double)x[d];
    acc = sub_group_reduce_add(acc);
    if (lane == 0) out[v] = (float)((double)w[(size_t)head_out * hidden + o] + acc);
}

/* ---- Widening ------------------------------------------------------------------
 *
 * An F16 or BF16 model's weights in F32, for the sessions that compute in
 * F32. */

__kernel void widen_f16(__global const half *src, ulong n, __global float *dst) {
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) dst[i] = vload_half(i, src);
}

/* w [n_out, n_in] in F32 to wt [n_in, n_out] in F32, the layout
 * linear_sgemm reads. */
__kernel void transpose_f32(__global const float *w, int n_out, int n_in, __global float *wt) {
    const size_t n = (size_t)n_out * n_in;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t k = i / n_out, o = i % n_out;
        wt[i] = w[o * n_in + k];
    }
}

/* w [n_out, n_in] in F32 to wt [n_in, n_out] in F16, the layout the
 * XMX linear kernels read. Every work-item that narrows a finite weight
 * to infinity sets the shared overflow flag atomically. */
__kernel void narrow_f16_transposed(__global const float *w, int n_out, int n_in, __global half *wt,
                                    __global atomic_int *overflow) {
    const size_t n = (size_t)n_out * n_in;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const size_t k = i / n_out, o = i % n_out;
        const float f = w[o * n_in + k];
        const half h = convert_half(f);
        if (!isfinite(convert_float(h)) && isfinite(f)) {
            atomic_fetch_or_explicit(overflow, 1, memory_order_relaxed, memory_scope_device);
        }
        wt[i] = h;
    }
}

__kernel void widen_bf16(__global const ushort *src, ulong n, __global float *dst) {
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) dst[i] = as_float((uint)src[i] << 16);
}

/* ---- The batched LSTM of turbo::device::lstm (#860) ----------------------
 *
 * The rows and order of the CPU form (core/src/cpu/lstm.rs): sequence s
 * holds rows start[s]..start[s] + len[s], the longest first, gates (i, f,
 * g, o) each `hidden` wide, a reverse direction reading each sequence
 * from its last row. lstm_project makes every row's input projections;
 * lstm_step is one step of every direction over the first `active`
 * sequences, a 16 x 16 group per (units, sequences) tile and direction,
 * each work-item one unit's four gates from the projection and the
 * recurrent product over the previous step's state (double buffered). At
 * t == 0 the state and cell are zero and neither is read. A non-finite
 * gate or state records the least row it was found at in *bad.
 */

#define LSTM_TILE 16

/* out[m][n] = bias[n] + sum over k of a[m][k] w[n][k]. Groups 16 x 16. */
__kernel void lstm_project(__global const float *a, __global const float *w, __global const float *bias,
                           __global float *out, long m, int n, int k) {
    __local float as[LSTM_TILE][LSTM_TILE + 1];
    __local float ws[LSTM_TILE][LSTM_TILE + 1];
    const int tx = get_local_id(0), ty = get_local_id(1);
    const long row = (long)get_group_id(1) * LSTM_TILE + ty;
    const int col = get_group_id(0) * LSTM_TILE + tx;
    const int wrow = get_group_id(0) * LSTM_TILE + ty;
    float acc = 0.0f;
    for (int k0 = 0; k0 < k; k0 += LSTM_TILE) {
        as[ty][tx] = row < m && k0 + tx < k ? a[row * k + k0 + tx] : 0.0f;
        ws[ty][tx] = wrow < n && k0 + tx < k ? w[(long)wrow * k + k0 + tx] : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = 0; i < LSTM_TILE; i++) acc = fma(as[ty][i], ws[tx][i], acc);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (row < m && col < n) out[row * n + col] = bias[col] + acc;
}

/* The CPU form's sigmoid, either side of 0, so neither branch overflows. */
float lstm_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    const float e = exp(x);
    return e / (1.0f + e);
}

/* index is row r's table row, or null for row r itself. */
__kernel void lstm_step(__global const float *proj, __global const long *index, __global const float *u,
                        __global const long *len, __global const long *start, __global const float *state_in,
                        __global float *state_out, __global float *cell, __global float *out, __global int *bad,
                        __global const int *reverse, long batch, int active, int hidden, int pw, int width, int t) {
    __local float ss[LSTM_TILE][LSTM_TILE + 1];
    __local float us[4][LSTM_TILE][LSTM_TILE + 1];
    const int tx = get_local_id(0), ty = get_local_id(1), k = get_group_id(2), h = hidden;
    const int j = get_group_id(0) * LSTM_TILE + tx;
    const int s = get_group_id(1) * LSTM_TILE + ty;
    const int ju = get_group_id(0) * LSTM_TILE + ty;
    __global const float *state = state_in + (long)k * batch * h;
    __global const float *uk = u + (long)k * 4 * h * h;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (t > 0) {
        for (int i0 = 0; i0 < h; i0 += LSTM_TILE) {
            const bool in = i0 + tx < h;
            ss[ty][tx] = s < active && in ? state[(long)s * h + i0 + tx] : 0.0f;
            for (int q = 0; q < 4; q++) us[q][ty][tx] = ju < h && in ? uk[(long)(q * h + ju) * h + i0 + tx] : 0.0f;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int i = 0; i < LSTM_TILE; i++) {
                const float v = ss[ty][i];
                for (int q = 0; q < 4; q++) acc[q] = fma(v, us[q][tx][i], acc[q]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    if (s >= active || j >= h) return;
    const long n = len[s];
    const long row = start[s] + (reverse[k] ? n - 1 - t : t);
    const long src = index ? index[row] : row;
    __global const float *g = proj + src * pw + (long)k * 4 * h;
    const float gi = g[j] + acc[0], gf = g[h + j] + acc[1], gg = g[2 * h + j] + acc[2], go = g[3 * h + j] + acc[3];
    const long at = ((long)k * batch + s) * h + j;
    const float old = t > 0 ? cell[at] : 0.0f;
    const float c = lstm_sigmoid(gf) * old + lstm_sigmoid(gi) * tanh(gg);
    const float st = lstm_sigmoid(go) * tanh(c);
    if (!(isfinite(gi) && isfinite(gf) && isfinite(gg) && isfinite(go) && isfinite(st))) atomic_min(bad, (int)row);
    cell[at] = c;
    state_out[at] = st;
    out[row * width + (long)k * h + j] = st;
}

/* ---- The rotary families: ModernBERT and nomic-bert (#1461) ------------------
 *
 * The layer loop is in rotary.rs, on the F32 linear kernels above, with these
 * kernels between: the lookup (the word row, plus the type row for
 * nomic-bert, LayerNormed with or without a bias), the rotation of Q and K
 * by each token's position in its row, the gated MLP's act(gate) * up, a
 * LayerNorm into a second buffer (ModernBERT is pre-norm), a residual add,
 * and attention over a sliding window. */

/* A LayerNorm of n values from src into dst (which may be src), a group per
 * row; b may be null for none. */
void rotary_norm_row(__global const float *src, __global float *dst, int n, __global const float *w,
                     __global const float *b, float eps) {
    const int lid = get_local_id(0);
    float s = 0;
    for (int d = lid; d < n; d += BLOCK) s += src[d];
    const float mean = work_group_reduce_add(s) / n;
    float v = 0;
    for (int d = lid; d < n; d += BLOCK) {
        const float c = src[d] - mean;
        v += c * c;
    }
    const float var = work_group_reduce_add(v) / n;
    const float inv = 1.0f / sqrt(var + eps);
    for (int d = lid; d < n; d += BLOCK) {
        const float xn = (float)((src[d] - mean) * inv);
        dst[d] = b ? xn * w[d] + b[d] : xn * w[d];
    }
}

/* Each token's word row (plus its type row when type is not null),
 * LayerNormed into x; also copies the mask, the row table and each token's
 * position in its row to the device. */
__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void rotary_embed(
    __global const int *ids, __global const int *positions, __global const int *types, int has_types,
    __global const int *mask, __global const int *rows, int batch, __global const float *word,
    __global const float *type, __global const float *ln_w, __global const float *ln_b, float eps, int hidden,
    __global float *x, __global int *packed_mask, __global int *device_rows, __global int *device_positions) {
    const int t = get_group_id(0);
    __global const float *wr = word + (size_t)ids[t] * hidden;
    __global const float *tr = type ? type + (size_t)(has_types ? types[t] : 0) * hidden : 0;
    __global float *row = x + (size_t)t * hidden;
    for (int d = get_local_id(0); d < hidden; d += BLOCK) row[d] = tr ? wr[d] + tr[d] : wr[d];
    if (get_local_id(0) == 0) {
        packed_mask[t] = mask[t];
        device_positions[t] = positions[t];
    }
    if (t < batch && get_local_id(0) < 2) device_rows[2 * t + get_local_id(0)] = rows[2 * t + get_local_id(0)];
    barrier(CLK_GLOBAL_MEM_FENCE);
    rotary_norm_row(row, row, hidden, ln_w, ln_b, eps);
}

/* x's rows LayerNormed into y, a group per token. */
__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void rotary_norm(
    __global const float *x, __global float *y, __global const float *w, __global const float *b, float eps,
    int hidden) {
    const size_t t = get_group_id(0);
    rotary_norm_row(x + t * hidden, y + t * hidden, hidden, w, b, eps);
}

/* x += y over n values. */
__kernel void rotary_add(__global float *x, __global const float *y, ulong n) {
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) x[i] = x[i] + y[i];
}

/* Q and K of qkv ([tokens, 3 * hidden]) rotated in place by each token's
 * position: column c < half of a head turns with column c + half,
 * y1 = x1 cos - x2 sin, y2 = x2 cos + x1 sin, cos and sin from the table
 * ([positions][half] each) of the layer's base. A work-item per token, head,
 * Q or K, and pair. */
__kernel void rotary_rope(__global float *qkv, __global const int *positions, __global const float *cos_t,
                          __global const float *sin_t, int hidden, int head_dim, int tokens) {
    const int pw = head_dim / 2, heads = hidden / head_dim;
    const size_t per = (size_t)2 * heads * pw;
    const size_t n = (size_t)tokens * per;
    for (size_t g = get_global_id(0); g < n; g += get_global_size(0)) {
        const int t = g / per, rest = g % per;
        const int which = rest / (heads * pw), hp = rest % (heads * pw);
        const int head = hp / pw, p = hp % pw;
        __global float *x = qkv + (size_t)t * 3 * hidden + which * hidden + head * head_dim;
        const size_t at = (size_t)positions[t] * pw + p;
        const float cs = cos_t[at], sn = sin_t[at];
        const float x1 = x[p], x2 = x[p + pw];
        x[p] = x1 * cs - x2 * sn;
        x[p + pw] = x2 * cs + x1 * sn;
    }
}

float rotary_silu(float v) { return v / (1.0f + exp(-v)); }

/* out[t, j] = act(gate[t, j]) * up[t, j] for j < width, each operand at
 * its own row stride: GELU (erf) for act 1, SiLU for act 2. */
__kernel void rotary_gated(__global const float *gate, int ld_gate, __global const float *up, int ld_up,
                           __global float *out, int width, int tokens, int act) {
    const size_t n = (size_t)tokens * width;
    for (size_t g = get_global_id(0); g < n; g += get_global_size(0)) {
        const size_t t = g / width, j = g % width;
        const float v = gate[t * ld_gate + j];
        out[g] = (act == 2 ? rotary_silu(v) : gelu(v)) * up[t * ld_up + j];
    }
}

/* attention over F32 qkv into ctx, a group per query, head and row, as the
 * general kernel; with window >= 0 query i reads only the keys j with
 * |i - j| <= window. */
__kernel __attribute__((reqd_work_group_size(BLOCK, 1, 1))) void rotary_attention(
    __global const float *qkv, __global const int *mask, __global const int *rows, int hidden, int head_dim,
    float scale, int window, __global float *ctx, __local float *sm) {
    const int i = get_group_id(0), head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);
    const int start = rows[2 * r], len = rows[2 * r + 1];
    if (i >= len) return;
    const int lo = window < 0 ? 0 : max(0, i - window), hi = window < 0 ? len : min(len, i + window + 1);
    __local float *qi = sm;
    __local float *score = qi + head_dim;
    const int lid = get_local_id(0);
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int lanes = get_max_sub_group_size(), groups_of_lanes = get_num_sub_groups();
    const int stride = 3 * hidden, col = head * head_dim;
    __global const int *m = mask + start;
    __global const float *base = qkv + (size_t)start * stride + col;
    for (int d = lid; d < head_dim; d += BLOCK) qi[d] = base[(size_t)i * stride + d];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lo + sg; j < hi; j += groups_of_lanes) {
        if (m[j] == 0) continue;
        __global const float *krow = base + (size_t)j * stride + hidden;
        float s = 0.0f;
        for (int d = lane; d < head_dim; d += lanes) s += qi[d] * krow[d];
        s = sub_group_reduce_add(s);
        if (lane == 0) score[j] = s * scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mx = -INFINITY;
    for (int j = lo + lid; j < hi; j += BLOCK)
        if (m[j] != 0) mx = fmax(mx, score[j]);
    mx = work_group_reduce_max(mx);
    float sum = 0.0f;
    for (int j = lo + lid; j < hi; j += BLOCK) {
        float e = 0.0f;
        if (m[j] != 0) {
            e = exp(score[j] - mx);
            sum += e;
        }
        score[j] = e;
    }
    sum = work_group_reduce_add(sum);
    const float inv = 1.0f / sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t at = (size_t)(start + i) * hidden + col;
    for (int d = lid; d < head_dim; d += BLOCK) {
        float c = 0.0f;
        for (int j = lo; j < hi; j++) {
            if (m[j] == 0) continue;
            c += score[j] * inv * base[(size_t)j * stride + 2 * hidden + d];
        }
        ctx[at + d] = c;
    }
}

/* attention over F32 qkv into ctx as the tiled kernels, with window >= 0
 * query i reading only the keys j with |i - j| <= window: a group walks
 * just the keys some query of its own reaches. */
#define ROTARY_FLASH(NAME, HD)                                                                                     \
    __kernel __attribute__((reqd_work_group_size(QUERIES, 1, 1))) void NAME(                                       \
        __global const float *qkv, __global const int *mask, __global const int *rows, int hidden, float scale,    \
        int window, __global float *ctx) {                                                                         \
        __local float4 ks[KEYS][HD / 4];                                                                           \
        __local float4 vs[KEYS][HD / 4];                                                                           \
        __local int live[KEYS];                                                                                    \
        const int head = get_group_id(1), r = get_num_groups(2) - 1 - get_group_id(2);                             \
        const int start = rows[2 * r], len = rows[2 * r + 1];                                                      \
        const int i0 = get_group_id(0) * QUERIES, i = i0 + get_local_id(0);                                       \
        if (i0 >= len) return;                                                                                     \
        const int lid = get_local_id(0);                                                                           \
        const int stride = 3 * hidden, col = head * HD;                                                            \
        const bool mine = i < len;                                                                                 \
        const int lo = window < 0 ? 0 : max(0, i0 - window);                                                       \
        const int hi = window < 0 ? len : min(len, i0 + QUERIES + window);                                         \
        float4 q[HD / 4], acc[HD / 4];                                                                             \
        __global const float *qrow = qkv + (size_t)(start + (mine ? i : 0)) * stride + col;                        \
        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) {                                     \
            q[d] = vload4(d, qrow) * scale;                                                                        \
            acc[d] = (float4)(0.0f);                                                                               \
        }                                                                                                          \
        float m = -INFINITY, l = 0.0f;                                                                             \
        for (int j0 = lo; j0 < hi; j0 += KEYS) {                                                                   \
            const int n = min(KEYS, hi - j0);                                                                      \
            for (int e = lid; e < n * (HD / 4); e += QUERIES) {                                                    \
                const int j = e / (HD / 4), d = e % (HD / 4);                                                      \
                __global const float *kv = qkv + (size_t)(start + j0 + j) * stride + col;                          \
                ks[j][d] = vload4(d, kv + hidden);                                                                 \
                vs[j][d] = vload4(d, kv + 2 * hidden);                                                             \
            }                                                                                                      \
            for (int j = lid; j < n; j += QUERIES) live[j] = mask[start + j0 + j];                                 \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
            if (mine) {                                                                                            \
                for (int j = 0; j < n; j++) {                                                                      \
                    if (live[j] == 0 || (window >= 0 && abs(i - (j0 + j)) > window)) continue;                     \
                    float4 s4 = q[0] * ks[j][0];                                                                   \
                    __attribute__((opencl_unroll_hint)) for (int d = 1; d < HD / 4; d++) s4 = fma(q[d], ks[j][d], s4); \
                    const float s = (s4.x + s4.y) + (s4.z + s4.w);                                                 \
                    if (s > m) {                                                                                   \
                        const float c = exp(m - s);                                                                \
                        l *= c;                                                                                    \
                        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) acc[d] *= c;          \
                        m = s;                                                                                     \
                    }                                                                                              \
                    const float p = exp(s - m);                                                                    \
                    l += p;                                                                                        \
                    __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) acc[d] = fma(p, vs[j][d], acc[d]); \
                }                                                                                                  \
            }                                                                                                      \
            barrier(CLK_LOCAL_MEM_FENCE);                                                                          \
        }                                                                                                          \
        if (!mine) return;                                                                                         \
        const float inv = 1.0f / l;                                                                                \
        __global float *out = ctx + (size_t)(start + i) * hidden + col;                                            \
        __attribute__((opencl_unroll_hint)) for (int d = 0; d < HD / 4; d++) vstore4(acc[d] * inv, d, out);        \
    }

ROTARY_FLASH(rotary_attention_32, 32)
ROTARY_FLASH(rotary_attention_64, 64)
ROTARY_FLASH(rotary_attention_128, 128)

/* src narrowed to F16 into dst, n values, saturating at F16's largest
 * finite value as cuda and metal do: a finite value past it (a gated
 * middle product of 90000) becomes +/-65504, not infinity. The compares
 * are false for NaN, so NaN stays NaN. */
__kernel void rotary_narrow(__global const float *src, ulong n, __global half *dst) {
    const float f16_max = 65504.0f;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        const float v = src[i];
        dst[i] = convert_half(v > f16_max ? f16_max : v < -f16_max ? -f16_max : v);
    }
}

/* a / b rounded to nearest, as the host's f32 division is. OpenCL C lets
 * a plain f32 divide be off by 2.5 ulp, and the driver builds it that way,
 * which moves a value on a bucket edge into the next bucket. The driver's
 * quotient is moved one ulp at a time while that makes the residual
 * a - q * b, exact under fma, smaller; a quotient of two floats is never a
 * midpoint between two, so the smallest residual is the rounded quotient. */
float divide_rn(float a, float b) {
    float q = a / b;
    if (!isfinite(q)) return q;
    float r = fabs(fma(-q, b, a));
    for (int i = 0; i < 4; i++) {
        const float up = nextafter(q, INFINITY);
        const float down = nextafter(q, -INFINITY);
        const float ru = fabs(fma(-up, b, a));
        const float rd = fabs(fma(-down, b, a));
        if (ru < r) {
            q = up;
            r = ru;
        } else if (rd < r) {
            q = down;
            r = rd;
        } else {
            break;
        }
    }
    return q;
}

/* int8 and ubinary codes, bit for bit with core/src/quantize.rs. out is a
 * separate buffer so the write never races the read of x. */
/* The quantize kernels store the flat index of a value that is NaN or
 * infinite in *bad, a word of host memory the host sets to INT_MAX before
 * each run, so a run of finite values sends nothing back: a broken run is
 * refused, never coded (#2517). isfinite, as lstm_step uses: these
 * kernels build with no fast-math flag. */
static inline bool not_finite(float v) { return !isfinite(v); }

__kernel void quantize_int8(__global const float *x, __global const float *ranges, __global char *out, int rows,
                            int dim, __global int *bad) {
    const size_t n = (size_t)rows * (size_t)dim;
    for (size_t i = get_global_id(0); i < n; i += get_global_size(0)) {
        if (not_finite(x[i])) *bad = (int)i;
        const int d = (int)(i % (size_t)dim);
        const float lo = ranges[d];
        const float hi = ranges[(size_t)dim + (size_t)d];
        float step = divide_rn(hi - lo, 255.0f);
        if (step == 0.0f) step = 1.0f;
        float q = floor(divide_rn(x[i] - lo, step));
        q = clamp(q, 0.0f, 255.0f);
        const int qi = isnan(q) ? 0 : (int)q;
        out[i] = (char)(qi - 128);
    }
}

__kernel void quantize_ubinary(__global const float *x, __global uchar *out, int rows, int dim, __global int *bad) {
    const int row_bytes = (dim + 7) / 8;
    const size_t n = (size_t)rows * (size_t)row_bytes;
    for (size_t bi = get_global_id(0); bi < n; bi += get_global_size(0)) {
        const int r = (int)(bi / (size_t)row_bytes);
        const int b = (int)(bi % (size_t)row_bytes);
        __global const float *row = x + (size_t)r * (size_t)dim;
        const int base = b * 8;
        uchar byte = 0;
        for (int i = 0; i < 8; i++) {
            const int d = base + i;
            if (d >= dim) break;
            if (not_finite(row[d])) *bad = r * dim + d;
            if (row[d] > 0.0f) byte = (uchar)(byte | (0x80u >> i));
        }
        out[bi] = byte;
    }
}
