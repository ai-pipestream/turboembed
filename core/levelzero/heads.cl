/* SPDX-License-Identifier: Apache-2.0
 *
 * OpenCL C 3.0 kernels for the GLiNER, GLiNER2, and GLiREL device heads on
 * Intel GPUs via Level Zero (turbo::device::{gliner, gliner2, glirel}, #2924).
 *
 * Compiled to SPIR-V by core/build.rs as OUT_DIR/levelzero_heads.spv.
 * Uses pure local-memory reductions with no fixed subgroup-width assumption.
 */

#ifdef cl_khr_fp64
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define HAVE_FP64 1
#else
#define HAVE_FP64 0
#endif

#define BAD_INPUT (1u << 0)
#define BAD_ACTIVATION (1u << 1)
#define BAD_RECURRENT (1u << 2)
#define BAD_SCORE (1u << 3)

typedef struct {
    int span_idx;
    int label;
    float logit;
    float score;
} CompactCandidate;

inline float dev_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

inline void flag_bad(__global volatile uint *bad_flag, uint bit) {
    atomic_or((__global uint *)bad_flag, bit);
}

__kernel void head_zero_u32(__global uint *dst, ulong count) {
    const ulong idx = (ulong)get_global_id(0);
    const ulong stride = (ulong)get_global_size(0);
    for (ulong i = idx; i < count; i += stride) {
        dst[i] = 0u;
    }
}

__kernel void head_check_finite(
    __global const float *data,
    ulong n,
    __global volatile uint *bad_flag,
    uint bit
) {
    const ulong idx = (ulong)get_global_id(0);
    const ulong stride = (ulong)get_global_size(0);
    for (ulong i = idx; i < n; i += stride) {
        if (!isfinite(data[i])) {
            flag_bad(bad_flag, bit);
        }
    }
}

/* Tiled F32 NT GEMM: C[M, N] = epilogue(A[M, K] * B[N, K]^T + bias).
 * Work-group size: [16, 16, 1] (256 items). Each work-group computes a
 * 64 x 64 output tile with BK = 16; each work-item accumulates 4 x 4 outputs. */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void head_gemm_nt_f32(
    __global const float *a,
    __global const float *b,
    __global const float *bias,
    __global float *c,
    int M,
    int N,
    int K,
    int has_bias,
    int relu,
    __global volatile uint *bad_flag,
    uint bad_bit
) {
    __local float as[16][65];
    __local float bs[16][65];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int tid = ly * 16 + lx;
    const int m0 = (int)get_group_id(1) * 64;
    const int n0 = (int)get_group_id(0) * 64;

    float acc[4][4];
    for (int j = 0; j < 4; j++) {
        const int gn = n0 + lx + j * 16;
        const float bval = (has_bias && gn < N) ? bias[gn] : 0.0f;
        for (int i = 0; i < 4; i++) {
            acc[i][j] = bval;
        }
    }

    const int load_r = tid >> 2;
    const int load_c = (tid & 3) << 2;

    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gr_a = m0 + load_r;
        const int gr_b = n0 + load_r;
        for (int q = 0; q < 4; q++) {
            const int gk = k0 + load_c + q;
            as[load_c + q][load_r] = (gr_a < M && gk < K) ? a[(ulong)gr_a * (ulong)K + (ulong)gk] : 0.0f;
            bs[load_c + q][load_r] = (gr_b < N && gk < K) ? b[(ulong)gr_b * (ulong)K + (ulong)gk] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            float af[4];
            float bf[4];
            for (int i = 0; i < 4; i++) af[i] = as[k][ly + i * 16];
            for (int j = 0; j < 4; j++) bf[j] = bs[k][lx + j * 16];
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    acc[i][j] = fma(af[i], bf[j], acc[i][j]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 4; i++) {
        const int gm = m0 + ly + i * 16;
        if (gm < M) {
            for (int j = 0; j < 4; j++) {
                const int gn = n0 + lx + j * 16;
                if (gn < N) {
                    float val = acc[i][j];
                    if (!isfinite(val)) flag_bad(bad_flag, bad_bit);
                    if (relu) val = fmax(val, 0.0f);
                    c[(ulong)gm * (ulong)N + (ulong)gn] = val;
                }
            }
        }
    }
}

/* Fused tiled bilinear-MLP scorer over (left, right) index pairs and folded
 * query vectors. Work-group size: [16, 16, 1] (32 x 32 tile, 2 x 2 per item).
 * Writes -INFINITY when pair.y < 0 (trailing invalid GLiNER2 spans). */
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void head_score_factored_pairs(
    __global const float *left,
    __global const float *right,
    __global const float *pair_bias,
    __global const int *pairs,
    int num_pairs,
    __global const float *queries,
    __global const float *query_bias,
    int num_queries,
    int F,
    int has_pair_bias,
    int has_query_bias,
    int apply_relu,
    int write_scores,
    int query_major,
    __global float *out_logits,
    __global float *out_scores,
    __global volatile uint *bad_flag,
    uint bad_bit
) {
    __local float sp[32][17];
    __local float qs[16][33];
    __local int pair_a[32];
    __local int pair_b[32];
    __local float pb[16];

    const int lx = (int)get_local_id(0);
    const int ly = (int)get_local_id(1);
    const int tid = ly * 16 + lx;
    const int q0 = (int)get_group_id(0) * 32;
    const int p0 = (int)get_group_id(1) * 32;

    if (tid < 32) {
        const int gp = p0 + tid;
        if (gp < num_pairs) {
            pair_a[tid] = pairs[(ulong)gp * 2UL];
            pair_b[tid] = pairs[(ulong)gp * 2UL + 1UL];
        } else {
            pair_a[tid] = -1;
            pair_b[tid] = -1;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc[2][2];
    for (int j = 0; j < 2; j++) {
        const int gq = q0 + lx + j * 16;
        const float qb = (has_query_bias && gq < num_queries) ? query_bias[gq] : 0.0f;
        acc[0][j] = qb;
        acc[1][j] = qb;
    }

    const int load_r = tid >> 3;
    const int load_c = (tid & 7) << 1;

    for (int k0 = 0; k0 < F; k0 += 16) {
        if (tid < 16) {
            pb[tid] = (has_pair_bias && (k0 + tid) < F) ? pair_bias[k0 + tid] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const int pa = pair_a[load_r];
        const int pbx = pair_b[load_r];
        const int gq_load = q0 + load_r;
        for (int u = 0; u < 2; u++) {
            const int kc = load_c + u;
            const int gk = k0 + kc;
            float sv = 0.0f;
            if (pa >= 0 && pbx >= 0 && gk < F) {
                sv = left[(ulong)pa * (ulong)F + (ulong)gk] + right[(ulong)pbx * (ulong)F + (ulong)gk] + pb[kc];
                if (apply_relu) sv = fmax(sv, 0.0f);
            }
            sp[load_r][kc] = sv;
            qs[kc][load_r] = (gq_load < num_queries && gk < F)
                ? queries[(ulong)gq_load * (ulong)F + (ulong)gk]
                : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < 16; k++) {
            const float s0 = sp[ly][k];
            const float s1 = sp[ly + 16][k];
            const float qv0 = qs[k][lx];
            const float qv1 = qs[k][lx + 16];
            acc[0][0] = fma(s0, qv0, acc[0][0]);
            acc[0][1] = fma(s0, qv1, acc[0][1]);
            acc[1][0] = fma(s1, qv0, acc[1][0]);
            acc[1][1] = fma(s1, qv1, acc[1][1]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (int i = 0; i < 2; i++) {
        const int m = ly + i * 16;
        const int gp = p0 + m;
        if (gp < num_pairs) {
            const int invalid = pair_b[m] < 0;
            for (int j = 0; j < 2; j++) {
                const int gq = q0 + lx + j * 16;
                if (gq < num_queries) {
                    const ulong idx = query_major
                        ? ((ulong)gq * (ulong)num_pairs + (ulong)gp)
                        : ((ulong)gp * (ulong)num_queries + (ulong)gq);
                    if (invalid) {
                        out_logits[idx] = -INFINITY;
                        if (write_scores) out_scores[idx] = 0.0f;
                    } else {
                        const float logit = acc[i][j];
                        if (!isfinite(logit)) flag_bad(bad_flag, bad_bit);
                        out_logits[idx] = logit;
                        if (write_scores) out_scores[idx] = dev_sigmoid(logit);
                    }
                }
            }
        }
    }
}

/* Bidirectional LSTM single-step kernel.
 * Work-group size: [16, 8, 1] (8 hidden units per group, 16 items per dot).
 * grid groups: [ceil(H / 8), 2, 1]. */
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void head_bilstm_step(
    __global const float *proj,
    __global const float *u_hh,
    __global const float *state_in,
    __global float *state_out,
    __global float *cell,
    __global float *out,
    int n,
    int H,
    int step,
    __global volatile uint *bad_flag,
    uint bad_bit,
    __local float *s_state
) {
    __local float r0[8][16];
    __local float r1[8][16];
    __local float r2[8][16];
    __local float r3[8][16];

    const int lane = (int)get_local_id(0);
    const int wy = (int)get_local_id(1);
    const int tid = wy * 16 + lane;
    const int dir = (int)get_group_id(1);
    const int j = (int)get_group_id(0) * 8 + wy;

    if (step > 0) {
        const __global float *st_dir = state_in + (ulong)dir * (ulong)H;
        for (int k = tid; k < H; k += 128) {
            s_state[k] = st_dir[k];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int t = (dir == 0) ? step : (n - 1 - step);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (step > 0 && j < H) {
        const __global float *u_dir = u_hh + (ulong)dir * 4UL * (ulong)H * (ulong)H;
        const __global float *u0 = u_dir + (ulong)j * (ulong)H;
        const __global float *u1 = u_dir + (ulong)(H + j) * (ulong)H;
        const __global float *u2 = u_dir + (ulong)(2 * H + j) * (ulong)H;
        const __global float *u3 = u_dir + (ulong)(3 * H + j) * (ulong)H;
        for (int k = lane; k < H; k += 16) {
            const float s = s_state[k];
            a0 = fma(u0[k], s, a0);
            a1 = fma(u1[k], s, a1);
            a2 = fma(u2[k], s, a2);
            a3 = fma(u3[k], s, a3);
        }
    }
    r0[wy][lane] = a0;
    r1[wy][lane] = a1;
    r2[wy][lane] = a2;
    r3[wy][lane] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int off = 8; off > 0; off >>= 1) {
        if (lane < off) {
            r0[wy][lane] += r0[wy][lane + off];
            r1[wy][lane] += r1[wy][lane + off];
            r2[wy][lane] += r2[wy][lane + off];
            r3[wy][lane] += r3[wy][lane + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0 && j < H) {
        const __global float *p_row = proj + (ulong)t * (ulong)(8 * H) + (ulong)dir * (ulong)(4 * H);
        const float gi = p_row[j] + r0[wy][0];
        const float gf = p_row[H + j] + r1[wy][0];
        const float gg = p_row[2 * H + j] + r2[wy][0];
        const float go = p_row[3 * H + j] + r3[wy][0];
        const ulong at = (ulong)dir * (ulong)H + (ulong)j;
        const float c = dev_sigmoid(gf) * cell[at] + dev_sigmoid(gi) * tanh(gg);
        const float st = dev_sigmoid(go) * tanh(c);
        if (!(isfinite(gi) && isfinite(gf) && isfinite(gg) && isfinite(go) && isfinite(st))) {
            flag_bad(bad_flag, bad_bit);
        }
        cell[at] = c;
        state_out[at] = st;
        out[(ulong)t * (ulong)(2 * H) + (ulong)dir * (ulong)H + (ulong)j] = st;
    }
}

/* ---- GLiNER token-level & compaction kernels ---- */

__kernel void head_build_token_features(
    __global const float *tok,
    __global const float *lbl,
    __global float *out,
    int n_words,
    int n_labels,
    int D
) {
    const ulong width = 3UL * (ulong)D;
    const ulong total = (ulong)n_words * (ulong)n_labels * width;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const ulong row = idx / width;
        const int col = (int)(idx % width);
        const ulong w = row / (ulong)n_labels;
        const ulong l = row % (ulong)n_labels;
        const __global float *t = tok + w * (ulong)(2 * D);
        const __global float *p = lbl + l * (ulong)(2 * D);
        float val;
        if (col < D) {
            val = t[col];
        } else if (col < 2 * D) {
            val = p[col - D];
        } else {
            const int k = col - 2 * D;
            val = t[D + k] * p[D + k];
        }
        out[idx] = val;
    }
}

__kernel void head_reduce_token_spans(
    __global const float *tok_logits,
    __global const int *pairs,
    int num_spans,
    int n_labels,
    __global float *out_logits,
    __global float *out_scores,
    __global volatile uint *bad_flag
) {
    const ulong total = (ulong)num_spans * (ulong)n_labels;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const int s = (int)(idx / (ulong)n_labels);
        const int l = (int)(idx % (ulong)n_labels);
        const int start = pairs[(ulong)s * 2UL];
        const int end = pairs[(ulong)s * 2UL + 1UL];
        const float start_score = tok_logits[((ulong)start * (ulong)n_labels + (ulong)l) * 3UL];
        const float end_score = tok_logits[((ulong)end * (ulong)n_labels + (ulong)l) * 3UL + 1UL];
        float inside = INFINITY;
        for (int t = start; t <= end; t++) {
            const float v = tok_logits[((ulong)t * (ulong)n_labels + (ulong)l) * 3UL + 2UL];
            if (!isfinite(v)) flag_bad(bad_flag, BAD_SCORE);
            inside = fmin(inside, v);
        }
        const float logit = fmin(fmin(start_score, end_score), inside);
        if (!isfinite(logit)) flag_bad(bad_flag, BAD_SCORE);
        out_logits[idx] = logit;
        out_scores[idx] = dev_sigmoid(logit);
    }
}

__kernel void head_compact_candidates(
    __global const float *logits,
    __global const float *scores,
    int num_spans,
    int n_labels,
    float threshold,
    __global CompactCandidate *out,
    __global volatile uint *count,
    uint cap
) {
    const ulong total = (ulong)num_spans * (ulong)n_labels;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const float logit = logits[idx];
        const float score = scores[idx];
        const int keep = isfinite(logit) && isfinite(score) &&
            (score > threshold || (threshold == 0.5f && logit > 0.0f && score >= 0.5f));
        if (keep) {
            const uint slot = atomic_add((__global uint *)count, 1u);
            if (slot < cap) {
                CompactCandidate c;
                c.span_idx = (int)(idx / (ulong)n_labels);
                c.label = (int)(idx % (ulong)n_labels);
                c.logit = logit;
                c.score = score;
                out[slot] = c;
            }
        }
    }
}

/* ---- GLiNER2 kernels ---- */

__kernel void head_argmax_counts(
    __global const float *logits,
    int n_tasks,
    int n_classes,
    int max_pos,
    __global int *out_counts
) {
    const int t = (int)get_global_id(0);
    if (t >= n_tasks) return;
    const __global float *row = logits + (ulong)t * (ulong)n_classes;
    int best = 0;
    float best_v = row[0];
    for (int i = 1; i < n_classes; i++) {
        if (row[i] > best_v) {
            best_v = row[i];
            best = i;
        }
    }
    out_counts[t] = best < max_pos ? best : max_pos;
}

/* Flat job tuple: 5 ints per job [field_idx, k_steps, out_base, field_offset, n_fields].
 * Work-group size: [16, 8, 1]. Dynamic local memory: 2 * D * sizeof(float). */
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void head_gru_fields(
    __global const int *jobs,
    __global const float *fields,
    __global const float *pos_gi,
    __global const float *hh_w,
    __global const float *hh_b,
    __global float *step_y,
    int D,
    __global volatile uint *bad_flag,
    __local float *smem
) {
    __local float rr[8][16];
    __local float rz[8][16];
    __local float rn[8][16];

    __local float *h = smem;
    __local float *next_h = smem + D;

    const int lane = (int)get_local_id(0);
    const int wy = (int)get_local_id(1);
    const int tid = wy * 16 + lane;
    const ulong jb = (ulong)get_group_id(0) * 5UL;
    const int field_idx = jobs[jb + 0];
    const int k_steps = jobs[jb + 1];
    const int out_base = jobs[jb + 2];
    const int field_offset = jobs[jb + 3];
    const int n_fields = jobs[jb + 4];

    const __global float *fvec = fields + (ulong)field_idx * (ulong)D;
    for (int j = tid; j < D; j += 128) h[j] = fvec[j];
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int t = 0; t < k_steps; t++) {
        const __global float *gi = pos_gi + (ulong)t * (ulong)(3 * D);
        const ulong dst_row = (ulong)out_base + (ulong)t * (ulong)n_fields + (ulong)field_offset;
        __global float *y_row = step_y + dst_row * (ulong)D;

        for (int j0 = 0; j0 < D; j0 += 8) {
            const int j = j0 + wy;
            float ar = 0.0f, az = 0.0f, an = 0.0f;
            if (j < D) {
                const __global float *w_r = hh_w + (ulong)j * (ulong)D;
                const __global float *w_z = hh_w + (ulong)(D + j) * (ulong)D;
                const __global float *w_n = hh_w + (ulong)(2 * D + j) * (ulong)D;
                for (int k = lane; k < D; k += 16) {
                    const float hv = h[k];
                    ar = fma(w_r[k], hv, ar);
                    az = fma(w_z[k], hv, az);
                    an = fma(w_n[k], hv, an);
                }
            }
            rr[wy][lane] = ar;
            rz[wy][lane] = az;
            rn[wy][lane] = an;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = 8; off > 0; off >>= 1) {
                if (lane < off) {
                    rr[wy][lane] += rr[wy][lane + off];
                    rz[wy][lane] += rz[wy][lane + off];
                    rn[wy][lane] += rn[wy][lane + off];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lane == 0 && j < D) {
                const float gh_r = rr[wy][0] + hh_b[j];
                const float gh_z = rz[wy][0] + hh_b[D + j];
                const float gh_n = rn[wy][0] + hh_b[2 * D + j];
                const float r = dev_sigmoid(gi[j] + gh_r);
                const float z = dev_sigmoid(gi[D + j] + gh_z);
                const float g = tanh(gi[2 * D + j] + r * gh_n);
                const float nh = (1.0f - z) * g + z * h[j];
                const float yv = nh + fvec[j];
                if (!isfinite(yv)) flag_bad(bad_flag, BAD_RECURRENT);
                next_h[j] = nh;
                y_row[j] = yv;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        __local float *tmp = h;
        h = next_h;
        next_h = tmp;
    }
}

/* 4-head instance self-attention. Work-group size: [32, 1, 1] per (head, instance). */
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void head_instance_mha(
    __global const float *qkv,
    __global const int *spans,
    int num_inst,
    __global float *ctx,
    int M_tr
) {
    __local float red[32];
    const int head = (int)get_group_id(0);
    const int inst = (int)get_group_id(1);
    const int lane = (int)get_local_id(0);
    if (inst >= num_inst) return;

    const int q_start = spans[(ulong)inst * 2UL];
    const int n_fields = spans[(ulong)inst * 2UL + 1UL];
    const int hd = M_tr / 4;
    const float scale = rsqrt((float)hd);
    const ulong stride3 = 3UL * (ulong)M_tr;
    const ulong h_off = (ulong)head * (ulong)hd;

    for (int i = 0; i < n_fields; i++) {
        const ulong qi_row = (ulong)(q_start + i);
        const __global float *q_i = qkv + qi_row * stride3 + h_off;
        float top = -INFINITY;
        for (int j = 0; j < n_fields; j++) {
            const __global float *k_j = qkv + (ulong)(q_start + j) * stride3 + (ulong)M_tr + h_off;
            float dot = 0.0f;
            for (int d = lane; d < hd; d += 32) dot = fma(q_i[d], k_j[d], dot);
            red[lane] = dot;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = 16; off > 0; off >>= 1) {
                if (lane < off) red[lane] += red[lane + off];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            top = fmax(top, red[0] * scale);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float denom = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            ctx[qi_row * (ulong)M_tr + h_off + (ulong)d] = 0.0f;
        }
        for (int j = 0; j < n_fields; j++) {
            const ulong qj_base = (ulong)(q_start + j) * stride3;
            const __global float *k_j = qkv + qj_base + (ulong)M_tr + h_off;
            const __global float *v_j = qkv + qj_base + 2UL * (ulong)M_tr + h_off;
            float dot = 0.0f;
            for (int d = lane; d < hd; d += 32) dot = fma(q_i[d], k_j[d], dot);
            red[lane] = dot;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = 16; off > 0; off >>= 1) {
                if (lane < off) red[lane] += red[lane + off];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            const float w = exp(red[0] * scale - top);
            denom += w;
            for (int d = lane; d < hd; d += 32) {
                ctx[qi_row * (ulong)M_tr + h_off + (ulong)d] += w * v_j[d];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float inv = 1.0f / denom;
        for (int d = lane; d < hd; d += 32) {
            ctx[qi_row * (ulong)M_tr + h_off + (ulong)d] *= inv;
        }
    }
}

/* Post-norm residual + LayerNorm (eps = 1e-5) using F64 when supported. */
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void head_residual_layernorm(
    __global float *x,
    __global const float *add,
    __global const float *weight,
    __global const float *bias,
    int rows,
    int cols,
    __global volatile uint *bad_flag
) {
#if HAVE_FP64
    __local double red[128];
    const int tid = (int)get_local_id(0);
    for (int r = (int)get_group_id(0); r < rows; r += (int)get_num_groups(0)) {
        __global float *row = x + (ulong)r * (ulong)cols;
        const __global float *arow = add + (ulong)r * (ulong)cols;
        double sum = 0.0;
        for (int j = tid; j < cols; j += 128) {
            const float v = row[j] + arow[j];
            row[j] = v;
            sum += (double)v;
        }
        red[tid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const double mean = red[0] / (double)cols;
        barrier(CLK_LOCAL_MEM_FENCE);

        double sq = 0.0;
        for (int j = tid; j < cols; j += 128) {
            const double d = (double)row[j] - mean;
            sq += d * d;
        }
        red[tid] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const double scale = 1.0 / sqrt(red[0] / (double)cols + 1e-5);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int j = tid; j < cols; j += 128) {
            const float out_v = (float)(((double)row[j] - mean) * scale * (double)weight[j] + (double)bias[j]);
            if (!isfinite(out_v)) flag_bad(bad_flag, BAD_ACTIVATION);
            row[j] = out_v;
        }
    }
#else
    __local float red[128];
    const int tid = (int)get_local_id(0);
    for (int r = (int)get_group_id(0); r < rows; r += (int)get_num_groups(0)) {
        __global float *row = x + (ulong)r * (ulong)cols;
        const __global float *arow = add + (ulong)r * (ulong)cols;
        float sum = 0.0f;
        for (int j = tid; j < cols; j += 128) {
            const float v = row[j] + arow[j];
            row[j] = v;
            sum += v;
        }
        red[tid] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float mean = red[0] / (float)cols;
        barrier(CLK_LOCAL_MEM_FENCE);

        float sq = 0.0f;
        for (int j = tid; j < cols; j += 128) {
            const float d = row[j] - mean;
            sq = fma(d, d, sq);
        }
        red[tid] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 64; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float scale = rsqrt(red[0] / (float)cols + 1e-5f);
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int j = tid; j < cols; j += 128) {
            const float out_v = (row[j] - mean) * scale * weight[j] + bias[j];
            if (!isfinite(out_v)) flag_bad(bad_flag, BAD_ACTIVATION);
            row[j] = out_v;
        }
    }
#endif
}

__kernel void head_concat_two_rows(
    __global const float *a,
    int ca,
    __global const float *b,
    int cb,
    __global float *dst,
    int rows
) {
    const ulong total_cols = (ulong)ca + (ulong)cb;
    const ulong total = (ulong)rows * total_cols;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const ulong r = idx / total_cols;
        const int c = (int)(idx % total_cols);
        dst[idx] = c < ca ? a[r * (ulong)ca + (ulong)c] : b[r * (ulong)cb + (ulong)(c - ca)];
    }
}

__kernel void head_build_gliner2_span_pairs(__global int *pairs, int n_words, int max_width) {
    const ulong mw = (ulong)max_width;
    const ulong total = (ulong)n_words * mw;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const int i = (int)(idx / mw);
        const int w = (int)(idx % mw);
        pairs[idx * 2UL] = i;
        pairs[idx * 2UL + 1UL] = ((long)i + (long)w < (long)n_words) ? (i + w) : -1;
    }
}

/* ---- GLiREL kernels ---- */

__kernel void head_mean_label_pairs(
    __global const float *src,
    __global float *dst,
    int n_labels,
    int H
) {
    const ulong total = (ulong)n_labels * (ulong)H;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const ulong l = idx / (ulong)H;
        const int j = (int)(idx % (ulong)H);
        const __global float *pair = src + l * (ulong)(2 * H);
        dst[idx] = 0.5f * (pair[j] + pair[H + j]);
    }
}

__kernel void head_gather_entity_words(
    __global const float *lstm,
    __global const int *entities,
    __global float *first_out,
    __global float *last_out,
    int n_ent,
    int H
) {
    const ulong total = (ulong)n_ent * (ulong)H;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const ulong k = idx / (ulong)H;
        const int j = (int)(idx % (ulong)H);
        const int s = entities[k * 2UL];
        const int e = entities[k * 2UL + 1UL];
        first_out[idx] = lstm[(ulong)s * (ulong)H + (ulong)j];
        last_out[idx] = lstm[(ulong)e * (ulong)H + (ulong)j];
    }
}

__kernel void head_add_two_bias_relu(
    __global const float *a,
    __global const float *b,
    __global const float *bias,
    __global float *out,
    int rows,
    int cols
) {
    const ulong total = (ulong)rows * (ulong)cols;
    const ulong stride = (ulong)get_global_size(0);
    for (ulong idx = (ulong)get_global_id(0); idx < total; idx += stride) {
        const int c = (int)(idx % (ulong)cols);
        out[idx] = fmax(a[idx] + b[idx] + bias[c], 0.0f);
    }
}
