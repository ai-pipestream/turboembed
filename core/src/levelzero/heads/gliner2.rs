//! GLiNER2 `count_lstm_v2` query generator and factored `SpanMarkerV0` span
//! scorer on Level Zero (#2924).

use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::gliner2_types::{LayerBuf, up, upload_layer};
pub(crate) use super::gliner2_types::{RunReq, Work};
use super::gpu::{Arg, Kernel};
use super::{
    BAD_ACTIVATION, BAD_INPUT, BAD_SCORE, CommonKernels, HeadCtx, Mem, bytes, context, copy_h2d_staged, drop_kernel,
    error, load_kernel, settle, to_i32,
};
use crate::device::gliner2::Gliner2Weights;
use crate::status::Result;

const ATTENTION_HEADS: i32 = 4;

pub(crate) struct Gliner2Head {
    ctx: Arc<HeadCtx>,
    common: CommonKernels,
    argmax_counts: ManuallyDrop<Kernel>,
    gru_fields: ManuallyDrop<Kernel>,
    instance_mha: ManuallyDrop<Kernel>,
    residual_ln: ManuallyDrop<Kernel>,
    concat_rows: ManuallyDrop<Kernel>,
    build_pairs: ManuallyDrop<Kernel>,
    width: i32,
    max_width: i32,
    count_inter: i32,
    count_classes: i32,
    max_pos: i32,
    tr_width: i32,
    tr_ffn: i32,
    out_inter0: i32,
    out_inter1: i32,
    start_inter: i32,
    end_inter: i32,
    span_inter: i32,
    count_w0: Mem,
    count_b0: Mem,
    count_w1: Mem,
    count_b1: Mem,
    pos_gi: Mem,
    gru_hh_w: Mem,
    gru_hh_b: Mem,
    tr_in_w: Mem,
    tr_in_b: Mem,
    layers: [LayerBuf; 2],
    out_w0: Mem,
    out_b0: Mem,
    out_w1: Mem,
    out_b1: Mem,
    out_w2: Mem,
    out_b2: Mem,
    start_w0: Mem,
    start_b0: Mem,
    start_w1: Mem,
    start_b1: Mem,
    end_w0: Mem,
    end_b0: Mem,
    end_w1: Mem,
    end_b1: Mem,
    first_start_w: Mem,
    first_end_w: Mem,
    first_bias: Mem,
    fold_w: Mem,
    last_b: Mem,
}

impl Drop for Gliner2Head {
    fn drop(&mut self) {
        self.common.drop_with(&self.ctx);
        drop_kernel(&self.ctx, &mut self.argmax_counts);
        drop_kernel(&self.ctx, &mut self.gru_fields);
        drop_kernel(&self.ctx, &mut self.instance_mha);
        drop_kernel(&self.ctx, &mut self.residual_ln);
        drop_kernel(&self.ctx, &mut self.concat_rows);
        drop_kernel(&self.ctx, &mut self.build_pairs);
    }
}

impl Gliner2Head {
    pub(crate) fn new(
        ordinal: u32,
        max_pos: usize,
        w: &Gliner2Weights<'_>,
        pos_gi: &[f32],
        fs_w: &[f32],
        fe_w: &[f32],
        fold_w: &[f32],
    ) -> Result<Self> {
        let ctx = context(ordinal)?;
        let common = CommonKernels::load(&ctx)?;
        let argmax_counts = load_kernel(&ctx, "head_argmax_counts", [256, 1, 1])?;
        let gru_fields = load_kernel(&ctx, "head_gru_fields", [16, 8, 1])?;
        let instance_mha = load_kernel(&ctx, "head_instance_mha", [32, 1, 1])?;
        let residual_ln = load_kernel(&ctx, "head_residual_layernorm", [128, 1, 1])?;
        let concat_rows = load_kernel(&ctx, "head_concat_two_rows", [256, 1, 1])?;
        let build_pairs = load_kernel(&ctx, "head_build_gliner2_span_pairs", [256, 1, 1])?;
        Ok(Self {
            width: to_i32("gliner2", "width", w.width)?,
            max_width: to_i32("gliner2", "max_width", w.max_width)?,
            count_inter: to_i32("gliner2", "count_inter", w.count_pred[0].out_dim)?,
            count_classes: to_i32("gliner2", "count_classes", w.count_pred[1].out_dim)?,
            max_pos: to_i32("gliner2", "max_pos", max_pos)?,
            tr_width: to_i32("gliner2", "tr_width", w.in_projector.out_dim)?,
            tr_ffn: to_i32("gliner2", "tr_ffn", w.layers[0].linear1.out_dim)?,
            out_inter0: to_i32("gliner2", "out_inter0", w.out_projector[0].out_dim)?,
            out_inter1: to_i32("gliner2", "out_inter1", w.out_projector[1].out_dim)?,
            start_inter: to_i32("gliner2", "start_inter", w.start[0].out_dim)?,
            end_inter: to_i32("gliner2", "end_inter", w.end[0].out_dim)?,
            span_inter: to_i32("gliner2", "span_inter", w.span_first.out_dim)?,
            count_w0: up(&ctx, w.count_pred[0].weight)?,
            count_b0: up(&ctx, w.count_pred[0].bias)?,
            count_w1: up(&ctx, w.count_pred[1].weight)?,
            count_b1: up(&ctx, w.count_pred[1].bias)?,
            pos_gi: up(&ctx, pos_gi)?,
            gru_hh_w: up(&ctx, w.gru_hh.weight)?,
            gru_hh_b: up(&ctx, w.gru_hh.bias)?,
            tr_in_w: up(&ctx, w.in_projector.weight)?,
            tr_in_b: up(&ctx, w.in_projector.bias)?,
            layers: [upload_layer(&ctx, &w.layers[0])?, upload_layer(&ctx, &w.layers[1])?],
            out_w0: up(&ctx, w.out_projector[0].weight)?,
            out_b0: up(&ctx, w.out_projector[0].bias)?,
            out_w1: up(&ctx, w.out_projector[1].weight)?,
            out_b1: up(&ctx, w.out_projector[1].bias)?,
            out_w2: up(&ctx, w.out_projector[2].weight)?,
            out_b2: up(&ctx, w.out_projector[2].bias)?,
            start_w0: up(&ctx, w.start[0].weight)?,
            start_b0: up(&ctx, w.start[0].bias)?,
            start_w1: up(&ctx, w.start[1].weight)?,
            start_b1: up(&ctx, w.start[1].bias)?,
            end_w0: up(&ctx, w.end[0].weight)?,
            end_b0: up(&ctx, w.end[0].bias)?,
            end_w1: up(&ctx, w.end[1].weight)?,
            end_b1: up(&ctx, w.end[1].bias)?,
            first_start_w: up(&ctx, fs_w)?,
            first_end_w: up(&ctx, fe_w)?,
            first_bias: up(&ctx, w.span_first.bias)?,
            fold_w: up(&ctx, fold_w)?,
            last_b: up(&ctx, w.span_last.bias)?,
            common,
            argmax_counts,
            gru_fields,
            instance_mha,
            residual_ln,
            concat_rows,
            build_pairs,
            ctx,
        })
    }

    pub(crate) fn run(&self, req: RunReq<'_>, w: &mut Work) -> Result<()> {
        let (d, mw, span_f) = (self.width as usize, self.max_width as usize, self.span_inter as usize);
        let (n, t, f_tot) = (req.n_words, req.task_field_counts.len(), req.total_fields);
        let num_spans = n * mw;
        let ctx = &self.ctx;

        let up_bytes = (n * d * 4).next_multiple_of(64)
            + (t * d * 4).next_multiple_of(64)
            + (f_tot * d * 4).next_multiple_of(64)
            + 64;
        let stage_up = w.stage_up.fit(ctx, up_bytes, true)? as *mut u8;
        let stage_down = w.stage_down.fit(ctx, (t * 4).next_multiple_of(64) + 64, true)? as *mut u8;
        let words_p = w.words.fit(ctx, n * d * 4, false)?;
        let p_rows_p = w.p_rows.fit(ctx, t * d * 4, false)?;
        let field_rows_p = w.field_rows.fit(ctx, f_tot * d * 4, false)?;
        let count_mid_p = w.count_mid.fit(ctx, t * (self.count_inter as usize) * 4, false)?;
        let count_logits_p = w.count_logits.fit(ctx, t * (self.count_classes as usize) * 4, false)?;
        let counts_dev_p = w.counts_dev.fit(ctx, t * 4, false)?;
        let word_mid_p = w.word_mid.fit(ctx, n * (self.start_inter.max(self.end_inter) as usize) * 4, false)?;
        let proj_s_p = w.proj_s.fit(ctx, n * d * 4, false)?;
        let proj_e_p = w.proj_e.fit(ctx, n * d * 4, false)?;
        let start_f_p = w.start_f.fit(ctx, n * span_f * 4, false)?;
        let end_f_p = w.end_f.fit(ctx, n * span_f * 4, false)?;
        let span_pairs_p = w.span_pairs.fit(ctx, num_spans * 2 * 4, false)?;
        let flags_p = w.flags.fit(ctx, 4, false)?;

        let mut q = ctx.c.lock_queue().map_err(error)?;
        let res = (|| -> Result<()> {
            let bad = flags_p as u64;
            let mut at = 0usize;
            self.common.zero_u32(ctx, &mut q, bad, 1)?;
            unsafe {
                copy_h2d_staged(ctx, &mut q, stage_up, &mut at, words_p, bytes(req.words))?;
                copy_h2d_staged(ctx, &mut q, stage_up, &mut at, p_rows_p, bytes(req.p_rows))?;
                copy_h2d_staged(ctx, &mut q, stage_up, &mut at, field_rows_p, bytes(req.field_rows))?;
            }
            self.common.check_finite(ctx, &mut q, words_p as u64, req.words.len() as u64, bad, BAD_INPUT)?;
            self.common.check_finite(ctx, &mut q, p_rows_p as u64, req.p_rows.len() as u64, bad, BAD_INPUT)?;
            self.common.check_finite(ctx, &mut q, field_rows_p as u64, req.field_rows.len() as u64, bad, BAD_INPUT)?;

            if t > 0 {
                let g = |q: &mut _, a, b, bias: Option<&Mem>, c, m, n, k, relu| {
                    self.common.gemm_nt(ctx, q, a, b, bias.map(|x| x.ptr as u64), c, m, n, k, relu, bad, BAD_ACTIVATION)
                };
                g(
                    &mut q,
                    p_rows_p as u64,
                    self.count_w0.ptr as u64,
                    Some(&self.count_b0),
                    count_mid_p as u64,
                    t as i32,
                    self.count_inter,
                    self.width,
                    true,
                )?;
                g(
                    &mut q,
                    count_mid_p as u64,
                    self.count_w1.ptr as u64,
                    Some(&self.count_b1),
                    count_logits_p as u64,
                    t as i32,
                    self.count_classes,
                    self.count_inter,
                    false,
                )?;
                let cg = (t as u32).div_ceil(256);
                let args = [
                    Arg::Ptr(count_logits_p as u64),
                    Arg::I32(t as i32),
                    Arg::I32(self.count_classes),
                    Arg::I32(self.max_pos),
                    Arg::Ptr(counts_dev_p as u64),
                ];
                self.argmax_counts.launch(&ctx.c, &mut q, "head_argmax_counts", &args, [cg, 1, 1]).map_err(error)?;
            }
            if n > 0 {
                let g = |q: &mut _, a, b, bias: Option<&Mem>, c, m, n, k, relu| {
                    self.common.gemm_nt(ctx, q, a, b, bias.map(|x| x.ptr as u64), c, m, n, k, relu, bad, BAD_ACTIVATION)
                };
                let (ni, wd, si) = (n as i32, self.width, self.span_inter);
                g(
                    &mut q,
                    words_p as u64,
                    self.start_w0.ptr as u64,
                    Some(&self.start_b0),
                    word_mid_p as u64,
                    ni,
                    self.start_inter,
                    wd,
                    true,
                )?;
                g(
                    &mut q,
                    word_mid_p as u64,
                    self.start_w1.ptr as u64,
                    Some(&self.start_b1),
                    proj_s_p as u64,
                    ni,
                    wd,
                    self.start_inter,
                    true,
                )?;
                g(&mut q, proj_s_p as u64, self.first_start_w.ptr as u64, None, start_f_p as u64, ni, si, wd, false)?;
                g(
                    &mut q,
                    words_p as u64,
                    self.end_w0.ptr as u64,
                    Some(&self.end_b0),
                    word_mid_p as u64,
                    ni,
                    self.end_inter,
                    wd,
                    true,
                )?;
                g(
                    &mut q,
                    word_mid_p as u64,
                    self.end_w1.ptr as u64,
                    Some(&self.end_b1),
                    proj_e_p as u64,
                    ni,
                    wd,
                    self.end_inter,
                    true,
                )?;
                g(&mut q, proj_e_p as u64, self.first_end_w.ptr as u64, None, end_f_p as u64, ni, si, wd, false)?;
                let sg = (num_spans as u32).div_ceil(256).min(1024);
                let args = [Arg::Ptr(span_pairs_p as u64), Arg::I32(ni), Arg::I32(self.max_width)];
                self.build_pairs
                    .launch(&ctx.c, &mut q, "head_build_gliner2_span_pairs", &args, [sg, 1, 1])
                    .map_err(error)?;
            }

            let mut host_bad = 0u32;
            unsafe {
                if t > 0 {
                    ctx.c.copy(&mut q, stage_down as *mut _, counts_dev_p, t * 4).map_err(error)?;
                }
                ctx.c
                    .copy(&mut q, stage_down.add((t * 4).next_multiple_of(64)) as *mut _, flags_p, 4)
                    .map_err(error)?;
            }
            ctx.c.sync(&mut q).map_err(error)?;
            unsafe {
                if t > 0 {
                    std::ptr::copy_nonoverlapping(stage_down, req.out_counts.as_mut_ptr() as *mut u8, t * 4);
                }
                std::ptr::copy_nonoverlapping(
                    stage_down.add((t * 4).next_multiple_of(64)),
                    &mut host_bad as *mut u32 as *mut u8,
                    4,
                );
            }
            CommonKernels::check_bad_flag(host_bad, "gliner2 non-finite head activation or span score")?;

            w.host_jobs.clear();
            w.host_spans.clear();
            let (mut f_cursor, mut q_cursor) = (0i32, 0i32);
            for idx in 0..t {
                let raw_c = req.out_counts[idx].clamp(0, self.max_pos);
                let inst = raw_c.min(req.task_instance_caps[idx]);
                let nf = req.task_field_counts[idx];
                req.out_counts[idx] = raw_c;
                req.out_instances[idx] = inst;
                if inst > 0 && nf > 0 {
                    for f_off in 0..nf {
                        w.host_jobs.extend_from_slice(&[f_cursor + f_off, inst, q_cursor, f_off, nf]);
                    }
                    for s_i in 0..inst {
                        w.host_spans.extend_from_slice(&[q_cursor + s_i * nf, nf]);
                    }
                    q_cursor += inst * nf;
                }
                f_cursor += nf;
            }
            let total_q = q_cursor as usize;
            if total_q == 0 || num_spans == 0 {
                return Ok(());
            }
            let m_tr = self.tr_width as usize;
            let f_tr = self.tr_ffn as usize;
            let jobs_bytes = w.host_jobs.len() * 4;
            let spans_bytes = w.host_spans.len() * 4;
            let q_up = jobs_bytes.next_multiple_of(64) + spans_bytes.next_multiple_of(64) + 64;
            let logits_bytes = total_q * num_spans * 4;
            let q_down = logits_bytes.next_multiple_of(64) + 64;

            let s_up2 = w.stage_up.fit(ctx, q_up, true)? as *mut u8;
            let s_dn2 = w.stage_down.fit(ctx, q_down, true)? as *mut u8;
            let jobs_p = w.jobs_dev.fit(ctx, jobs_bytes, false)?;
            let isp_p = w.inst_spans_dev.fit(ctx, spans_bytes, false)?;
            let step_y_p = w.step_y.fit(ctx, total_q * d * 4, false)?;
            let x_tr_p = w.x_tr.fit(ctx, total_q * m_tr * 4, false)?;
            let qkv_p = w.qkv.fit(ctx, total_q * 3 * m_tr * 4, false)?;
            let ctx_p = w.ctx_buf.fit(ctx, total_q * m_tr * 4, false)?;
            let tr_tmp_p = w.tr_tmp.fit(ctx, total_q * m_tr * 4, false)?;
            let ffn_p = w.ffn_mid.fit(ctx, total_q * f_tr * 4, false)?;
            let cats_p = w.cats.fit(ctx, total_q * (m_tr + d) * 4, false)?;
            let om0_p = w.out_mid0.fit(ctx, total_q * (self.out_inter0 as usize) * 4, false)?;
            let om1_p = w.out_mid1.fit(ctx, total_q * (self.out_inter1 as usize) * 4, false)?;
            let queries_p = w.queries.fit(ctx, total_q * d * 4, false)?;
            let fq_p = w.folded_queries.fit(ctx, total_q * span_f * 4, false)?;
            let fb_p = w.folded_bias.fit(ctx, total_q * 4, false)?;
            let logits_p = w.logits.fit(ctx, logits_bytes, false)?;

            let mut at2 = 0usize;
            unsafe {
                copy_h2d_staged(ctx, &mut q, s_up2, &mut at2, jobs_p, bytes(&w.host_jobs))?;
                copy_h2d_staged(ctx, &mut q, s_up2, &mut at2, isp_p, bytes(&w.host_spans))?;
            }
            let num_jobs = (w.host_jobs.len() / 5) as u32;
            let num_inst = (w.host_spans.len() / 2) as u32;
            self.gru_fields
                .launch(
                    &ctx.c,
                    &mut q,
                    "head_gru_fields",
                    &[
                        Arg::Ptr(jobs_p as u64),
                        Arg::Ptr(field_rows_p as u64),
                        Arg::Ptr(self.pos_gi.ptr as u64),
                        Arg::Ptr(self.gru_hh_w.ptr as u64),
                        Arg::Ptr(self.gru_hh_b.ptr as u64),
                        Arg::Ptr(step_y_p as u64),
                        Arg::I32(self.width),
                        Arg::Ptr(bad),
                        Arg::Local(2 * d * 4),
                    ],
                    [num_jobs, 1, 1],
                )
                .map_err(error)?;
            let g = |q: &mut _, a, b, bias: Option<&Mem>, c, m, n, k, relu| {
                self.common.gemm_nt(ctx, q, a, b, bias.map(|x| x.ptr as u64), c, m, n, k, relu, bad, BAD_ACTIVATION)
            };
            g(
                &mut q,
                step_y_p as u64,
                self.tr_in_w.ptr as u64,
                Some(&self.tr_in_b),
                x_tr_p as u64,
                q_cursor,
                self.tr_width,
                self.width,
                false,
            )?;
            let ln_g = (q_cursor as u32).min(65535);
            for ly in &self.layers {
                let tw = self.tr_width;
                g(
                    &mut q,
                    x_tr_p as u64,
                    ly.in_proj_w.ptr as u64,
                    Some(&ly.in_proj_b),
                    qkv_p as u64,
                    q_cursor,
                    3 * tw,
                    tw,
                    false,
                )?;
                let ma = [
                    Arg::Ptr(qkv_p as u64),
                    Arg::Ptr(isp_p as u64),
                    Arg::I32(num_inst as i32),
                    Arg::Ptr(ctx_p as u64),
                    Arg::I32(tw),
                ];
                self.instance_mha
                    .launch(&ctx.c, &mut q, "head_instance_mha", &ma, [ATTENTION_HEADS as u32, num_inst, 1])
                    .map_err(error)?;
                g(
                    &mut q,
                    ctx_p as u64,
                    ly.out_proj_w.ptr as u64,
                    Some(&ly.out_proj_b),
                    tr_tmp_p as u64,
                    q_cursor,
                    tw,
                    tw,
                    false,
                )?;
                let n1 = [
                    Arg::Ptr(x_tr_p as u64),
                    Arg::Ptr(tr_tmp_p as u64),
                    Arg::Ptr(ly.norm1_w.ptr as u64),
                    Arg::Ptr(ly.norm1_b.ptr as u64),
                    Arg::I32(q_cursor),
                    Arg::I32(tw),
                    Arg::Ptr(bad),
                ];
                self.residual_ln.launch(&ctx.c, &mut q, "head_residual_layernorm", &n1, [ln_g, 1, 1]).map_err(error)?;
                g(
                    &mut q,
                    x_tr_p as u64,
                    ly.linear1_w.ptr as u64,
                    Some(&ly.linear1_b),
                    ffn_p as u64,
                    q_cursor,
                    self.tr_ffn,
                    tw,
                    true,
                )?;
                g(
                    &mut q,
                    ffn_p as u64,
                    ly.linear2_w.ptr as u64,
                    Some(&ly.linear2_b),
                    tr_tmp_p as u64,
                    q_cursor,
                    tw,
                    self.tr_ffn,
                    false,
                )?;
                let n2 = [
                    Arg::Ptr(x_tr_p as u64),
                    Arg::Ptr(tr_tmp_p as u64),
                    Arg::Ptr(ly.norm2_w.ptr as u64),
                    Arg::Ptr(ly.norm2_b.ptr as u64),
                    Arg::I32(q_cursor),
                    Arg::I32(tw),
                    Arg::Ptr(bad),
                ];
                self.residual_ln.launch(&ctx.c, &mut q, "head_residual_layernorm", &n2, [ln_g, 1, 1]).map_err(error)?;
            }
            let cat_g = ((total_q * (m_tr + d)) as u64).div_ceil(256).min(1024) as u32;
            let ca = [
                Arg::Ptr(x_tr_p as u64),
                Arg::I32(self.tr_width),
                Arg::Ptr(step_y_p as u64),
                Arg::I32(self.width),
                Arg::Ptr(cats_p as u64),
                Arg::I32(q_cursor),
            ];
            self.concat_rows.launch(&ctx.c, &mut q, "head_concat_two_rows", &ca, [cat_g, 1, 1]).map_err(error)?;
            g(
                &mut q,
                cats_p as u64,
                self.out_w0.ptr as u64,
                Some(&self.out_b0),
                om0_p as u64,
                q_cursor,
                self.out_inter0,
                self.tr_width + self.width,
                true,
            )?;
            g(
                &mut q,
                om0_p as u64,
                self.out_w1.ptr as u64,
                Some(&self.out_b1),
                om1_p as u64,
                q_cursor,
                self.out_inter1,
                self.out_inter0,
                true,
            )?;
            g(
                &mut q,
                om1_p as u64,
                self.out_w2.ptr as u64,
                Some(&self.out_b2),
                queries_p as u64,
                q_cursor,
                self.width,
                self.out_inter1,
                false,
            )?;
            g(
                &mut q,
                queries_p as u64,
                self.fold_w.ptr as u64,
                None,
                fq_p as u64,
                q_cursor,
                self.span_inter,
                self.width,
                false,
            )?;
            g(&mut q, self.last_b.ptr as u64, queries_p as u64, None, fb_p as u64, 1, q_cursor, self.width, false)?;
            self.common.score_factored(
                ctx,
                &mut q,
                start_f_p as u64,
                end_f_p as u64,
                Some(self.first_bias.ptr as u64),
                span_pairs_p as u64,
                num_spans as i32,
                fq_p as u64,
                Some(fb_p as u64),
                q_cursor,
                self.span_inter,
                true,
                false,
                true,
                logits_p as u64,
                0,
                bad,
                BAD_SCORE,
            )?;
            unsafe {
                ctx.c.copy(&mut q, s_dn2 as *mut _, logits_p, logits_bytes).map_err(error)?;
                ctx.c
                    .copy(&mut q, s_dn2.add(logits_bytes.next_multiple_of(64)) as *mut _, flags_p, 4)
                    .map_err(error)?;
            }
            ctx.c.sync(&mut q).map_err(error)?;
            unsafe {
                std::ptr::copy_nonoverlapping(s_dn2, req.out_logits.as_mut_ptr() as *mut u8, logits_bytes);
                std::ptr::copy_nonoverlapping(
                    s_dn2.add(logits_bytes.next_multiple_of(64)),
                    &mut host_bad as *mut u32 as *mut u8,
                    4,
                );
            }
            CommonKernels::check_bad_flag(host_bad, "gliner2 non-finite head activation or span score")
        })();
        settle(ctx, &mut q, res)
    }
}
