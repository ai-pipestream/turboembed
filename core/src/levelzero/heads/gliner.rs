//! GLiNER markerV0 and token-level head pipeline on Level Zero (#2924).

use std::mem::ManuallyDrop;
use std::sync::Arc;

pub(crate) use super::gliner_types::{GlinerInit, MarkerInit, RunAll, RunThreshold, SpanInit, TokenInit, Work};
use super::gliner_types::{PromptMlp, SpanMode};
use super::gpu::{Arg, Kernel};
use super::{
    BAD_ACTIVATION, BAD_INPUT, BAD_RECURRENT, BAD_SCORE, CommonKernels, HeadCtx, Mem, bytes, context, copy_h2d_staged,
    drop_kernel, error, load_kernel, settle, to_i32,
};
use crate::device::gliner::CompactCandidate;
use crate::status::Result;

pub(crate) struct GlinerHead {
    ctx: Arc<HeadCtx>,
    common: CommonKernels,
    build_tok_feat: ManuallyDrop<Kernel>,
    reduce_tok_spans: ManuallyDrop<Kernel>,
    compact: ManuallyDrop<Kernel>,
    enc_hidden: i32,
    hidden: i32,
    proj_w: Mem,
    proj_b: Mem,
    prompt: Option<PromptMlp>,
    lstm_w: Mem,
    lstm_u: Mem,
    lstm_b: Mem,
    mode: SpanMode,
}

impl Drop for GlinerHead {
    fn drop(&mut self) {
        self.common.drop_with(&self.ctx);
        drop_kernel(&self.ctx, &mut self.build_tok_feat);
        drop_kernel(&self.ctx, &mut self.reduce_tok_spans);
        drop_kernel(&self.ctx, &mut self.compact);
    }
}

fn up(ctx: &Arc<HeadCtx>, s: &[f32]) -> Result<Mem> {
    Mem::upload_sync(ctx, bytes(s))
}

impl GlinerHead {
    pub(crate) fn new(ordinal: u32, init: GlinerInit<'_>) -> Result<Self> {
        let ctx = context(ordinal)?;
        let common = CommonKernels::load(&ctx)?;
        let build_tok_feat = load_kernel(&ctx, "head_build_token_features", [256, 1, 1])?;
        let reduce_tok_spans = load_kernel(&ctx, "head_reduce_token_spans", [256, 1, 1])?;
        let compact = load_kernel(&ctx, "head_compact_candidates", [256, 1, 1])?;
        let prompt = match init.prompt {
            Some((f, l)) => Some(PromptMlp {
                w0: up(&ctx, f.weight)?,
                b0: up(&ctx, f.bias)?,
                w1: up(&ctx, l.weight)?,
                b1: up(&ctx, l.bias)?,
                inter: to_i32("gliner", "prompt_inter", f.out_dim)?,
            }),
            None => None,
        };
        let mode = match init.span {
            SpanInit::Marker(m) => {
                let out_mlp = match m.fold_and_last_b {
                    Some((fw, lb)) => Some((up(&ctx, fw)?, up(&ctx, lb)?)),
                    None => None,
                };
                SpanMode::Marker {
                    start_w0: up(&ctx, m.start_first.weight)?,
                    start_b0: up(&ctx, m.start_first.bias)?,
                    start_w1: up(&ctx, m.start_last.weight)?,
                    start_b1: up(&ctx, m.start_last.bias)?,
                    end_w0: up(&ctx, m.end_first.weight)?,
                    end_b0: up(&ctx, m.end_first.bias)?,
                    end_w1: up(&ctx, m.end_last.weight)?,
                    end_b1: up(&ctx, m.end_last.bias)?,
                    first_start_w: up(&ctx, m.first_start_w)?,
                    first_end_w: up(&ctx, m.first_end_w)?,
                    first_b: up(&ctx, m.first_b)?,
                    out_mlp,
                    boundary_inter: to_i32("gliner", "boundary_inter", m.boundary_inter)?,
                    span_inter: to_i32("gliner", "span_inter", m.span_inter)?,
                }
            }
            SpanInit::Token(t) => SpanMode::Token {
                tok_proj_w: up(&ctx, t.proj_token.weight)?,
                tok_proj_b: up(&ctx, t.proj_token.bias)?,
                lbl_proj_w: up(&ctx, t.proj_label.weight)?,
                lbl_proj_b: up(&ctx, t.proj_label.bias)?,
                tok_mlp_w0: up(&ctx, t.out_first.weight)?,
                tok_mlp_b0: up(&ctx, t.out_first.bias)?,
                tok_mlp_w1: up(&ctx, t.out_last.weight)?,
                tok_mlp_b1: up(&ctx, t.out_last.bias)?,
            },
        };
        Ok(Self {
            proj_w: up(&ctx, init.projection.weight)?,
            proj_b: up(&ctx, init.projection.bias)?,
            lstm_w: up(&ctx, init.lstm_w)?,
            lstm_u: up(&ctx, init.lstm_u)?,
            lstm_b: up(&ctx, init.lstm_b)?,
            enc_hidden: to_i32("gliner", "enc_hidden", init.enc_hidden)?,
            hidden: to_i32("gliner", "hidden", init.hidden)?,
            prompt,
            mode,
            common,
            build_tok_feat,
            reduce_tok_spans,
            compact,
            ctx,
        })
    }

    pub(crate) fn run_all(&self, req: RunAll<'_>, w: &mut Work) -> Result<()> {
        let _ = self.run_inner(
            req.states,
            req.pairs,
            req.n_labels,
            req.n_words,
            Some((req.out_logits, req.out_scores)),
            None,
            w,
        )?;
        Ok(())
    }

    pub(crate) fn run_threshold(&self, req: RunThreshold<'_>, w: &mut Work) -> Result<usize> {
        self.run_inner(
            req.states,
            req.pairs,
            req.n_labels,
            req.n_words,
            None,
            Some((req.threshold, req.compact_out)),
            w,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inner(
        &self,
        states: &[f32],
        pairs: &[i32],
        n_labels: usize,
        n_words: usize,
        full_out: Option<(&mut [f32], &mut [f32])>,
        compact_req: Option<(f32, &mut [CompactCandidate])>,
        w: &mut Work,
    ) -> Result<usize> {
        let (l, n, s) = (n_labels as i32, n_words as i32, (pairs.len() / 2) as i32);
        let (e, d, h) = (self.enc_hidden, self.hidden, self.hidden / 2);
        let total_rows = l + n;
        let prompt_inter = self.prompt.as_ref().map_or(0, |p| p.inter);
        let boundary_inter = match &self.mode {
            SpanMode::Marker { boundary_inter, .. } => *boundary_inter,
            SpanMode::Token { .. } => 0,
        };
        let mid_cols = prompt_inter.max(boundary_inter).max(1) as usize;
        let mid_rows = n_labels.max(n_words).max(1);
        let states_bytes = std::mem::size_of_val(states);
        let pairs_bytes = std::mem::size_of_val(pairs);
        let up_bytes = states_bytes.next_multiple_of(64) + pairs_bytes.next_multiple_of(64) + 64;
        let out_bytes = (n_labels * (pairs.len() / 2)) * 4;
        let compact_cap = compact_req.as_ref().map_or(0, |(_, buf)| buf.len());
        let compact_bytes = compact_cap * std::mem::size_of::<CompactCandidate>();
        let down_bytes = if compact_req.is_some() {
            compact_bytes.next_multiple_of(64) + 64
        } else {
            2 * out_bytes.next_multiple_of(64) + 64
        };

        let ctx = &self.ctx;
        let stage_up = w.stage_up.fit(ctx, up_bytes, true)? as *mut u8;
        let stage_down = w.stage_down.fit(ctx, down_bytes, true)? as *mut u8;
        let states_p = w.states.fit(ctx, states_bytes, false)?;
        let pairs_p = w.pairs.fit(ctx, pairs_bytes, false)?;
        let proj_p = w.projected.fit(ctx, (total_rows as usize) * (d as usize) * 4, false)?;
        let prompts_p = w.prompts.fit(ctx, n_labels * (d as usize) * 4, false)?;
        let mid_p = w.mid.fit(ctx, mid_rows * mid_cols * 4, false)?;
        let lstm_proj_p = w.lstm_proj.fit(ctx, n_words * (8 * h as usize) * 4, false)?;
        let lstm_state_p = w.lstm_state.fit(ctx, (6 * h as usize) * 4, false)?;
        let words_p = w.words.fit(ctx, n_words * (d as usize) * 4, false)?;
        let logits_p = w.logits.fit(ctx, out_bytes, false)?;
        let scores_p = w.scores.fit(ctx, out_bytes, false)?;
        let flags_p = w.flags.fit(ctx, 8, false)?;
        match &self.mode {
            SpanMode::Marker { span_inter, out_mlp, .. } => {
                let fs = *span_inter as usize;
                w.starts.fit(ctx, n_words * (d as usize) * 4, false)?;
                w.ends.fit(ctx, n_words * (d as usize) * 4, false)?;
                w.start_f.fit(ctx, n_words * fs * 4, false)?;
                w.end_f.fit(ctx, n_words * fs * 4, false)?;
                if out_mlp.is_some() {
                    w.folded_prompts.fit(ctx, n_labels * fs * 4, false)?;
                    w.folded_bias.fit(ctx, n_labels * 4, false)?;
                }
            }
            SpanMode::Token { .. } => {
                let nl = n_words * n_labels;
                w.starts.fit(ctx, n_words * (2 * d as usize) * 4, false)?;
                w.ends.fit(ctx, n_labels * (2 * d as usize) * 4, false)?;
                w.tok_feat.fit(ctx, nl * (3 * d as usize) * 4, false)?;
                w.tok_mid.fit(ctx, nl * (4 * d as usize) * 4, false)?;
                w.tok_logits3.fit(ctx, nl * 3 * 4, false)?;
            }
        }
        let compact_p =
            if compact_req.is_some() { w.compact.fit(ctx, compact_bytes, false)? } else { std::ptr::null_mut() };

        let (mut host_flags, mut found_count) = ([0u32; 2], 0usize);
        let mut q = ctx.c.lock_queue().map_err(error)?;
        let res = (|| -> Result<()> {
            let bad = flags_p as u64;
            let mut at = 0usize;
            self.common.zero_u32(ctx, &mut q, bad, 2)?;
            unsafe {
                copy_h2d_staged(ctx, &mut q, stage_up, &mut at, states_p, bytes(states))?;
                copy_h2d_staged(ctx, &mut q, stage_up, &mut at, pairs_p, bytes(pairs))?;
            }
            self.common.check_finite(ctx, &mut q, states_p as u64, states.len() as u64, bad, BAD_INPUT)?;
            let gemm = |q: &mut _, a, b, bias: Option<&Mem>, c, m, n, k, relu, bit| {
                self.common.gemm_nt(ctx, q, a, b, bias.map(|x| x.ptr as u64), c, m, n, k, relu, bad, bit)
            };
            gemm(
                &mut q,
                states_p as u64,
                self.proj_w.ptr as u64,
                Some(&self.proj_b),
                proj_p as u64,
                total_rows,
                d,
                e,
                false,
                BAD_ACTIVATION,
            )?;
            let prompt_dev = if let Some(pm) = &self.prompt
                && l > 0
            {
                gemm(
                    &mut q,
                    proj_p as u64,
                    pm.w0.ptr as u64,
                    Some(&pm.b0),
                    mid_p as u64,
                    l,
                    pm.inter,
                    d,
                    true,
                    BAD_ACTIVATION,
                )?;
                gemm(
                    &mut q,
                    mid_p as u64,
                    pm.w1.ptr as u64,
                    Some(&pm.b1),
                    prompts_p as u64,
                    l,
                    d,
                    pm.inter,
                    false,
                    BAD_ACTIVATION,
                )?;
                prompts_p as u64
            } else {
                proj_p as u64
            };
            if n > 0 {
                let word_in = (proj_p as u64) + (n_labels * d as usize * 4) as u64;
                self.common.bilstm_seq(
                    ctx,
                    &mut q,
                    word_in,
                    self.lstm_w.ptr as u64,
                    self.lstm_u.ptr as u64,
                    self.lstm_b.ptr as u64,
                    lstm_proj_p as u64,
                    lstm_state_p as u64,
                    words_p as u64,
                    n,
                    h,
                    bad,
                    BAD_RECURRENT,
                )?;
            }
            match &self.mode {
                SpanMode::Marker {
                    start_w0,
                    start_b0,
                    start_w1,
                    start_b1,
                    end_w0,
                    end_b0,
                    end_w1,
                    end_b1,
                    first_start_w,
                    first_end_w,
                    first_b,
                    out_mlp,
                    boundary_inter,
                    span_inter,
                } => {
                    if n > 0 {
                        let (ws, es) = (w.starts.ptr() as u64, w.ends.ptr() as u64);
                        let (sf, ef) = (w.start_f.ptr() as u64, w.end_f.ptr() as u64);
                        let (mp, bi, si) = (mid_p as u64, *boundary_inter, *span_inter);
                        gemm(
                            &mut q,
                            words_p as u64,
                            start_w0.ptr as u64,
                            Some(start_b0),
                            mp,
                            n,
                            bi,
                            d,
                            true,
                            BAD_ACTIVATION,
                        )?;
                        gemm(&mut q, mp, start_w1.ptr as u64, Some(start_b1), ws, n, d, bi, true, BAD_ACTIVATION)?;
                        gemm(
                            &mut q,
                            words_p as u64,
                            end_w0.ptr as u64,
                            Some(end_b0),
                            mp,
                            n,
                            bi,
                            d,
                            true,
                            BAD_ACTIVATION,
                        )?;
                        gemm(&mut q, mp, end_w1.ptr as u64, Some(end_b1), es, n, d, bi, true, BAD_ACTIVATION)?;
                        gemm(&mut q, ws, first_start_w.ptr as u64, None, sf, n, si, d, false, BAD_ACTIVATION)?;
                        gemm(&mut q, es, first_end_w.ptr as u64, None, ef, n, si, d, false, BAD_ACTIVATION)?;
                    }
                    if s > 0 && l > 0 {
                        if let Some((fold_w, last_b)) = out_mlp {
                            self.common.gemm_nt(
                                ctx,
                                &mut q,
                                prompt_dev,
                                fold_w.ptr as u64,
                                None,
                                w.folded_prompts.ptr() as u64,
                                l,
                                *span_inter,
                                d,
                                false,
                                bad,
                                BAD_ACTIVATION,
                            )?;
                            self.common.gemm_nt(
                                ctx,
                                &mut q,
                                last_b.ptr as u64,
                                prompt_dev,
                                None,
                                w.folded_bias.ptr() as u64,
                                1,
                                l,
                                d,
                                false,
                                bad,
                                BAD_ACTIVATION,
                            )?;
                            self.common.score_factored(
                                ctx,
                                &mut q,
                                w.start_f.ptr() as u64,
                                w.end_f.ptr() as u64,
                                Some(first_b.ptr as u64),
                                pairs_p as u64,
                                s,
                                w.folded_prompts.ptr() as u64,
                                Some(w.folded_bias.ptr() as u64),
                                l,
                                *span_inter,
                                true,
                                true,
                                false,
                                logits_p as u64,
                                scores_p as u64,
                                bad,
                                BAD_SCORE,
                            )?;
                        } else {
                            self.common.score_factored(
                                ctx,
                                &mut q,
                                w.start_f.ptr() as u64,
                                w.end_f.ptr() as u64,
                                Some(first_b.ptr as u64),
                                pairs_p as u64,
                                s,
                                prompt_dev,
                                None,
                                l,
                                d,
                                false,
                                true,
                                false,
                                logits_p as u64,
                                scores_p as u64,
                                bad,
                                BAD_SCORE,
                            )?;
                        }
                    }
                }
                SpanMode::Token {
                    tok_proj_w,
                    tok_proj_b,
                    lbl_proj_w,
                    lbl_proj_b,
                    tok_mlp_w0,
                    tok_mlp_b0,
                    tok_mlp_w1,
                    tok_mlp_b1,
                } => {
                    if n > 0 && l > 0 {
                        let nl = n * l;
                        gemm(
                            &mut q,
                            words_p as u64,
                            tok_proj_w.ptr as u64,
                            Some(tok_proj_b),
                            w.starts.ptr() as u64,
                            n,
                            2 * d,
                            d,
                            false,
                            BAD_ACTIVATION,
                        )?;
                        gemm(
                            &mut q,
                            prompt_dev,
                            lbl_proj_w.ptr as u64,
                            Some(lbl_proj_b),
                            w.ends.ptr() as u64,
                            l,
                            2 * d,
                            d,
                            false,
                            BAD_ACTIVATION,
                        )?;
                        let f_groups = ((nl as u64) * (3 * d as u64)).div_ceil(256).min(1024) as u32;
                        let fa =
                            [w.starts.addr(), w.ends.addr(), w.tok_feat.addr(), Arg::I32(n), Arg::I32(l), Arg::I32(d)];
                        self.build_tok_feat
                            .launch(&ctx.c, &mut q, "head_build_token_features", &fa, [f_groups, 1, 1])
                            .map_err(error)?;
                        gemm(
                            &mut q,
                            w.tok_feat.ptr() as u64,
                            tok_mlp_w0.ptr as u64,
                            Some(tok_mlp_b0),
                            w.tok_mid.ptr() as u64,
                            nl,
                            4 * d,
                            3 * d,
                            true,
                            BAD_ACTIVATION,
                        )?;
                        gemm(
                            &mut q,
                            w.tok_mid.ptr() as u64,
                            tok_mlp_w1.ptr as u64,
                            Some(tok_mlp_b1),
                            w.tok_logits3.ptr() as u64,
                            nl,
                            3,
                            4 * d,
                            false,
                            BAD_SCORE,
                        )?;
                        if s > 0 {
                            let r_groups = ((s as u64) * (l as u64)).div_ceil(256).min(1024) as u32;
                            self.reduce_tok_spans
                                .launch(
                                    &ctx.c,
                                    &mut q,
                                    "head_reduce_token_spans",
                                    &[
                                        w.tok_logits3.addr(),
                                        Arg::Ptr(pairs_p as u64),
                                        Arg::I32(s),
                                        Arg::I32(l),
                                        Arg::Ptr(logits_p as u64),
                                        Arg::Ptr(scores_p as u64),
                                        Arg::Ptr(bad),
                                    ],
                                    [r_groups, 1, 1],
                                )
                                .map_err(error)?;
                        }
                    }
                }
            }
            if let Some((threshold, out_buf)) = compact_req {
                if s > 0 && l > 0 {
                    let c_groups = ((s as u64) * (l as u64)).div_ceil(256).min(1024) as u32;
                    let count_dev = bad + 4;
                    self.compact
                        .launch(
                            &ctx.c,
                            &mut q,
                            "head_compact_candidates",
                            &[
                                Arg::Ptr(logits_p as u64),
                                Arg::Ptr(scores_p as u64),
                                Arg::I32(s),
                                Arg::I32(l),
                                Arg::F32(threshold),
                                Arg::Ptr(compact_p as u64),
                                Arg::Ptr(count_dev),
                                Arg::I32(compact_cap as i32),
                            ],
                            [c_groups, 1, 1],
                        )
                        .map_err(error)?;
                }
                unsafe { ctx.c.copy(&mut q, stage_down as *mut _, flags_p, 8).map_err(error)? };
                ctx.c.sync(&mut q).map_err(error)?;
                unsafe { std::ptr::copy_nonoverlapping(stage_down, host_flags.as_mut_ptr() as *mut u8, 8) };
                CommonKernels::check_bad_flag(host_flags[0], "gliner non-finite head activation or span score")?;
                found_count = host_flags[1] as usize;
                let kept = found_count.min(out_buf.len());
                if kept > 0 {
                    let kb = kept * std::mem::size_of::<CompactCandidate>();
                    unsafe { ctx.c.copy(&mut q, stage_down as *mut _, compact_p, kb).map_err(error)? };
                    ctx.c.sync(&mut q).map_err(error)?;
                    unsafe { std::ptr::copy_nonoverlapping(stage_down, out_buf.as_mut_ptr() as *mut u8, kb) };
                }
            } else if let Some((out_logits, out_scores)) = full_out {
                unsafe {
                    if out_bytes > 0 {
                        ctx.c.copy(&mut q, stage_down as *mut _, logits_p, out_bytes).map_err(error)?;
                        ctx.c
                            .copy(&mut q, stage_down.add(out_bytes.next_multiple_of(64)) as *mut _, scores_p, out_bytes)
                            .map_err(error)?;
                    }
                    ctx.c
                        .copy(&mut q, stage_down.add(2 * out_bytes.next_multiple_of(64)) as *mut _, flags_p, 8)
                        .map_err(error)?;
                }
                ctx.c.sync(&mut q).map_err(error)?;
                unsafe {
                    if out_bytes > 0 {
                        std::ptr::copy_nonoverlapping(stage_down, out_logits.as_mut_ptr() as *mut u8, out_bytes);
                        std::ptr::copy_nonoverlapping(
                            stage_down.add(out_bytes.next_multiple_of(64)),
                            out_scores.as_mut_ptr() as *mut u8,
                            out_bytes,
                        );
                    }
                    std::ptr::copy_nonoverlapping(
                        stage_down.add(2 * out_bytes.next_multiple_of(64)),
                        host_flags.as_mut_ptr() as *mut u8,
                        8,
                    );
                }
                CommonKernels::check_bad_flag(host_flags[0], "gliner non-finite head activation or span score")?;
            }
            Ok(())
        })();
        settle(ctx, &mut q, res)?;
        Ok(found_count)
    }
}
