//! GLiREL projection, BiLSTM, entity `SpanMarkerV1`, and pair-by-label scoring
//! head pipeline on Level Zero (#2924).

use std::mem::ManuallyDrop;
use std::sync::Arc;

use super::gpu::{Arg, Kernel};
use super::{
    BAD_ACTIVATION, BAD_INPUT, BAD_RECURRENT, BAD_SCORE, CommonKernels, Grown, HeadCtx, Mem, bytes, context,
    copy_h2d_staged, drop_kernel, error, load_kernel, settle, to_i32,
};
use crate::device::glirel::GlirelWeights;
use crate::status::Result;

pub(crate) struct GlirelHead {
    ctx: Arc<HeadCtx>,
    common: CommonKernels,
    mean_pairs: ManuallyDrop<Kernel>,
    gather_entities: ManuallyDrop<Kernel>,
    add_bias_relu: ManuallyDrop<Kernel>,
    enc_width: i32,
    width: i32,
    prompt_inter: i32,
    start_inter: i32,
    end_inter: i32,
    ent_inter: i32,
    pair_inter: i32,
    proj_w: Mem,
    proj_b: Mem,
    lstm_w: Mem,
    lstm_u: Mem,
    lstm_b: Mem,
    prompt_w0: Mem,
    prompt_b0: Mem,
    prompt_w1: Mem,
    prompt_b1: Mem,
    start_w0: Mem,
    start_b0: Mem,
    start_w1: Mem,
    start_b1: Mem,
    end_w0: Mem,
    end_b0: Mem,
    end_w1: Mem,
    end_b1: Mem,
    ent_first0_w: Mem,
    ent_first1_w: Mem,
    ent_bias: Mem,
    ent_last_w: Mem,
    ent_last_b: Mem,
    pair_first0_w: Mem,
    pair_first1_w: Mem,
    pair_bias: Mem,
    pair_fold_w: Mem,
    pair_last_b: Mem,
}

impl Drop for GlirelHead {
    fn drop(&mut self) {
        self.common.drop_with(&self.ctx);
        drop_kernel(&self.ctx, &mut self.mean_pairs);
        drop_kernel(&self.ctx, &mut self.gather_entities);
        drop_kernel(&self.ctx, &mut self.add_bias_relu);
    }
}

#[derive(Default)]
pub(crate) struct Work {
    rows: Grown,
    projected: Grown,
    lstm_proj: Grown,
    lstm_state: Grown,
    lstm: Grown,
    means: Grown,
    mid: Grown,
    types: Grown,
    entities_idx: Grown,
    pairs_idx: Grown,
    first_w: Grown,
    last_w: Grown,
    proj_s: Grown,
    proj_e: Grown,
    ent_a: Grown,
    ent_b: Grown,
    ent_hid: Grown,
    ent_rep: Grown,
    head_f: Grown,
    tail_f: Grown,
    folded_types: Grown,
    folded_bias: Grown,
    logits: Grown,
    flags: Grown,
    stage_up: Grown,
    stage_down: Grown,
}

fn up(ctx: &Arc<HeadCtx>, s: &[f32]) -> Result<Mem> {
    Mem::upload_sync(ctx, bytes(s))
}

impl GlirelHead {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ordinal: u32,
        w: &GlirelWeights<'_>,
        lstm_w: &[f32],
        lstm_u: &[f32],
        lstm_b: &[f32],
        ent0: &[f32],
        ent1: &[f32],
        pair0: &[f32],
        pair1: &[f32],
        pair_fold: &[f32],
    ) -> Result<Self> {
        let ctx = context(ordinal)?;
        let common = CommonKernels::load(&ctx)?;
        let mean_pairs = load_kernel(&ctx, "head_mean_label_pairs", [256, 1, 1])?;
        let gather_entities = load_kernel(&ctx, "head_gather_entity_words", [256, 1, 1])?;
        let add_bias_relu = load_kernel(&ctx, "head_add_two_bias_relu", [256, 1, 1])?;
        Ok(Self {
            enc_width: to_i32("glirel", "enc_width", w.enc_width)?,
            width: to_i32("glirel", "width", w.width)?,
            prompt_inter: to_i32("glirel", "prompt_inter", w.prompt[0].out_dim)?,
            start_inter: to_i32("glirel", "start_inter", w.start[0].out_dim)?,
            end_inter: to_i32("glirel", "end_inter", w.end[0].out_dim)?,
            ent_inter: to_i32("glirel", "ent_inter", w.entity_first.out_dim)?,
            pair_inter: to_i32("glirel", "pair_inter", w.pair_first.out_dim)?,
            proj_w: up(&ctx, w.projection.weight)?,
            proj_b: up(&ctx, w.projection.bias)?,
            lstm_w: up(&ctx, lstm_w)?,
            lstm_u: up(&ctx, lstm_u)?,
            lstm_b: up(&ctx, lstm_b)?,
            prompt_w0: up(&ctx, w.prompt[0].weight)?,
            prompt_b0: up(&ctx, w.prompt[0].bias)?,
            prompt_w1: up(&ctx, w.prompt[1].weight)?,
            prompt_b1: up(&ctx, w.prompt[1].bias)?,
            start_w0: up(&ctx, w.start[0].weight)?,
            start_b0: up(&ctx, w.start[0].bias)?,
            start_w1: up(&ctx, w.start[1].weight)?,
            start_b1: up(&ctx, w.start[1].bias)?,
            end_w0: up(&ctx, w.end[0].weight)?,
            end_b0: up(&ctx, w.end[0].bias)?,
            end_w1: up(&ctx, w.end[1].weight)?,
            end_b1: up(&ctx, w.end[1].bias)?,
            ent_first0_w: up(&ctx, ent0)?,
            ent_first1_w: up(&ctx, ent1)?,
            ent_bias: up(&ctx, w.entity_first.bias)?,
            ent_last_w: up(&ctx, w.entity_last.weight)?,
            ent_last_b: up(&ctx, w.entity_last.bias)?,
            pair_first0_w: up(&ctx, pair0)?,
            pair_first1_w: up(&ctx, pair1)?,
            pair_bias: up(&ctx, w.pair_first.bias)?,
            pair_fold_w: up(&ctx, pair_fold)?,
            pair_last_b: up(&ctx, w.pair_last.bias)?,
            common,
            mean_pairs,
            gather_entities,
            add_bias_relu,
            ctx,
        })
    }

    pub(crate) fn run_pass(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
        outputs: Option<(&mut [f32], &mut [f32])>,
        w: &mut Work,
    ) -> Result<()> {
        let (e, h, l) = (self.enc_width as usize, self.width as usize, (self.width / 2) as usize);
        let total = n_words + 2 * n_labels;
        let ctx = &self.ctx;

        let stage_up = w.stage_up.fit(ctx, total * e * 4 + 64, true)? as *mut u8;
        let down_bytes = (n_words * h * 4).next_multiple_of(64) + (n_labels * h * 4).next_multiple_of(64) + 64;
        let stage_down =
            if outputs.is_some() { w.stage_down.fit(ctx, down_bytes, true)? as *mut u8 } else { std::ptr::null_mut() };
        let rows_p = w.rows.fit(ctx, total * e * 4, false)?;
        let proj_p = w.projected.fit(ctx, total * h * 4, false)?;
        let lstm_proj_p = w.lstm_proj.fit(ctx, n_words * 8 * l * 4, false)?;
        let lstm_state_p = w.lstm_state.fit(ctx, 6 * l * 4, false)?;
        let lstm_p = w.lstm.fit(ctx, n_words * h * 4, false)?;
        let means_p = w.means.fit(ctx, n_labels * h * 4, false)?;
        let mid_p = w.mid.fit(ctx, n_labels * (self.prompt_inter as usize) * 4, false)?;
        let types_p = w.types.fit(ctx, n_labels * h * 4, false)?;
        let flags_p = w.flags.fit(ctx, 4, false)?;

        let mut q = ctx.c.lock_queue().map_err(error)?;
        let res = (|| -> Result<()> {
            let bad = flags_p as u64;
            let mut at = 0usize;
            self.common.zero_u32(ctx, &mut q, bad, 1)?;
            if total > 0 {
                unsafe { copy_h2d_staged(ctx, &mut q, stage_up, &mut at, rows_p, bytes(rows))? };
                self.common.check_finite(ctx, &mut q, rows_p as u64, rows.len() as u64, bad, BAD_INPUT)?;
                self.common.gemm_nt(
                    ctx,
                    &mut q,
                    rows_p as u64,
                    self.proj_w.ptr as u64,
                    Some(self.proj_b.ptr as u64),
                    proj_p as u64,
                    total as i32,
                    self.width,
                    self.enc_width,
                    false,
                    bad,
                    BAD_ACTIVATION,
                )?;
            }
            if n_words > 0 {
                self.common.bilstm_seq(
                    ctx,
                    &mut q,
                    proj_p as u64,
                    self.lstm_w.ptr as u64,
                    self.lstm_u.ptr as u64,
                    self.lstm_b.ptr as u64,
                    lstm_proj_p as u64,
                    lstm_state_p as u64,
                    lstm_p as u64,
                    n_words as i32,
                    l as i32,
                    bad,
                    BAD_RECURRENT,
                )?;
            }
            if n_labels > 0 {
                let src = (proj_p as u64) + (n_words * h * 4) as u64;
                let g = ((n_labels * h) as u64).div_ceil(256).min(1024) as u32;
                self.mean_pairs
                    .launch(
                        &ctx.c,
                        &mut q,
                        "head_mean_label_pairs",
                        &[Arg::Ptr(src), Arg::Ptr(means_p as u64), Arg::I32(n_labels as i32), Arg::I32(self.width)],
                        [g, 1, 1],
                    )
                    .map_err(error)?;
                self.common.gemm_nt(
                    ctx,
                    &mut q,
                    means_p as u64,
                    self.prompt_w0.ptr as u64,
                    Some(self.prompt_b0.ptr as u64),
                    mid_p as u64,
                    n_labels as i32,
                    self.prompt_inter,
                    self.width,
                    true,
                    bad,
                    BAD_ACTIVATION,
                )?;
                self.common.gemm_nt(
                    ctx,
                    &mut q,
                    mid_p as u64,
                    self.prompt_w1.ptr as u64,
                    Some(self.prompt_b1.ptr as u64),
                    types_p as u64,
                    n_labels as i32,
                    self.width,
                    self.prompt_inter,
                    false,
                    bad,
                    BAD_ACTIVATION,
                )?;
            }
            if let Some((out_lstm, out_types)) = outputs {
                let lb = n_words * h * 4;
                let tb = n_labels * h * 4;
                let mut host_bad = 0u32;
                unsafe {
                    if lb > 0 {
                        ctx.c.copy(&mut q, stage_down as *mut _, lstm_p, lb).map_err(error)?;
                    }
                    if tb > 0 {
                        ctx.c
                            .copy(&mut q, stage_down.add(lb.next_multiple_of(64)) as *mut _, types_p, tb)
                            .map_err(error)?;
                    }
                    ctx.c
                        .copy(
                            &mut q,
                            stage_down.add(lb.next_multiple_of(64) + tb.next_multiple_of(64)) as *mut _,
                            flags_p,
                            4,
                        )
                        .map_err(error)?;
                }
                ctx.c.sync(&mut q).map_err(error)?;
                unsafe {
                    if lb > 0 {
                        std::ptr::copy_nonoverlapping(stage_down, out_lstm.as_mut_ptr() as *mut u8, lb);
                    }
                    if tb > 0 {
                        std::ptr::copy_nonoverlapping(
                            stage_down.add(lb.next_multiple_of(64)),
                            out_types.as_mut_ptr() as *mut u8,
                            tb,
                        );
                    }
                    std::ptr::copy_nonoverlapping(
                        stage_down.add(lb.next_multiple_of(64) + tb.next_multiple_of(64)),
                        &mut host_bad as *mut u32 as *mut u8,
                        4,
                    );
                }
                CommonKernels::check_bad_flag(host_bad, "glirel non-finite head activation or recurrent state")?;
            } else {
                // Drain the staged H2D copy so a subsequent `run_pairs` cannot overwrite `w.stage_up` in flight.
                ctx.c.sync(&mut q).map_err(error)?;
            }
            Ok(())
        })();
        settle(ctx, &mut q, res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pairs(
        &self,
        host_states: Option<(&[f32], &[f32])>,
        n_words: usize,
        n_labels: usize,
        entities: &[i32],
        pairs: &[i32],
        out_logits: &mut [f32],
        w: &mut Work,
    ) -> Result<()> {
        let (h, k, p) = (self.width as usize, entities.len() / 2, pairs.len() / 2);
        let (ent_f, pair_f) = (self.ent_inter as usize, self.pair_inter as usize);
        let mid_cols = self.start_inter.max(self.end_inter) as usize;
        let ctx = &self.ctx;

        let mut up_bytes = std::mem::size_of_val(entities).next_multiple_of(64)
            + std::mem::size_of_val(pairs).next_multiple_of(64)
            + 64;
        if host_states.is_some() {
            up_bytes += (n_words * h * 4).next_multiple_of(64) + (n_labels * h * 4).next_multiple_of(64);
        }
        let logits_bytes = p * n_labels * 4;
        let down_bytes = logits_bytes.next_multiple_of(64) + 64;

        let stage_up = w.stage_up.fit(ctx, up_bytes, true)? as *mut u8;
        let stage_down = w.stage_down.fit(ctx, down_bytes, true)? as *mut u8;
        let lstm_p = if host_states.is_some() { w.lstm.fit(ctx, n_words * h * 4, false)? } else { w.lstm.ptr() };
        let types_p = if host_states.is_some() { w.types.fit(ctx, n_labels * h * 4, false)? } else { w.types.ptr() };
        let ent_idx_p = w.entities_idx.fit(ctx, k * 2 * 4, false)?;
        let pair_idx_p = w.pairs_idx.fit(ctx, p * 2 * 4, false)?;
        let fw_p = w.first_w.fit(ctx, k * h * 4, false)?;
        let lw_p = w.last_w.fit(ctx, k * h * 4, false)?;
        let mid_p = w.mid.fit(ctx, k * mid_cols * 4, false)?;
        let ps_p = w.proj_s.fit(ctx, k * h * 4, false)?;
        let pe_p = w.proj_e.fit(ctx, k * h * 4, false)?;
        let ea_p = w.ent_a.fit(ctx, k * ent_f * 4, false)?;
        let eb_p = w.ent_b.fit(ctx, k * ent_f * 4, false)?;
        let eh_p = w.ent_hid.fit(ctx, k * ent_f * 4, false)?;
        let er_p = w.ent_rep.fit(ctx, k * h * 4, false)?;
        let hf_p = w.head_f.fit(ctx, k * pair_f * 4, false)?;
        let tf_p = w.tail_f.fit(ctx, k * pair_f * 4, false)?;
        let ft_p = w.folded_types.fit(ctx, n_labels * pair_f * 4, false)?;
        let fb_p = w.folded_bias.fit(ctx, n_labels * 4, false)?;
        let logits_p = w.logits.fit(ctx, logits_bytes, false)?;
        let flags_p = w.flags.fit(ctx, 4, false)?;

        let mut q = ctx.c.lock_queue().map_err(error)?;
        let res = (|| -> Result<()> {
            let bad = flags_p as u64;
            let mut at = 0usize;
            if let Some((lstm_h, types_h)) = host_states {
                self.common.zero_u32(ctx, &mut q, bad, 1)?;
                unsafe {
                    copy_h2d_staged(ctx, &mut q, stage_up, &mut at, lstm_p, bytes(lstm_h))?;
                    copy_h2d_staged(ctx, &mut q, stage_up, &mut at, types_p, bytes(types_h))?;
                }
                self.common.check_finite(ctx, &mut q, lstm_p as u64, lstm_h.len() as u64, bad, BAD_INPUT)?;
                self.common.check_finite(ctx, &mut q, types_p as u64, types_h.len() as u64, bad, BAD_INPUT)?;
            }
            let gm = |q: &mut _, a, b, bias: Option<&Mem>, c, m, n, kk, relu| {
                self.common.gemm_nt(ctx, q, a, b, bias.map(|x| x.ptr as u64), c, m, n, kk, relu, bad, BAD_ACTIVATION)
            };
            if k > 0 {
                unsafe { copy_h2d_staged(ctx, &mut q, stage_up, &mut at, ent_idx_p, bytes(entities))? };
                let g = ((k * h) as u64).div_ceil(256).min(1024) as u32;
                let ga = [
                    Arg::Ptr(lstm_p as u64),
                    Arg::Ptr(ent_idx_p as u64),
                    Arg::Ptr(fw_p as u64),
                    Arg::Ptr(lw_p as u64),
                    Arg::I32(k as i32),
                    Arg::I32(self.width),
                ];
                self.gather_entities
                    .launch(&ctx.c, &mut q, "head_gather_entity_words", &ga, [g, 1, 1])
                    .map_err(error)?;
                let (ki, wd) = (k as i32, self.width);
                gm(
                    &mut q,
                    fw_p as u64,
                    self.start_w0.ptr as u64,
                    Some(&self.start_b0),
                    mid_p as u64,
                    ki,
                    self.start_inter,
                    wd,
                    true,
                )?;
                gm(
                    &mut q,
                    mid_p as u64,
                    self.start_w1.ptr as u64,
                    Some(&self.start_b1),
                    ps_p as u64,
                    ki,
                    wd,
                    self.start_inter,
                    true,
                )?;
                gm(
                    &mut q,
                    ps_p as u64,
                    self.ent_first0_w.ptr as u64,
                    None,
                    ea_p as u64,
                    ki,
                    self.ent_inter,
                    wd,
                    false,
                )?;
                gm(
                    &mut q,
                    lw_p as u64,
                    self.end_w0.ptr as u64,
                    Some(&self.end_b0),
                    mid_p as u64,
                    ki,
                    self.end_inter,
                    wd,
                    true,
                )?;
                gm(
                    &mut q,
                    mid_p as u64,
                    self.end_w1.ptr as u64,
                    Some(&self.end_b1),
                    pe_p as u64,
                    ki,
                    wd,
                    self.end_inter,
                    true,
                )?;
                gm(
                    &mut q,
                    pe_p as u64,
                    self.ent_first1_w.ptr as u64,
                    None,
                    eb_p as u64,
                    ki,
                    self.ent_inter,
                    wd,
                    false,
                )?;
                let hg = ((k * ent_f) as u64).div_ceil(256).min(1024) as u32;
                let aa = [
                    Arg::Ptr(ea_p as u64),
                    Arg::Ptr(eb_p as u64),
                    Arg::Ptr(self.ent_bias.ptr as u64),
                    Arg::Ptr(eh_p as u64),
                    Arg::I32(ki),
                    Arg::I32(self.ent_inter),
                ];
                self.add_bias_relu.launch(&ctx.c, &mut q, "head_add_two_bias_relu", &aa, [hg, 1, 1]).map_err(error)?;
                gm(
                    &mut q,
                    eh_p as u64,
                    self.ent_last_w.ptr as u64,
                    Some(&self.ent_last_b),
                    er_p as u64,
                    ki,
                    wd,
                    self.ent_inter,
                    false,
                )?;
                gm(
                    &mut q,
                    er_p as u64,
                    self.pair_first0_w.ptr as u64,
                    None,
                    hf_p as u64,
                    ki,
                    self.pair_inter,
                    wd,
                    false,
                )?;
                gm(
                    &mut q,
                    er_p as u64,
                    self.pair_first1_w.ptr as u64,
                    None,
                    tf_p as u64,
                    ki,
                    self.pair_inter,
                    wd,
                    false,
                )?;
            }
            if p > 0 && n_labels > 0 {
                unsafe { copy_h2d_staged(ctx, &mut q, stage_up, &mut at, pair_idx_p, bytes(pairs))? };
                gm(
                    &mut q,
                    types_p as u64,
                    self.pair_fold_w.ptr as u64,
                    None,
                    ft_p as u64,
                    n_labels as i32,
                    self.pair_inter,
                    self.width,
                    false,
                )?;
                gm(
                    &mut q,
                    self.pair_last_b.ptr as u64,
                    types_p as u64,
                    None,
                    fb_p as u64,
                    1,
                    n_labels as i32,
                    self.width,
                    false,
                )?;
                self.common.score_factored(
                    ctx,
                    &mut q,
                    hf_p as u64,
                    tf_p as u64,
                    Some(self.pair_bias.ptr as u64),
                    pair_idx_p as u64,
                    p as i32,
                    ft_p as u64,
                    Some(fb_p as u64),
                    n_labels as i32,
                    self.pair_inter,
                    true,
                    false,
                    false,
                    logits_p as u64,
                    0,
                    bad,
                    BAD_SCORE,
                )?;
                unsafe { ctx.c.copy(&mut q, stage_down as *mut _, logits_p, logits_bytes).map_err(error)? };
            }
            let mut host_bad = 0u32;
            unsafe {
                ctx.c
                    .copy(&mut q, stage_down.add(logits_bytes.next_multiple_of(64)) as *mut _, flags_p, 4)
                    .map_err(error)?;
            }
            ctx.c.sync(&mut q).map_err(error)?;
            unsafe {
                if p > 0 && n_labels > 0 {
                    std::ptr::copy_nonoverlapping(stage_down, out_logits.as_mut_ptr() as *mut u8, logits_bytes);
                }
                std::ptr::copy_nonoverlapping(
                    stage_down.add(logits_bytes.next_multiple_of(64)),
                    &mut host_bad as *mut u32 as *mut u8,
                    4,
                );
            }
            CommonKernels::check_bad_flag(host_bad, "glirel non-finite entity or pair score")
        })();
        settle(ctx, &mut q, res)
    }
}
