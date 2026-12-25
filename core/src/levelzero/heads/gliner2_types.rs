//! Request, layer buffer, and reusable workspace types for [`super::gliner2::Gliner2Head`].

use std::sync::Arc;

use super::{Grown, HeadCtx, Mem, bytes};
use crate::device::gliner2::TransformerLayerWeights;
use crate::status::Result;

pub(super) struct LayerBuf {
    pub in_proj_w: Mem,
    pub in_proj_b: Mem,
    pub out_proj_w: Mem,
    pub out_proj_b: Mem,
    pub linear1_w: Mem,
    pub linear1_b: Mem,
    pub linear2_w: Mem,
    pub linear2_b: Mem,
    pub norm1_w: Mem,
    pub norm1_b: Mem,
    pub norm2_w: Mem,
    pub norm2_b: Mem,
}

#[derive(Default)]
pub(crate) struct Work {
    pub(super) words: Grown,
    pub(super) p_rows: Grown,
    pub(super) field_rows: Grown,
    pub(super) count_mid: Grown,
    pub(super) count_logits: Grown,
    pub(super) counts_dev: Grown,
    pub(super) word_mid: Grown,
    pub(super) proj_s: Grown,
    pub(super) proj_e: Grown,
    pub(super) start_f: Grown,
    pub(super) end_f: Grown,
    pub(super) span_pairs: Grown,
    pub(super) jobs_dev: Grown,
    pub(super) inst_spans_dev: Grown,
    pub(super) step_y: Grown,
    pub(super) x_tr: Grown,
    pub(super) qkv: Grown,
    pub(super) ctx_buf: Grown,
    pub(super) tr_tmp: Grown,
    pub(super) ffn_mid: Grown,
    pub(super) cats: Grown,
    pub(super) out_mid0: Grown,
    pub(super) out_mid1: Grown,
    pub(super) queries: Grown,
    pub(super) folded_queries: Grown,
    pub(super) folded_bias: Grown,
    pub(super) logits: Grown,
    pub(super) flags: Grown,
    pub(super) stage_up: Grown,
    pub(super) stage_down: Grown,
    pub(super) host_jobs: Vec<i32>,
    pub(super) host_spans: Vec<i32>,
}

pub(crate) struct RunReq<'a> {
    pub words: &'a [f32],
    pub n_words: usize,
    pub total_fields: usize,
    pub p_rows: &'a [f32],
    pub field_rows: &'a [f32],
    pub task_field_counts: &'a [i32],
    pub task_instance_caps: &'a [i32],
    pub out_counts: &'a mut [i32],
    pub out_instances: &'a mut [i32],
    pub out_logits: &'a mut [f32],
}

pub(super) fn up(ctx: &Arc<HeadCtx>, s: &[f32]) -> Result<Mem> {
    Mem::upload_sync(ctx, bytes(s))
}

pub(super) fn upload_layer(ctx: &Arc<HeadCtx>, l: &TransformerLayerWeights<'_>) -> Result<LayerBuf> {
    Ok(LayerBuf {
        in_proj_w: up(ctx, l.in_proj.weight)?,
        in_proj_b: up(ctx, l.in_proj.bias)?,
        out_proj_w: up(ctx, l.out_proj.weight)?,
        out_proj_b: up(ctx, l.out_proj.bias)?,
        linear1_w: up(ctx, l.linear1.weight)?,
        linear1_b: up(ctx, l.linear1.bias)?,
        linear2_w: up(ctx, l.linear2.weight)?,
        linear2_b: up(ctx, l.linear2.bias)?,
        norm1_w: up(ctx, l.norm1_weight)?,
        norm1_b: up(ctx, l.norm1_bias)?,
        norm2_w: up(ctx, l.norm2_weight)?,
        norm2_b: up(ctx, l.norm2_bias)?,
    })
}
