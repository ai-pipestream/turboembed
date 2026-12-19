//! Request, init, and reusable workspace types for [`super::gliner::GlinerHead`].

use super::{Grown, Mem};
use crate::device::gliner::{CompactCandidate, LinearWeights};

pub(super) struct PromptMlp {
    pub w0: Mem,
    pub b0: Mem,
    pub w1: Mem,
    pub b1: Mem,
    pub inter: i32,
}

pub(super) enum SpanMode {
    Marker {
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
        first_b: Mem,
        out_mlp: Option<(Mem, Mem)>,
        boundary_inter: i32,
        span_inter: i32,
    },
    Token {
        tok_proj_w: Mem,
        tok_proj_b: Mem,
        lbl_proj_w: Mem,
        lbl_proj_b: Mem,
        tok_mlp_w0: Mem,
        tok_mlp_b0: Mem,
        tok_mlp_w1: Mem,
        tok_mlp_b1: Mem,
    },
}

pub(crate) struct RunAll<'a> {
    pub(crate) states: &'a [f32],
    pub(crate) pairs: &'a [i32],
    pub(crate) n_labels: usize,
    pub(crate) n_words: usize,
    pub(crate) out_logits: &'a mut [f32],
    pub(crate) out_scores: &'a mut [f32],
}

pub(crate) struct RunThreshold<'a> {
    pub(crate) states: &'a [f32],
    pub(crate) pairs: &'a [i32],
    pub(crate) n_labels: usize,
    pub(crate) n_words: usize,
    pub(crate) threshold: f32,
    pub(crate) compact_out: &'a mut [CompactCandidate],
}

#[derive(Default)]
pub(crate) struct Work {
    pub(super) states: Grown,
    pub(super) pairs: Grown,
    pub(super) projected: Grown,
    pub(super) prompts: Grown,
    pub(super) mid: Grown,
    pub(super) lstm_proj: Grown,
    pub(super) lstm_state: Grown,
    pub(super) words: Grown,
    pub(super) starts: Grown,
    pub(super) ends: Grown,
    pub(super) start_f: Grown,
    pub(super) end_f: Grown,
    pub(super) folded_prompts: Grown,
    pub(super) folded_bias: Grown,
    pub(super) tok_feat: Grown,
    pub(super) tok_mid: Grown,
    pub(super) tok_logits3: Grown,
    pub(super) logits: Grown,
    pub(super) scores: Grown,
    pub(super) compact: Grown,
    pub(super) flags: Grown,
    pub(super) stage_up: Grown,
    pub(super) stage_down: Grown,
}

pub(crate) struct MarkerInit<'a> {
    pub start_first: LinearWeights<'a>,
    pub start_last: LinearWeights<'a>,
    pub end_first: LinearWeights<'a>,
    pub end_last: LinearWeights<'a>,
    pub first_start_w: &'a [f32],
    pub first_end_w: &'a [f32],
    pub first_b: &'a [f32],
    pub fold_and_last_b: Option<(&'a [f32], &'a [f32])>,
    pub boundary_inter: usize,
    pub span_inter: usize,
}

pub(crate) struct TokenInit<'a> {
    pub proj_token: LinearWeights<'a>,
    pub proj_label: LinearWeights<'a>,
    pub out_first: LinearWeights<'a>,
    pub out_last: LinearWeights<'a>,
}

pub(crate) enum SpanInit<'a> {
    Marker(MarkerInit<'a>),
    Token(TokenInit<'a>),
}

pub(crate) struct GlinerInit<'a> {
    pub enc_hidden: usize,
    pub hidden: usize,
    pub projection: LinearWeights<'a>,
    pub prompt: Option<(LinearWeights<'a>, LinearWeights<'a>)>,
    pub lstm_w: &'a [f32],
    pub lstm_u: &'a [f32],
    pub lstm_b: &'a [f32],
    pub span: SpanInit<'a>,
}
