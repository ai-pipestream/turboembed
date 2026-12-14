//! CUDA FFI wrapper for `core/cuda/gliner.cu`.

use std::ffi::{c_char, c_int};
use std::ptr;

use super::cuda_heads::{checked_add_i32, checked_mul_i32, decode_status, to_i32, to_ordinal};
use super::gliner::CompactCandidate;
use crate::status::{Error, INVALID_SHAPE, Result};

#[repr(C)]
struct RawGliner {
    _private: [u8; 0],
}

#[repr(C)]
struct RawWork {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct RawGlinerDesc {
    pub proj_w: *const f32,
    pub proj_b: *const f32,
    pub prompt_w0: *const f32,
    pub prompt_b0: *const f32,
    pub prompt_w1: *const f32,
    pub prompt_b1: *const f32,
    pub lstm_w: *const f32,
    pub lstm_u: *const f32,
    pub lstm_b: *const f32,
    pub start_w0: *const f32,
    pub start_b0: *const f32,
    pub start_w1: *const f32,
    pub start_b1: *const f32,
    pub end_w0: *const f32,
    pub end_b0: *const f32,
    pub end_w1: *const f32,
    pub end_b1: *const f32,
    pub first_start_w: *const f32,
    pub first_end_w: *const f32,
    pub first_b: *const f32,
    pub fold_w: *const f32,
    pub last_b: *const f32,
    pub tok_proj_w: *const f32,
    pub tok_proj_b: *const f32,
    pub lbl_proj_w: *const f32,
    pub lbl_proj_b: *const f32,
    pub tok_mlp_w0: *const f32,
    pub tok_mlp_b0: *const f32,
    pub tok_mlp_w1: *const f32,
    pub tok_mlp_b1: *const f32,
    pub ordinal: i32,
    pub enc_hidden: i32,
    pub hidden: i32,
    pub prompt_inter: i32,
    pub boundary_inter: i32,
    pub span_inter: i32,
    pub has_prompt_mlp: i32,
    pub token_level: i32,
    pub out_project_mlp: i32,
}

#[repr(C)]
struct RawRunArgs {
    states: *const f32,
    pairs: *const i32,
    out_logits: *mut f32,
    out_scores: *mut f32,
    compact_out: *mut CompactCandidate,
    compact_count: *mut u32,
    n_labels: i32,
    n_words: i32,
    num_spans: i32,
    compact_cap: u32,
    filter_threshold: f32,
}

unsafe extern "C" {
    fn turbo_cuda_gliner_new(
        desc: *const RawGlinerDesc,
        out: *mut *mut RawGliner,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
    fn turbo_cuda_gliner_free(g: *mut RawGliner);
    fn turbo_cuda_gliner_work_free(w: *mut RawWork);
    fn turbo_cuda_gliner_run(
        g: *const RawGliner,
        work: *mut *mut RawWork,
        args: *const RawRunArgs,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
}

pub(super) struct GlinerHead(*mut RawGliner);

unsafe impl Send for GlinerHead {}
unsafe impl Sync for GlinerHead {}

pub(super) struct Work(*mut RawWork);

unsafe impl Send for Work {}

impl Default for Work {
    fn default() -> Self {
        Self(ptr::null_mut())
    }
}

pub(super) struct RunAll<'a> {
    pub states: &'a [f32],
    pub pairs: &'a [i32],
    pub n_labels: usize,
    pub n_words: usize,
    pub out_logits: &'a mut [f32],
    pub out_scores: &'a mut [f32],
}

pub(super) struct RunThreshold<'a> {
    pub states: &'a [f32],
    pub pairs: &'a [i32],
    pub n_labels: usize,
    pub n_words: usize,
    pub threshold: f32,
    pub compact_out: &'a mut [CompactCandidate],
}

fn check_ffi_dims(n_labels: usize, n_words: usize, pairs_len: usize) -> Result<(i32, i32, i32)> {
    if !pairs_len.is_multiple_of(2) {
        return Err(Error::new(INVALID_SHAPE, "gliner head: span pairs must be (start, end) pairs"));
    }
    let n_labels_i = to_i32("gliner", "labels", n_labels)?;
    let n_words_i = to_i32("gliner", "words", n_words)?;
    let num_spans = pairs_len / 2;
    let num_spans_i = to_i32("gliner", "spans", num_spans)?;
    let _ = checked_add_i32("gliner", "labels + words", n_labels, n_words)?;
    let _ = checked_mul_i32("gliner", "words * labels", n_words, n_labels)?;
    let _ = checked_mul_i32("gliner", "spans * labels", num_spans, n_labels)?;
    Ok((n_labels_i, n_words_i, num_spans_i))
}

impl GlinerHead {
    pub(super) fn from_raw_desc(ordinal: u32, mut desc: RawGlinerDesc) -> Result<Self> {
        desc.ordinal = to_ordinal("gliner", ordinal)?;
        let (mut raw, mut msg) = (ptr::null_mut(), [0u8; 256]);
        let code = unsafe { turbo_cuda_gliner_new(&desc, &mut raw, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("gliner", "gliner non-finite head activation or span score", code, &msg).map(|()| Self(raw))
    }

    pub(super) fn run_all(&self, req: RunAll<'_>, work: &mut Work) -> Result<()> {
        let (n_labels, n_words, num_spans) = check_ffi_dims(req.n_labels, req.n_words, req.pairs.len())?;
        let mut msg = [0u8; 256];
        let args = RawRunArgs {
            states: req.states.as_ptr(),
            pairs: req.pairs.as_ptr(),
            out_logits: req.out_logits.as_mut_ptr(),
            out_scores: req.out_scores.as_mut_ptr(),
            compact_out: ptr::null_mut(),
            compact_count: ptr::null_mut(),
            n_labels,
            n_words,
            num_spans,
            compact_cap: 0,
            filter_threshold: -1.0,
        };
        let code = unsafe { turbo_cuda_gliner_run(self.0, &mut work.0, &args, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("gliner", "gliner non-finite head activation or span score", code, &msg)
    }

    pub(super) fn run_threshold(&self, req: RunThreshold<'_>, work: &mut Work) -> Result<usize> {
        let (n_labels, n_words, num_spans) = check_ffi_dims(req.n_labels, req.n_words, req.pairs.len())?;
        let cap = u32::try_from(req.compact_out.len()).unwrap_or(u32::MAX);
        let (mut count, mut msg) = (0u32, [0u8; 256]);
        let args = RawRunArgs {
            states: req.states.as_ptr(),
            pairs: req.pairs.as_ptr(),
            out_logits: ptr::null_mut(),
            out_scores: ptr::null_mut(),
            compact_out: req.compact_out.as_mut_ptr(),
            compact_count: &mut count,
            n_labels,
            n_words,
            num_spans,
            compact_cap: cap,
            filter_threshold: req.threshold,
        };
        let code = unsafe { turbo_cuda_gliner_run(self.0, &mut work.0, &args, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("gliner", "gliner non-finite head activation or span score", code, &msg)?;
        Ok(count as usize)
    }
}

impl Drop for GlinerHead {
    fn drop(&mut self) {
        unsafe { turbo_cuda_gliner_free(self.0) }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        unsafe { turbo_cuda_gliner_work_free(self.0) }
    }
}
