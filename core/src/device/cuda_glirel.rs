//! CUDA FFI wrapper for `core/cuda/glirel.cu`.

use std::ffi::{c_char, c_int};
use std::ptr;

use super::cuda_heads::{checked_add_i32, checked_mul_i32, decode_status, to_i32, to_ordinal};
use crate::status::{Error, INVALID_SHAPE, Result};

#[repr(C)]
struct RawGlirel {
    _private: [u8; 0],
}

#[repr(C)]
struct RawWork {
    _private: [u8; 0],
}

#[repr(C)]
pub(super) struct RawGlirelDesc {
    pub proj_w: *const f32,
    pub proj_b: *const f32,
    pub lstm_w: *const f32,
    pub lstm_u: *const f32,
    pub lstm_b: *const f32,
    pub prompt_w0: *const f32,
    pub prompt_b0: *const f32,
    pub prompt_w1: *const f32,
    pub prompt_b1: *const f32,
    pub start_w0: *const f32,
    pub start_b0: *const f32,
    pub start_w1: *const f32,
    pub start_b1: *const f32,
    pub end_w0: *const f32,
    pub end_b0: *const f32,
    pub end_w1: *const f32,
    pub end_b1: *const f32,
    pub ent_first0_w: *const f32,
    pub ent_first1_w: *const f32,
    pub ent_bias: *const f32,
    pub ent_last_w: *const f32,
    pub ent_last_b: *const f32,
    pub pair_first0_w: *const f32,
    pub pair_first1_w: *const f32,
    pub pair_bias: *const f32,
    pub pair_fold_w: *const f32,
    pub pair_last_b: *const f32,
    pub ordinal: i32,
    pub enc_width: i32,
    pub width: i32,
    pub prompt_inter: i32,
    pub start_inter: i32,
    pub end_inter: i32,
    pub ent_inter: i32,
    pub pair_inter: i32,
}

#[repr(C)]
struct RawPassArgs {
    rows: *const f32,
    out_lstm: *mut f32,
    out_types: *mut f32,
    n_words: i32,
    n_labels: i32,
    copy_outputs: i32,
}

#[repr(C)]
struct RawPairsArgs {
    host_lstm: *const f32,
    host_types: *const f32,
    entities: *const i32,
    pairs: *const i32,
    out_logits: *mut f32,
    n_words: i32,
    n_labels: i32,
    n_entities: i32,
    n_pairs: i32,
    use_work_state: i32,
}

unsafe extern "C" {
    fn turbo_cuda_glirel_new(
        desc: *const RawGlirelDesc,
        out: *mut *mut RawGlirel,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
    fn turbo_cuda_glirel_free(g: *mut RawGlirel);
    fn turbo_cuda_glirel_work_free(w: *mut RawWork);
    fn turbo_cuda_glirel_pass(
        g: *const RawGlirel,
        work: *mut *mut RawWork,
        args: *const RawPassArgs,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
    fn turbo_cuda_glirel_pairs(
        g: *const RawGlirel,
        work: *mut *mut RawWork,
        args: *const RawPairsArgs,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
}

pub(super) struct GlirelHead(*mut RawGlirel);

unsafe impl Send for GlirelHead {}
unsafe impl Sync for GlirelHead {}

pub(super) struct Work(*mut RawWork);

unsafe impl Send for Work {}

impl Default for Work {
    fn default() -> Self {
        Self(ptr::null_mut())
    }
}

pub(super) struct PairsReq<'a> {
    pub host_states: Option<(&'a [f32], &'a [f32])>,
    pub n_words: usize,
    pub n_labels: usize,
    pub entities: &'a [i32],
    pub pairs: &'a [i32],
    pub out_logits: &'a mut [f32],
}

impl GlirelHead {
    pub(super) fn from_raw_desc(ordinal: u32, mut desc: RawGlirelDesc) -> Result<Self> {
        desc.ordinal = to_ordinal("glirel", ordinal)?;
        let (mut raw, mut msg) = (ptr::null_mut(), [0u8; 256]);
        let code = unsafe { turbo_cuda_glirel_new(&desc, &mut raw, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("glirel", "glirel non-finite head activation or pair score", code, &msg).map(|()| Self(raw))
    }

    pub(super) fn run_pass(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
        outputs: Option<(&mut [f32], &mut [f32])>,
        work: &mut Work,
    ) -> Result<()> {
        let n_words_i = to_i32("glirel", "words", n_words)?;
        let n_labels_i = to_i32("glirel", "labels", n_labels)?;
        let (two_m, _) = checked_mul_i32("glirel", "2 * labels", n_labels, 2)?;
        let _ = checked_add_i32("glirel", "words + 2 * labels", n_words, two_m)?;
        let (copy_outputs, out_lstm, out_types) = match outputs {
            Some((l, t)) => (1, l.as_mut_ptr(), t.as_mut_ptr()),
            None => (0, ptr::null_mut(), ptr::null_mut()),
        };
        let args = RawPassArgs {
            rows: rows.as_ptr(),
            out_lstm,
            out_types,
            n_words: n_words_i,
            n_labels: n_labels_i,
            copy_outputs,
        };
        let mut msg = [0u8; 256];
        let code = unsafe { turbo_cuda_glirel_pass(self.0, &mut work.0, &args, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("glirel", "glirel non-finite head activation or recurrent state", code, &msg)
    }

    pub(super) fn run_pairs(&self, req: PairsReq<'_>, work: &mut Work) -> Result<()> {
        if !req.entities.len().is_multiple_of(2) || !req.pairs.len().is_multiple_of(2) {
            return Err(Error::new(INVALID_SHAPE, "glirel head: entities and pairs must be index pairs"));
        }
        let n_words = to_i32("glirel", "words", req.n_words)?;
        let n_labels = to_i32("glirel", "labels", req.n_labels)?;
        let (n_ent, n_pairs_u) = (req.entities.len() / 2, req.pairs.len() / 2);
        let n_entities = to_i32("glirel", "entities", n_ent)?;
        let n_pairs = to_i32("glirel", "pairs", n_pairs_u)?;
        let _ = checked_mul_i32("glirel", "pairs * labels", n_pairs_u, req.n_labels)?;
        let (use_work_state, host_lstm, host_types) = match req.host_states {
            Some((l, t)) => (0, l.as_ptr(), t.as_ptr()),
            None => (1, ptr::null(), ptr::null()),
        };
        let args = RawPairsArgs {
            host_lstm,
            host_types,
            entities: req.entities.as_ptr(),
            pairs: req.pairs.as_ptr(),
            out_logits: req.out_logits.as_mut_ptr(),
            n_words,
            n_labels,
            n_entities,
            n_pairs,
            use_work_state,
        };
        let mut msg = [0u8; 256];
        let code = unsafe { turbo_cuda_glirel_pairs(self.0, &mut work.0, &args, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("glirel", "glirel non-finite entity or pair score", code, &msg)
    }
}

impl Drop for GlirelHead {
    fn drop(&mut self) {
        unsafe { turbo_cuda_glirel_free(self.0) }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        unsafe { turbo_cuda_glirel_work_free(self.0) }
    }
}
