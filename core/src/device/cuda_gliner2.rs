//! CUDA FFI wrapper for `core/cuda/gliner2.cu`.

use std::ffi::{c_char, c_int};
use std::ptr;

use super::cuda_heads::{checked_mul_i32, decode_status, to_i32, to_ordinal};
use crate::status::{Error, INVALID_SHAPE, Result};

#[repr(C)]
struct RawGliner2 {
    _private: [u8; 0],
}

#[repr(C)]
struct RawWork {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct RawGliner2LayerDesc {
    pub in_proj_w: *const f32,
    pub in_proj_b: *const f32,
    pub out_proj_w: *const f32,
    pub out_proj_b: *const f32,
    pub linear1_w: *const f32,
    pub linear1_b: *const f32,
    pub linear2_w: *const f32,
    pub linear2_b: *const f32,
    pub norm1_w: *const f32,
    pub norm1_b: *const f32,
    pub norm2_w: *const f32,
    pub norm2_b: *const f32,
}

#[repr(C)]
pub(super) struct RawGliner2Desc {
    pub count_w0: *const f32,
    pub count_b0: *const f32,
    pub count_w1: *const f32,
    pub count_b1: *const f32,
    pub pos_gi: *const f32,
    pub gru_hh_w: *const f32,
    pub gru_hh_b: *const f32,
    pub tr_in_w: *const f32,
    pub tr_in_b: *const f32,
    pub layers: [RawGliner2LayerDesc; 2],
    pub out_w0: *const f32,
    pub out_b0: *const f32,
    pub out_w1: *const f32,
    pub out_b1: *const f32,
    pub out_w2: *const f32,
    pub out_b2: *const f32,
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
    pub first_bias: *const f32,
    pub fold_w: *const f32,
    pub last_b: *const f32,
    pub ordinal: i32,
    pub width: i32,
    pub max_width: i32,
    pub count_inter: i32,
    pub count_classes: i32,
    pub max_pos: i32,
    pub tr_width: i32,
    pub tr_ffn: i32,
    pub out_inter0: i32,
    pub out_inter1: i32,
    pub start_inter: i32,
    pub end_inter: i32,
    pub span_inter: i32,
}

#[repr(C)]
struct RawRunArgs {
    words: *const f32,
    p_rows: *const f32,
    field_rows: *const f32,
    task_field_counts: *const i32,
    task_instance_caps: *const i32,
    out_counts: *mut i32,
    out_instances: *mut i32,
    out_logits: *mut f32,
    n_words: i32,
    n_tasks: i32,
    total_fields: i32,
    logits_cap_floats: i32,
}

unsafe extern "C" {
    fn turbo_cuda_gliner2_new(
        desc: *const RawGliner2Desc,
        out: *mut *mut RawGliner2,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
    fn turbo_cuda_gliner2_free(g: *mut RawGliner2);
    fn turbo_cuda_gliner2_work_free(w: *mut RawWork);
    fn turbo_cuda_gliner2_run(
        g: *const RawGliner2,
        work: *mut *mut RawWork,
        args: *const RawRunArgs,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
}

pub(super) struct Gliner2Head {
    raw: *mut RawGliner2,
    max_width: usize,
}

unsafe impl Send for Gliner2Head {}
unsafe impl Sync for Gliner2Head {}

pub(super) struct Work(*mut RawWork);

unsafe impl Send for Work {}

impl Default for Work {
    fn default() -> Self {
        Self(ptr::null_mut())
    }
}

pub(super) struct RunReq<'a> {
    pub words: &'a [f32],
    pub n_words: usize,
    pub total_fields: usize,
    pub max_queries: usize,
    pub p_rows: &'a [f32],
    pub field_rows: &'a [f32],
    pub task_field_counts: &'a [i32],
    pub task_instance_caps: &'a [i32],
    pub out_counts: &'a mut [i32],
    pub out_instances: &'a mut [i32],
    pub out_logits: &'a mut [f32],
}

impl Gliner2Head {
    pub(super) fn from_raw_desc(ordinal: u32, mut desc: RawGliner2Desc) -> Result<Self> {
        desc.ordinal = to_ordinal("gliner2", ordinal)?;
        let max_width =
            usize::try_from(desc.max_width).map_err(|_| Error::new(INVALID_SHAPE, "gliner2 head: bad max_width"))?;
        let (mut raw, mut msg) = (ptr::null_mut(), [0u8; 256]);
        let code = unsafe { turbo_cuda_gliner2_new(&desc, &mut raw, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("gliner2", "gliner2 non-finite head activation or span score", code, &msg)
            .map(|()| Self { raw, max_width })
    }

    pub(super) fn run(&self, req: RunReq<'_>, work: &mut Work) -> Result<()> {
        let n_words = to_i32("gliner2", "words", req.n_words)?;
        let (num_spans, _) = checked_mul_i32("gliner2", "words * max_width", req.n_words, self.max_width)?;
        let n_tasks = to_i32("gliner2", "tasks", req.task_field_counts.len())?;
        let total_fields = to_i32("gliner2", "total_fields", req.total_fields)?;
        let _ = to_i32("gliner2", "max_queries", req.max_queries)?;
        let _ = checked_mul_i32("gliner2", "queries * spans", req.max_queries, num_spans)?;
        let logits_cap_floats = to_i32("gliner2", "logits_cap", req.out_logits.len())?;
        let args = RawRunArgs {
            words: req.words.as_ptr(),
            p_rows: req.p_rows.as_ptr(),
            field_rows: req.field_rows.as_ptr(),
            task_field_counts: req.task_field_counts.as_ptr(),
            task_instance_caps: req.task_instance_caps.as_ptr(),
            out_counts: req.out_counts.as_mut_ptr(),
            out_instances: req.out_instances.as_mut_ptr(),
            out_logits: req.out_logits.as_mut_ptr(),
            n_words,
            n_tasks,
            total_fields,
            logits_cap_floats,
        };
        let mut msg = [0u8; 256];
        let code = unsafe { turbo_cuda_gliner2_run(self.raw, &mut work.0, &args, msg.as_mut_ptr().cast(), msg.len()) };
        decode_status("gliner2", "gliner2 non-finite head activation or span score", code, &msg)
    }
}

impl Drop for Gliner2Head {
    fn drop(&mut self) {
        unsafe { turbo_cuda_gliner2_free(self.raw) }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        unsafe { turbo_cuda_gliner2_work_free(self.0) }
    }
}
