//! The CUDA side of [`super::mlm`]: `core/cuda/mlm.cu` through its C
//! interface. Weights stay in device memory; each [`Work`] holds its own
//! non-blocking stream and device scratch buffers so concurrent slots run
//! independently on one [`MlmHead`].

use std::ffi::{c_char, c_int};
use std::ptr;

use crate::status::{DEVICE_NOT_FOUND, Error, INVALID_ARGUMENT, OUT_OF_MEMORY, RUNTIME, Result};

#[repr(C)]
struct RawMlm {
    _private: [u8; 0],
}

#[repr(C)]
struct RawWork {
    _private: [u8; 0],
}

#[repr(C)]
struct RawMlmDesc {
    tw: *const f32,
    tb: *const f32,
    ln_w: *const f32,
    ln_b: *const f32,
    dw: *const f32,
    db: *const f32,
    ordinal: i32,
    hidden: i32,
    vocab: i32,
    f16: i32,
    ln_eps: f32,
}

#[repr(C)]
struct RawRunArgs {
    states: *const f32,
    active: *const u8,
    spans: *const i32,
    peaks: *mut f32,
    bad_term: *mut i32,
    rows: i32,
    num_spans: i32,
}

unsafe extern "C" {
    fn turbo_cuda_mlm_new(desc: *const RawMlmDesc, out: *mut *mut RawMlm, msg: *mut c_char, len: usize) -> c_int;
    fn turbo_cuda_mlm_free(m: *mut RawMlm);
    fn turbo_cuda_mlm_work_free(w: *mut RawWork);
    fn turbo_cuda_mlm_run(
        m: *const RawMlm,
        work: *mut *mut RawWork,
        args: *const RawRunArgs,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
}

const NOT_FINITE_STATE: c_int = 1;
const NOT_FINITE_TERM: c_int = 2;
const NO_DEVICE: c_int = 3;
const NO_MEMORY: c_int = 4;

fn decode_mlm_status(code: c_int, msg: &[u8], bad_term: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    if code == NOT_FINITE_STATE {
        return Err(Error::new(INVALID_ARGUMENT, "hidden state contains non-finite value"));
    }
    if code == NOT_FINITE_TERM {
        return Err(Error::new(INVALID_ARGUMENT, format!("MLM logit of term {bad_term} is not finite")));
    }
    let end = msg.iter().position(|&b| b == 0).unwrap_or(msg.len());
    let detail = format!("mlm on CUDA: {}", String::from_utf8_lossy(&msg[..end]));
    match code {
        NO_DEVICE => Err(Error::new(DEVICE_NOT_FOUND, detail)),
        NO_MEMORY => Err(Error::new(OUT_OF_MEMORY, detail)),
        _ => Err(Error::new(RUNTIME, detail)),
    }
}

fn to_i32(v: usize, what: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::new(INVALID_ARGUMENT, format!("mlm on CUDA: {what} {v} exceeds i32")))
}

/// Validated MLM head weights uploaded once onto one CUDA device.
pub(super) struct MlmHead(*mut RawMlm);

// Weights are written once during construction and read-only afterward;
// every run executes on its caller-owned `Work` stream and buffers.
unsafe impl Send for MlmHead {}
unsafe impl Sync for MlmHead {}

/// Stream and high-water-mark device buffers reused across runs.
pub(super) struct Work(*mut RawWork);

unsafe impl Send for Work {}

impl Default for Work {
    fn default() -> Self {
        Self(ptr::null_mut())
    }
}

pub(super) struct Run<'a> {
    pub states: &'a [f32],
    pub active: Option<&'a [u8]>,
    pub spans: &'a [i32],
    pub rows: usize,
}

impl MlmHead {
    pub(super) fn new(ordinal: u32, cpu: &crate::mlm::MlmHead, f16: bool) -> Result<Self> {
        let ordinal = i32::try_from(ordinal).map_err(|_| Error::new(DEVICE_NOT_FOUND, "mlm: no such CUDA ordinal"))?;
        let hidden = to_i32(cpu.hidden, "hidden")?;
        let vocab = to_i32(cpu.vocab, "vocab")?;
        let desc = RawMlmDesc {
            tw: cpu.transform.weight().as_ptr(),
            tb: cpu.transform.bias().as_ptr(),
            ln_w: cpu.ln_weight.as_ptr(),
            ln_b: cpu.ln_bias.as_ptr(),
            dw: cpu.decoder().weight().as_ptr(),
            db: cpu.decoder().bias().as_ptr(),
            ordinal,
            hidden,
            vocab,
            f16: i32::from(f16),
            ln_eps: cpu.ln_eps,
        };
        let (mut raw, mut msg) = (ptr::null_mut(), [0u8; 256]);
        let code = unsafe { turbo_cuda_mlm_new(&desc, &mut raw, msg.as_mut_ptr().cast(), msg.len()) };
        decode_mlm_status(code, &msg, 0).map(|()| Self(raw))
    }

    pub(super) fn run(&self, req: Run<'_>, peaks: &mut [f32], work: &mut Work) -> Result<()> {
        let rows = to_i32(req.rows, "rows")?;
        let num_spans = to_i32(req.spans.len() / 2, "spans")?;
        let (mut bad_term, mut msg) = (0i32, [0u8; 256]);
        let args = RawRunArgs {
            states: req.states.as_ptr(),
            active: req.active.map_or(ptr::null(), <[u8]>::as_ptr),
            spans: req.spans.as_ptr(),
            peaks: peaks.as_mut_ptr(),
            bad_term: &mut bad_term,
            rows,
            num_spans,
        };
        let code = unsafe { turbo_cuda_mlm_run(self.0, &mut work.0, &args, msg.as_mut_ptr().cast(), msg.len()) };
        decode_mlm_status(code, &msg, bad_term)
    }
}

impl Drop for MlmHead {
    fn drop(&mut self) {
        unsafe { turbo_cuda_mlm_free(self.0) }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        unsafe { turbo_cuda_mlm_work_free(self.0) }
    }
}
