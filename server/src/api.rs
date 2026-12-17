//! The library through its C interface, as any caller uses it: each handle
//! owned by a Rust value that releases it once, each struct passed with its
//! struct_size set, and each failure kept as the turbo_error the call filled.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code))]

use std::ffi::{CStr, c_char};
use std::ptr;
use std::sync::{Mutex, OnceLock, PoisonError};

use turbo::*;

/// A failed call: the status code, turbo_error.field and turbo_error.message.
/// A refusal the server makes itself is one of these too, with its own
/// message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub code: i32,
    pub field: u32,
    pub message: String,
}

impl Failure {
    pub fn new(code: i32, field: u32, message: impl Into<String>) -> Failure {
        Failure { code, field, message: message.into() }
    }
}

pub type Result<T> = std::result::Result<T, Failure>;

/// A fixed C string buffer as text, up to its NUL.
pub use turbo::backend::cstr as field;

fn text(s: &str) -> turbo_text {
    turbo_text { ptr: s.as_ptr() as *const c_char, len: s.len() as u64 }
}

/// Call `f` with a fresh turbo_error; a status other than 0 is a Failure.
fn check(f: impl FnOnce(*mut turbo_error) -> i32) -> Result<()> {
    let mut err = turbo_error::empty();
    let rc = f(&mut err);
    if rc != 0 {
        return Err(Failure { code: rc, field: err.field, message: field(&err.message) });
    }
    Ok(())
}

/// turbo_version().
pub fn version() -> String {
    unsafe { CStr::from_ptr(turbo_version()) }.to_string_lossy().into_owned()
}

/// turbo_status_name(code).
pub fn status_name(code: i32) -> String {
    unsafe { CStr::from_ptr(turbo_status_name(code)) }.to_string_lossy().into_owned()
}

fn sized<T>() -> T {
    // Every struct the library fills starts with struct_size; the rest is
    // zero until the call writes it.
    let mut v: T = unsafe { std::mem::zeroed() };
    unsafe { *(&mut v as *mut T as *mut u32) = size_of::<T>() as u32 };
    v
}

// Runtime, context and model may be used from any thread (turbo.h,
// Conventions).
pub struct Runtime(*mut turbo_runtime, Log);

/// The runtime's log, held by every handle made from the runtime: the
/// core keeps a runtime alive as long as anything made from it, and any
/// of those can log, so the log's allocation (the callback's user data)
/// lives until the last of them is released (#2512). Each handle drops
/// it after its own release call.
pub type Log = std::sync::Arc<crate::runtime_log::RuntimeLog>;
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

/// [`Runtime::once`] for any value and any way of making it.
fn once_with<T>(cell: &OnceLock<T>, create: impl FnOnce() -> Result<T>) -> Result<&T> {
    static CREATING: Mutex<()> = Mutex::new(());
    if let Some(made) = cell.get() {
        return Ok(made);
    }
    let _one_at_a_time = CREATING.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(made) = cell.get() {
        return Ok(made);
    }
    let made = create()?;
    Ok(cell.get_or_init(|| made))
}

impl Runtime {
    /// A runtime that logs to stderr and keeps its warnings (#2512). The
    /// log lives as long as this handle and every handle made from it.
    pub fn create() -> Result<Runtime> {
        let log = crate::runtime_log::RuntimeLog::new();
        let desc = log.desc();
        let mut rt = ptr::null_mut();
        check(|e| unsafe { turbo_runtime_create(&desc, &mut rt, e) })?;
        Ok(Runtime(rt, log))
    }

    /// The runtime in `cell`, created on first use and at most once in
    /// this process at a time, however many callers arrive together: a
    /// load, a training job and every first `Capabilities` call come
    /// through here. Creating a runtime probes every linked backend, so
    /// two at once would probe one device from two threads, and all but
    /// one would be dropped. A creation that fails is tried again by the
    /// next caller.
    pub(crate) fn once(cell: &OnceLock<Runtime>) -> Result<&Runtime> {
        once_with(cell, Runtime::create)
    }

    #[cfg(all(test, feature = "npu"))]
    pub(crate) unsafe fn with_test_backends(backends: &[&'static turbo::backend::turbo_backend]) -> Result<Runtime> {
        let rt = unsafe { turbo::runtime_with_test_backends(backends) }
            .map_err(|e| Failure::new(e.code, e.field, e.message))?;
        Ok(Runtime(rt, crate::runtime_log::RuntimeLog::new()))
    }

    /// What the library logged on this runtime.
    pub fn log(&self) -> &Log {
        &self.1
    }

    pub fn device_count(&self) -> Result<u32> {
        let mut n = 0;
        check(|e| unsafe { turbo_runtime_device_count(self.0, &mut n, e) })?;
        Ok(n)
    }

    pub fn device_info(&self, index: u32) -> Result<turbo_device_info> {
        let mut info: turbo_device_info = sized();
        check(|e| unsafe { turbo_runtime_device_info(self.0, index, &mut info, e) })?;
        Ok(info)
    }

    pub fn capability(&self, index: u32, task: u32, precision: u32) -> Result<turbo_capability> {
        let mut cap: turbo_capability = sized();
        check(|e| unsafe { turbo_runtime_capability(self.0, index, task, precision, &mut cap, e) })?;
        Ok(cap)
    }

    pub fn select(&self, task: u32) -> Result<u32> {
        let mut out = 0;
        check(|e| unsafe { turbo_runtime_select(self.0, task, &mut out, ptr::null_mut(), 0, e) })?;
        Ok(out)
    }

    pub fn probe_failure(&self, backend: &str) -> Result<Option<String>> {
        unsafe { turbo::runtime_probe_failure(self.0, backend) }.map_err(|e| Failure {
            code: e.code,
            field: e.field,
            message: e.message,
        })
    }

    pub(crate) fn device_identity(&self, index: u32) -> Result<(&'static str, u32)> {
        unsafe { turbo::runtime_device_identity(self.0, index) }.map_err(|e| Failure::new(e.code, e.field, e.message))
    }

    pub(crate) fn device_probe_failure(&self, backend: &str, ordinal: u32) -> Result<Option<String>> {
        unsafe { turbo::runtime_device_probe_failure(self.0, backend, ordinal) }
            .map_err(|e| Failure::new(e.code, e.field, e.message))
    }

    pub fn context(&self, device: u32) -> Result<Context> {
        let mut c = ptr::null_mut();
        check(|e| unsafe { turbo_context_create(self.0, device, &mut c, e) })?;
        Ok(Context(c, self.1.clone()))
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe { turbo_runtime_release(self.0) };
    }
}

pub struct Context(*mut turbo_context, Log);
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    pub fn load(&self, bundle_path: &str) -> Result<Model> {
        let mut m = ptr::null_mut();
        check(|e| unsafe { turbo_model_load(self.0, text(bundle_path), &mut m, e) })?;
        Ok(Model(m, self.1.clone()))
    }

    /// A packed [rows, cols] buffer of `dtype` at `placement`.
    pub fn alloc(&self, placement: u32, dtype: u32, rows: u32, cols: u32) -> Result<Buffer> {
        let desc = turbo_buffer_desc {
            struct_size: size_of::<turbo_buffer_desc>() as u32,
            placement,
            dtype,
            ndim: 2,
            shape: [rows as u64, cols as u64],
            bytes: 0,
        };
        let mut b = ptr::null_mut();
        check(|e| unsafe { turbo_buffer_alloc(self.0, &desc, &mut b, e) })?;
        Ok(Buffer(b, self.1.clone()))
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe { turbo_context_release(self.0) };
    }
}

pub struct Model(*mut turbo_model, Log);
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

impl Model {
    pub(crate) fn handle(&self) -> &turbo_model {
        // This Model owns the non-null handle for the lifetime of the borrow.
        unsafe { &*self.0 }
    }

    pub fn info(&self) -> Result<turbo_model_info> {
        let mut info: turbo_model_info = sized();
        check(|e| unsafe { turbo_model_get_info(self.0, &mut info, e) })?;
        Ok(info)
    }

    pub fn session(&self, desc: &turbo_session_desc) -> Result<Session> {
        let mut s = ptr::null_mut();
        check(|e| unsafe { turbo_session_create(self.0, desc, &mut s, e) })?;
        Ok(Session(std::sync::atomic::AtomicPtr::new(s), self.1.clone()))
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { turbo_model_release(self.0) };
    }
}

pub struct Buffer(
    *mut turbo_buffer,
    #[expect(dead_code, reason = "held so the runtime's log outlives this buffer's release")] Log,
);
// A buffer is released from whichever thread drops the response that holds
// it; it has one owner at a time.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn host_ptr(&self) -> Result<*mut u8> {
        let mut p = ptr::null_mut();
        check(|e| unsafe { turbo_buffer_host_ptr(self.0, &mut p, e) })?;
        Ok(p.cast())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { turbo_buffer_release(self.0) };
    }
}

/// A session. Writes and runs go only through the one request that holds it
/// in the model's pool; turbo_session_get_info reads what was fixed at
/// turbo_session_create.
pub struct Session(std::sync::atomic::AtomicPtr<turbo_session>, Log);
unsafe impl Send for Session {}
unsafe impl Sync for Session {}

impl Session {
    pub(crate) fn as_ptr(&self) -> *mut turbo_session {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn replace(&self, next: Session) {
        let next_ptr = next.0.swap(ptr::null_mut(), std::sync::atomic::Ordering::AcqRel);
        let prev_ptr = self.0.swap(next_ptr, std::sync::atomic::Ordering::AcqRel);
        if !prev_ptr.is_null() {
            unsafe { turbo_session_release(prev_ptr) };
        }
    }

    pub fn info(&self) -> Result<turbo_session_info> {
        let mut info: turbo_session_info = sized();
        check(|e| unsafe { turbo_session_get_info(self.as_ptr(), &mut info, e) })?;
        Ok(info)
    }

    pub fn write_text(&self, texts: &[turbo_text], opts: &turbo_embed_options) -> Result<()> {
        let count = u32::try_from(texts.len())
            .map_err(|_| Failure::new(TURBO_E_INVALID_SHAPE, 0, "more texts than a uint32_t holds"))?;
        check(|e| unsafe { turbo_embed_write_text(self.as_ptr(), texts.as_ptr(), count, opts, e) })
    }

    /// What the last text or pair write made of each text or query (#2511).
    pub fn row_tokens(&self, rows: usize) -> Result<Vec<turbo_row_tokens>> {
        let mut out = vec![turbo_row_tokens::default(); rows];
        let mut n = 0u32;
        let cap =
            u32::try_from(rows).map_err(|_| Failure::new(TURBO_E_INVALID_SHAPE, 0, "more rows than a uint32_t"))?;
        check(|e| unsafe { turbo_session_row_tokens(self.as_ptr(), out.as_mut_ptr(), cap, &mut n, e) })?;
        out.truncate(n as usize);
        Ok(out)
    }

    /// The tokens each pair of the last pair write gave the encoder,
    /// every window's (turbo_session_pair_tokens).
    pub fn pair_tokens(&self, pairs: usize) -> Result<Vec<u64>> {
        let mut out = vec![0u64; pairs];
        let mut n = 0u32;
        let cap =
            u32::try_from(pairs).map_err(|_| Failure::new(TURBO_E_INVALID_SHAPE, 0, "more pairs than a uint32_t"))?;
        check(|e| unsafe { turbo_session_pair_tokens(self.as_ptr(), out.as_mut_ptr(), cap, &mut n, e) })?;
        out.truncate(n as usize);
        Ok(out)
    }

    pub fn write_tokens(&self, batch: &turbo_token_batch, opts: &turbo_embed_options) -> Result<()> {
        check(|e| unsafe { turbo_embed_write_tokens(self.as_ptr(), batch, opts, e) })
    }

    pub fn write_ranges(
        &self,
        batch: &turbo_token_batch,
        ranges: &[turbo_token_range],
        opts: &turbo_embed_options,
    ) -> Result<()> {
        let count = u32::try_from(ranges.len())
            .map_err(|_| Failure::new(TURBO_E_INVALID_SHAPE, 0, "more ranges than a uint32_t holds"))?;
        check(|e| unsafe { turbo_embed_write_ranges(self.as_ptr(), batch, ranges.as_ptr(), count, opts, e) })
    }

    pub fn write_pairs(&self, pairs: &[turbo_text_pair], opts: &turbo_rerank_options) -> Result<()> {
        let count = u32::try_from(pairs.len())
            .map_err(|_| Failure::new(TURBO_E_INVALID_SHAPE, 0, "more pairs than a uint32_t holds"))?;
        check(|e| unsafe { turbo_rerank_write_pairs(self.as_ptr(), pairs.as_ptr(), count, opts, e) })
    }

    pub fn run(&self) -> Result<Output> {
        let mut r = ptr::null_mut();
        check(|e| unsafe { turbo_session_run(self.as_ptr(), &mut r, e) })?;
        Ok(Output(r, self.1.clone()))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let ptr = *self.0.get_mut();
        if !ptr.is_null() {
            unsafe { turbo_session_release(ptr) };
        }
    }
}

/// A run's result.
pub struct Output(*mut turbo_result, Log);
unsafe impl Send for Output {}
unsafe impl Sync for Output {}

impl Output {
    pub fn info(&self) -> Result<turbo_result_info> {
        let mut info: turbo_result_info = sized();
        check(|e| unsafe { turbo_result_get_info(self.0, &mut info, e) })?;
        Ok(info)
    }

    /// turbo_result_read into a new vector of `bytes` bytes.
    pub fn read(&self, bytes: u64) -> Result<Vec<u8>> {
        let n = usize::try_from(bytes).map_err(|_| Failure::new(TURBO_E_OUT_OF_MEMORY, 0, "result too large"))?;
        let mut v: Vec<u8> = Vec::with_capacity(n);
        let mut written = 0;
        check(|e| unsafe { turbo_result_read(self.0, v.as_mut_ptr().cast(), bytes, &mut written, e) })?;
        // The library wrote `written` bytes, at most the capacity it was given.
        unsafe { v.set_len(written.min(bytes) as usize) };
        Ok(v)
    }

    pub fn buffer(&self) -> Result<Buffer> {
        let mut b = ptr::null_mut();
        check(|e| unsafe { turbo_result_buffer(self.0, &mut b, e) })?;
        Ok(Buffer(b, self.1.clone()))
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        unsafe { turbo_result_release(self.0) };
    }
}

// Status codes of turbo.h.
pub const TURBO_OK: i32 = 0;
pub const TURBO_E_INVALID_ARGUMENT: i32 = 256;
pub const TURBO_E_INVALID_STRUCT_SIZE: i32 = 257;
pub const TURBO_E_INVALID_UTF8: i32 = 258;
pub const TURBO_E_INVALID_HANDLE: i32 = 259;
pub const TURBO_E_INVALID_SHAPE: i32 = 260;
pub const TURBO_E_INVALID_STATE: i32 = 261;
pub const TURBO_E_INVALID_ENUM: i32 = 262;
pub const TURBO_E_UNSUPPORTED: i32 = 512;
pub const TURBO_E_UNSUPPORTED_OPTION: i32 = 513;
pub const TURBO_E_UNSUPPORTED_TASK: i32 = 514;
pub const TURBO_E_OUT_OF_MEMORY: i32 = 768;
pub const TURBO_E_BUSY: i32 = 769;
pub const TURBO_E_CAPACITY: i32 = 771;
pub const TURBO_E_DEVICE_NOT_FOUND: i32 = 1024;
pub const TURBO_E_DEVICE_UNAVAILABLE: i32 = 1025;
pub const TURBO_E_RUNTIME: i32 = 1026;
pub const TURBO_E_BUNDLE_NOT_FOUND: i32 = 1280;
pub const TURBO_E_BUNDLE_INVALID: i32 = 1281;
pub const TURBO_E_BUNDLE_INTEGRITY: i32 = 1282;
pub const TURBO_E_BUNDLE_NO_ARTIFACT: i32 = 1283;
pub const TURBO_E_INTERNAL: i32 = 1536;
pub const TURBO_E_PANIC: i32 = 1537;

/// Enum values as text: the header constant without `TURBO_`. A value the
/// header gives no constant for is its decimal.
pub mod names {
    use turbo::*;

    fn pick(table: &[(u32, &str)], v: u32) -> String {
        table.iter().find(|(k, _)| *k == v).map(|(_, n)| n.to_string()).unwrap_or_else(|| v.to_string())
    }

    pub const TRUNCATE: &[(u32, &str)] = &[
        (TURBO_TRUNCATE_MODEL, "TRUNCATE_MODEL"),
        (TURBO_TRUNCATE_NONE, "TRUNCATE_NONE"),
        (TURBO_TRUNCATE_RIGHT, "TRUNCATE_RIGHT"),
        (TURBO_TRUNCATE_LEFT, "TRUNCATE_LEFT"),
    ];
    pub const PROMPT: &[(u32, &str)] = &[
        (TURBO_PROMPT_NONE, "PROMPT_NONE"),
        (TURBO_PROMPT_QUERY, "PROMPT_QUERY"),
        (TURBO_PROMPT_DOCUMENT, "PROMPT_DOCUMENT"),
    ];
    pub const NORMALIZE: &[(u32, &str)] = &[
        (TURBO_NORMALIZE_MODEL, "NORMALIZE_MODEL"),
        (TURBO_NORMALIZE_NONE, "NORMALIZE_NONE"),
        (TURBO_NORMALIZE_L2, "NORMALIZE_L2"),
    ];
    pub const POOLING: &[(u32, &str)] = &[
        (TURBO_POOLING_MODEL, "POOLING_MODEL"),
        (TURBO_POOLING_MEAN, "POOLING_MEAN"),
        (TURBO_POOLING_CLS, "POOLING_CLS"),
        (TURBO_POOLING_LAST, "POOLING_LAST"),
    ];
    pub const QUANTIZE: &[(u32, &str)] = &[
        (TURBO_QUANTIZE_MODEL, "QUANTIZE_MODEL"),
        (TURBO_QUANTIZE_NONE, "QUANTIZE_NONE"),
        (TURBO_QUANTIZE_INT8, "QUANTIZE_INT8"),
        (TURBO_QUANTIZE_UBINARY, "QUANTIZE_UBINARY"),
    ];
    pub const PRECISION: &[(u32, &str)] = &[
        (TURBO_PRECISION_MODEL, "PRECISION_MODEL"),
        (TURBO_PRECISION_FASTEST, "PRECISION_FASTEST"),
        (TURBO_PRECISION_EXACT, "PRECISION_EXACT"),
    ];
    const TASK: &[(u32, &str)] = &[
        (TURBO_TASK_EMBED, "TASK_EMBED"),
        (TURBO_TASK_RERANK, "TASK_RERANK"),
        (TURBO_TASK_EXTRACTIVE_QA, "TASK_EXTRACTIVE_QA"),
    ];
    const PAIR: &[(u32, &str)] = &[(TURBO_PAIR_BERT, "PAIR_BERT"), (TURBO_PAIR_ROBERTA, "PAIR_ROBERTA")];
    const DTYPE: &[(u32, &str)] = &[
        (TURBO_DTYPE_I8, "DTYPE_I8"),
        (TURBO_DTYPE_U8, "DTYPE_U8"),
        (TURBO_DTYPE_I32, "DTYPE_I32"),
        (TURBO_DTYPE_F16, "DTYPE_F16"),
        (TURBO_DTYPE_BF16, "DTYPE_BF16"),
        (TURBO_DTYPE_F32, "DTYPE_F32"),
    ];
    const DEVICE: &[(u32, &str)] = &[
        (TURBO_DEVICE_CPU, "DEVICE_CPU"),
        (TURBO_DEVICE_GPU, "DEVICE_GPU"),
        (TURBO_DEVICE_IGPU, "DEVICE_IGPU"),
        (TURBO_DEVICE_NPU, "DEVICE_NPU"),
    ];
    const CAP: &[(u32, &str)] = &[(0, "CAP_UNSUPPORTED"), (1, "CAP_EXPERIMENTAL"), (2, "CAP_SUPPORTED")];
    const PLACE: &[(u32, &str)] = &[
        (TURBO_PLACE_HOST, "PLACE_HOST"),
        (TURBO_PLACE_PINNED, "PLACE_PINNED"),
        (TURBO_PLACE_DEVICE, "PLACE_DEVICE"),
        (TURBO_PLACE_SHARED, "PLACE_SHARED"),
    ];
    const STAGE: &[(u32, &str)] = &[
        (TURBO_STAGE_UNUSED, "STAGE_UNUSED"),
        (TURBO_STAGE_HOST, "STAGE_HOST"),
        (TURBO_STAGE_DEVICE, "STAGE_DEVICE"),
        (TURBO_STAGE_FUSED, "STAGE_FUSED"),
    ];
    const LICENSE_CLASS: &[(u32, &str)] = &[
        (TURBO_LICENSE_CLASS_UNSTATED, "LICENSE_CLASS_UNSTATED"),
        (TURBO_LICENSE_CLASS_PERMISSIVE, "LICENSE_CLASS_PERMISSIVE"),
        (TURBO_LICENSE_CLASS_LGPL, "LICENSE_CLASS_LGPL"),
        (TURBO_LICENSE_CLASS_SHARE_ALIKE, "LICENSE_CLASS_SHARE_ALIKE"),
        (TURBO_LICENSE_CLASS_GPL, "LICENSE_CLASS_GPL"),
        (TURBO_LICENSE_CLASS_LOCAL_ONLY, "LICENSE_CLASS_LOCAL_ONLY"),
    ];
    /// The embed task's stage constants, by index.
    pub const EMBED_STAGES: [&str; TURBO_EMBED_STAGE_COUNT] = [
        "EMBED_STAGE_TOKENIZE",
        "EMBED_STAGE_UPLOAD",
        "EMBED_STAGE_LOOKUP",
        "EMBED_STAGE_ENCODE",
        "EMBED_STAGE_POOL",
        "EMBED_STAGE_NORMALIZE",
        "EMBED_STAGE_DOWNLOAD",
    ];
    /// The rerank task's stage constants, by index.
    pub const RERANK_STAGES: [&str; TURBO_RERANK_STAGE_COUNT] =
        ["RERANK_STAGE_TOKENIZE", "RERANK_STAGE_ENCODE", "RERANK_STAGE_HEAD", "RERANK_STAGE_POOL"];

    pub fn task(v: u32) -> String {
        pick(TASK, v)
    }
    pub fn pair_template(v: u32) -> String {
        pick(PAIR, v)
    }
    pub fn dtype(v: u32) -> String {
        pick(DTYPE, v)
    }
    pub fn device_kind(v: u32) -> String {
        pick(DEVICE, v)
    }
    pub fn cap(v: u32) -> String {
        pick(CAP, v)
    }
    pub fn place(v: u32) -> String {
        pick(PLACE, v)
    }
    pub fn stage(v: u32) -> String {
        pick(STAGE, v)
    }
    pub fn pooling(v: u32) -> String {
        pick(POOLING, v)
    }
    pub fn normalize(v: u32) -> String {
        pick(NORMALIZE, v)
    }
    pub fn precision(v: u32) -> String {
        pick(PRECISION, v)
    }
    pub fn license_class(v: u32) -> String {
        pick(LICENSE_CLASS, v)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, OnceLock};

    use super::{Failure, once_with};

    /// Callers that arrive together make the value once and all get that
    /// one; a creation that fails is not kept, and the next caller tries.
    #[test]
    fn callers_that_arrive_together_create_once() {
        let (cell, made, gate) = (OnceLock::new(), AtomicUsize::new(0), Barrier::new(16));
        let create = || {
            // Long enough for every caller to be past the first look.
            std::thread::sleep(std::time::Duration::from_millis(20));
            Ok(made.fetch_add(1, Ordering::SeqCst) + 1)
        };
        let got: Vec<usize> = std::thread::scope(|scope| {
            let call = || (gate.wait(), *once_with(&cell, create).unwrap()).1;
            let callers: Vec<_> = (0..16).map(|_| scope.spawn(call)).collect();
            callers.into_iter().map(|c| c.join().unwrap()).collect()
        });
        assert_eq!((made.load(Ordering::SeqCst), got), (1, vec![1; 16]));

        let (cell, tries) = (OnceLock::new(), AtomicUsize::new(0));
        let failing = || match tries.fetch_add(1, Ordering::SeqCst) {
            0 => Err(Failure::new(13, 0, "no driver")),
            n => Ok(n),
        };
        assert_eq!(once_with(&cell, failing).unwrap_err().message, "no driver");
        assert_eq!(once_with(&cell, failing).copied().unwrap(), 1);
        assert_eq!((once_with(&cell, failing).copied().unwrap(), tries.load(Ordering::SeqCst)), (1, 2));
    }
}
