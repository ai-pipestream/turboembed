//! Shared FFI error, text, and array-boundary checks.

use std::cell::UnsafeCell;
use std::fmt::{self, Write};

use super::*;

thread_local! {
    static LAST_ERROR: UnsafeCell<[c_char; TURBO_ERROR_MESSAGE_LEN]> = const {
        UnsafeCell::new([0; TURBO_ERROR_MESSAGE_LEN])
    };
}

pub(crate) fn set_last_error(msg: &str) {
    LAST_ERROR.with(|slot| {
        let buf = unsafe { &mut *slot.get() };
        if msg.is_empty() {
            buf[0] = 0;
        } else {
            write_str(buf, msg);
        }
    });
}

// ---- Calling convention ----------------------------------------------------

/// Run `f` behind the header's rules: the error struct's size is checked
/// before anything else, a panic stops at this boundary, and the status is
/// both returned and written to `err`.
pub(super) unsafe fn call(err: *mut turbo_error, f: impl FnOnce() -> Result<()>) -> i32 {
    if let Some(code) = unsafe { invalid_error_size(err) } {
        return code;
    }
    let outcome = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| Err(panic_error(p)));
    match outcome {
        Ok(()) => unsafe { report(err, status::OK, 0, "") },
        Err(e) => unsafe { report(err, e.code, e.field, &e.message) },
    }
}

unsafe fn invalid_error_size(err: *mut turbo_error) -> Option<i32> {
    if let Some(e) = unsafe { err.as_ref() }
        && e.struct_size as usize != size_of::<turbo_error>()
    {
        set_last_error("turbo_error.struct_size does not match this library");
        return Some(INVALID_STRUCT_SIZE);
    }
    None
}

/// Backend OOM uses the caller's stack slot instead of allocating an Error message.
pub(super) enum CallError {
    Rust(Error),
    BackendOutOfMemory,
}

impl From<Error> for CallError {
    fn from(err: Error) -> Self {
        Self::Rust(err)
    }
}

pub(super) struct BackendError {
    raw: turbo_error,
    context: (&'static str, &'static str),
}

impl BackendError {
    pub(super) fn check(
        &mut self,
        backend: &'static backend::turbo_backend,
        operation: &'static str,
        f: impl FnOnce(*mut turbo_error) -> i32,
    ) -> std::result::Result<(), CallError> {
        match f(&mut self.raw) {
            status::OK => Ok(()),
            status::OUT_OF_MEMORY => {
                self.context = (backend.name(), operation);
                Err(CallError::BackendOutOfMemory)
            }
            code => Err(backend::failed(backend, operation, code, &self.raw).into()),
        }
    }

    unsafe fn report_oom(&self, err: *mut turbo_error) -> i32 {
        // The backend's message is NUL-terminated UTF-8.
        let text = std::ffi::CStr::from_bytes_until_nul(message_bytes(&self.raw.message))
            .ok()
            .and_then(|message| message.to_str().ok())
            .unwrap_or("out of memory");
        let (backend, operation) = self.context;
        let mut message = [0; TURBO_ERROR_MESSAGE_LEN];
        write_message(&mut message, format_args!("{backend} backend, {operation}: {text}"));
        let message = std::ffi::CStr::from_bytes_until_nul(message_bytes(&message))
            .expect("write_message terminates the buffer")
            .to_str()
            .expect("write_message preserves UTF-8");
        unsafe { report(err, status::OUT_OF_MEMORY, self.raw.field, message) }
    }
}

pub(super) unsafe fn call_with_backend(
    err: *mut turbo_error,
    f: impl FnOnce(&mut BackendError) -> std::result::Result<(), CallError>,
) -> i32 {
    if let Some(code) = unsafe { invalid_error_size(err) } {
        return code;
    }
    let mut backend = BackendError { raw: new_error(), context: ("", "") };
    let outcome = catch_unwind(AssertUnwindSafe(|| f(&mut backend))).unwrap_or_else(|p| Err(panic_error(p).into()));
    match outcome {
        Ok(()) => unsafe { report(err, status::OK, 0, "") },
        Err(CallError::Rust(e)) => unsafe { report(err, e.code, e.field, &e.message) },
        Err(CallError::BackendOutOfMemory) => unsafe { backend.report_oom(err) },
    }
}

unsafe fn report(err: *mut turbo_error, code: i32, field: u32, message: &str) -> i32 {
    set_last_error(message);
    if let Some(out) = unsafe { err.as_mut() } {
        out.code = code;
        out.field = field;
        write_str(&mut out.message, message);
    }
    code
}

pub(crate) fn write_message(dst: &mut [c_char], message: fmt::Arguments<'_>) {
    struct Writer<'a>(&'a mut [c_char]);

    impl Write for Writer<'_> {
        fn write_str(&mut self, value: &str) -> fmt::Result {
            let mut len = value.len().min(self.0.len() - 1);
            while !value.is_char_boundary(len) {
                len -= 1;
            }
            write_str(self.0, &value[..len]);
            self.0 = &mut std::mem::take(&mut self.0)[len..];
            if len == value.len() { Ok(()) } else { Err(fmt::Error) }
        }
    }

    dst[0] = 0;
    let _ = Writer(dst).write_fmt(message);
}

fn message_bytes(message: &[c_char]) -> &[u8] {
    // c_char is one byte on all supported targets.
    unsafe { std::slice::from_raw_parts(message.as_ptr().cast(), message.len()) }
}

/// The error a panic caught at a language boundary becomes: the C ABI's
/// and the Java entry points' alike.
pub(crate) fn panic_error(p: Box<dyn std::any::Any + Send>) -> Error {
    let why = p
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_default();
    Error::new(PANIC, format!("panic in libturbo: {why}"))
}

/// Copy `s` into a NUL-terminated buffer, cut at a character boundary.
pub(crate) fn write_str(dst: &mut [c_char], s: &str) {
    let mut n = s.len().min(dst.len() - 1);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    for (d, b) in dst.iter_mut().zip(&s.as_bytes()[..n]) {
        *d = *b as c_char;
    }
    dst[n] = 0;
}

pub(super) unsafe fn text<'a, W: std::fmt::Display + ?Sized>(t: turbo_text, what: &W) -> Result<&'a str> {
    if t.len == 0 {
        return Ok("");
    }
    if t.ptr.is_null() {
        return Err(Error::new(INVALID_ARGUMENT, format!("{what}: NULL with length {}", t.len)));
    }
    let len = text_len(t, what)?;
    let bytes = unsafe { std::slice::from_raw_parts(t.ptr.cast::<u8>(), len) };
    std::str::from_utf8(bytes).map_err(|e| Error::new(INVALID_UTF8, format!("{what}: {e}")))
}

pub(super) unsafe fn out_ptr<'a, T>(p: *mut T, what: &str) -> Result<&'a mut T> {
    unsafe { p.as_mut() }.ok_or_else(|| Error::new(INVALID_ARGUMENT, format!("{what} is NULL")))
}

pub(super) fn sized(struct_size: u32, want: usize, what: &str) -> Result<()> {
    if struct_size as usize != want {
        return Err(Error::new(
            INVALID_STRUCT_SIZE,
            format!("{what}.struct_size is {struct_size}, this library knows {want}"),
        ));
    }
    Ok(())
}

// ---- Library -----------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "C" fn turbo_version() -> *const c_char {
    VERSION.get_or_init(version).as_ptr()
}

/// The version and the backends linked into this build, in device order.
pub(super) static VERSION: std::sync::OnceLock<std::ffi::CString> = std::sync::OnceLock::new();

pub(super) fn version() -> std::ffi::CString {
    let mut v = String::from(record::library_version());
    for b in backend::linked() {
        v.push(' ');
        v.push_str(b.name());
    }
    std::ffi::CString::new(v).expect("backend names hold no NUL")
}

impl turbo_error {
    /// An empty error for one call of the C interface: its size set, and
    /// no status, field or message. A call writes its outcome there, so
    /// a caller makes a new one where it wants one call's outcome alone.
    pub fn empty() -> turbo_error {
        turbo_error {
            struct_size: size_of::<turbo_error>() as u32,
            code: 0,
            field: 0,
            message: [0; TURBO_ERROR_MESSAGE_LEN],
        }
    }
}

pub(crate) fn new_error() -> turbo_error {
    turbo_error::empty()
}

/// A backend's `device_count`: the number of devices its driver lists
/// (none without a driver), or, when loading the driver failed, a refusal
/// with `DEVICE_UNAVAILABLE` and why.
///
/// # Safety
/// `out` is valid for a write; `err` is NULL or valid for the call.
#[cfg(any(feature = "levelzero", feature = "npu"))]
pub(crate) unsafe fn write_device_count(
    listed: std::result::Result<Option<usize>, &str>,
    out: *mut u32,
    err: *mut turbo_error,
) -> i32 {
    match listed {
        Ok(n) => {
            unsafe { *out = n.unwrap_or(0) as u32 };
            0
        }
        Err(message) => unsafe { backend::refuse(err, status::DEVICE_UNAVAILABLE, message) },
    }
}

/// Releases a session and what it was made from, in that order: the
/// session, its model, the context and the runtime.
///
/// # Safety
/// Each handle is NULL or live and not released elsewhere.
pub(crate) unsafe fn release_session_chain(
    session: *mut turbo_session,
    model: *mut turbo_model,
    context: *mut turbo_context,
    runtime: *mut turbo_runtime,
) {
    unsafe {
        turbo_session_release(session);
        turbo_model_release(model);
        turbo_context_release(context);
        turbo_runtime_release(runtime);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn turbo_status_name(code: i32) -> *const c_char {
    status::name(code).as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn turbo_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| unsafe { (*slot.get()).as_ptr() })
}

// ---- Runtime -------------------------------------------------------------------

/// Validate a foreign array's extent before converting counts or making slices.
pub(super) fn array_len<T>(count: u64, what: &str) -> Result<usize> {
    let size = size_of::<T>().max(1) as u64;
    if count > isize::MAX as u64 / size {
        return Err(Error::new(INVALID_SHAPE, format!("{what}: {count} elements exceed the addressable slice size")));
    }
    Ok(count as usize)
}

/// Check text metadata before reserving token buffers or dispatching work.
pub(super) fn text_len(t: turbo_text, what: &(impl std::fmt::Display + ?Sized)) -> Result<usize> {
    if t.len > isize::MAX as u64 || (t.len != 0 && t.ptr.is_null()) {
        return Err(Error::new(INVALID_ARGUMENT, format!("{what}: invalid text pointer or length {}", t.len)));
    }
    Ok(t.len as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_extents_check_bytes_before_conversion() {
        let limit = isize::MAX as u64 / 4;
        assert_eq!(array_len::<i32>(limit, "ids").unwrap() as u64, limit);
        assert_eq!(array_len::<i32>(limit + 1, "ids").unwrap_err().code, INVALID_SHAPE);
        assert!(array_len::<[u32; 2]>(isize::MAX as u64 / 8 + 1, "spans").is_err());
        assert!(array_len::<i32>(u32::MAX as u64 * u32::MAX as u64, "rows").is_err());
        assert_eq!(array_len::<i32>(0, "empty").unwrap(), 0);
    }

    /// An empty error is the one the calling convention takes: of this
    /// library's size, with no status, field or message. A call through
    /// it passes the size check and leaves its outcome there; one of
    /// another size is refused before the call runs.
    #[test]
    fn an_empty_error_is_one_a_call_takes_and_writes_its_outcome_to() {
        let mut e = turbo_error::empty();
        assert_eq!(e.struct_size as usize, size_of::<turbo_error>());
        assert_eq!((e.code, e.field), (0, 0));
        assert!(e.message.iter().all(|&c| c == 0));
        assert_eq!(new_error().struct_size, e.struct_size);

        let refused = || Err(Error::field(INVALID_ARGUMENT, 7, "no such thing"));
        assert_eq!(unsafe { call(&mut e, refused) }, INVALID_ARGUMENT);
        assert_eq!((e.code, e.field), (INVALID_ARGUMENT, 7));
        assert_eq!(crate::backend::cstr(&e.message), "no such thing");
        assert_eq!(unsafe { call(&mut e, || Ok(())) }, 0);
        assert_eq!((e.code, e.field), (0, 0));
        assert_eq!(crate::backend::cstr(&e.message), "");

        let mut ran = false;
        e.struct_size -= 1;
        let run = || {
            ran = true;
            Ok(())
        };
        assert_eq!(unsafe { call(&mut e, run) }, INVALID_STRUCT_SIZE);
        assert!(!ran);
    }

    #[test]
    fn text_metadata_checks_do_not_dereference_foreign_pointers() {
        let empty = turbo_text { ptr: std::ptr::null(), len: 0 };
        assert_eq!(text_len(empty, "text").unwrap(), 0);
        assert!(text_len(turbo_text { len: 1, ..empty }, "text").is_err());
        let view = turbo_text { ptr: std::ptr::dangling(), len: u64::MAX };
        assert!(text_len(view, "text").is_err());
    }
}
