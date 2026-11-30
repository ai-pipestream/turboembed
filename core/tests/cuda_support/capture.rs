//! Graph-capture contention helpers shared across CUDA capture tests:
//! pinning sessions to graph mode, running a closure inside a live
//! `capture_lock`-guarded stream capture, proving an operation waits out
//! that capture, and running worker rounds beside session creation.

use std::ffi::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

unsafe extern "C" {
    fn turbo_cuda_during_capture(
        ordinal: c_int,
        during: extern "C" fn(*mut c_void),
        arg: *mut c_void,
        msg: *mut c_char,
        len: usize,
    ) -> c_int;
}

/// Pins sessions made during its lifetime to CUDA graph mode (`cublas = 0`),
/// restoring the ambient `TURBO_CUDA_CUBLAS` behavior on drop.
pub struct GraphCaptureMode;

impl GraphCaptureMode {
    pub fn pin() -> Self {
        turbo::cuda::use_cublas(Some(0));
        Self
    }
}

impl Drop for GraphCaptureMode {
    fn drop(&mut self) {
        turbo::cuda::use_cublas(None);
    }
}

/// Runs `f` on the current thread while `turbo_cuda::capture_lock()` is held
/// across a live thread-local stream capture on `ordinal`.
pub fn during_capture<F: FnOnce()>(ordinal: u32, f: F) {
    struct Call<F> {
        f: Option<F>,
        panic: Option<Box<dyn std::any::Any + Send + 'static>>,
    }
    extern "C" fn trampoline<F: FnOnce()>(raw: *mut c_void) {
        let call = unsafe { &mut *(raw as *mut Call<F>) };
        if let Some(f) = call.f.take() {
            call.panic = catch_unwind(AssertUnwindSafe(f)).err();
        }
    }
    let mut call = Call { f: Some(f), panic: None };
    let mut msg = [0 as c_char; 256];
    let rc = unsafe {
        turbo_cuda_during_capture(
            ordinal as c_int,
            trampoline::<F>,
            (&mut call as *mut Call<F>).cast::<c_void>(),
            msg.as_mut_ptr(),
            msg.len(),
        )
    };
    if rc != 0 && call.f.is_some() {
        trampoline::<F>((&mut call as *mut Call<F>).cast::<c_void>());
    }
    if let Some(p) = call.panic {
        resume_unwind(p);
    }
    if rc != 0 {
        let err = unsafe { std::ffi::CStr::from_ptr(msg.as_ptr()) }.to_string_lossy();
        panic!("turbo_cuda_during_capture on cuda:{ordinal} failed ({rc}): {err}");
    }
}

/// Proves that `op` cannot complete while `capture_lock` is held across an
/// active stream capture: `capturing` is cleared before `during_capture`
/// releases the lock, so a guarded `op` never observes `capturing == true`
/// regardless of scheduler jitter, while an unguarded `op` finishes inside
/// the hold window and fails.
pub fn assert_waits_out_capture(ordinal: u32, label: &str, op: impl FnOnce() + Send) {
    let capturing = AtomicBool::new(false);
    let ready = Barrier::new(2);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            ready.wait();
            op();
            assert!(!capturing.load(Ordering::Acquire), "{label} finished while a graph capture held capture_lock");
        });
        during_capture(ordinal, || {
            capturing.store(true, Ordering::Release);
            ready.wait();
            std::thread::sleep(Duration::from_millis(25));
            capturing.store(false, Ordering::Release);
        });
        worker.join().unwrap();
    });
}

/// Rounds of `round` until `done`, counted. The first round's end is
/// reported at `started` whether it failed or not, so the thread waiting
/// there never waits on a round that will not come.
pub fn rounds_until(
    started: &Barrier,
    done: &AtomicBool,
    mut round: impl FnMut() -> Result<(), String>,
) -> Result<usize, String> {
    let mut rounds = 0usize;
    loop {
        let r = round();
        rounds += 1;
        if rounds == 1 {
            started.wait();
        }
        r?;
        if done.load(Ordering::Relaxed) {
            return Ok(rounds);
        }
    }
}
