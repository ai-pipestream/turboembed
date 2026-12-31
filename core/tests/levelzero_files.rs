//! The first model on the GPU closes no other thread's file. Intel's
//! driver closes its render node twice as its Sysman half starts, and
//! between the two another thread can be given that number for a file or
//! a socket of its own, which the second close then closes: a test's
//! fixture in the nightly run (#2203, #5232), a client's connection in a
//! server that loads its first model while it serves. The backend does not
//! start Sysman on Linux; SYCL does, under oneDNN, and the backend has it
//! done first with its closes held (core/src/levelzero/sysman.rs).
//!
//! This binary's own `close` stands in for libc's, for the driver too, and
//! counts the closes of a number that is not open: with no other thread to
//! take it, the second close of the two is one. A binary of its own, with
//! one test: the driver starts once in a process.
//!
//! Built with the `levelzero` feature only, and it covers SYCL with
//! `levelzero-onednn`. Without a listed device the test fails;
//! TURBO_TEST_REQUIRE_LEVELZERO=0 lets it say it was skipped, and pass.

#![cfg(all(feature = "levelzero", target_os = "linux"))]

mod common;

use std::ffi::c_int;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use common::*;
use turbo::*;

/// Closes of a number that was not open, and closes that found the filter of
/// levelzero/sysman.rs with no one to answer: those of a thread the driver
/// left behind in it.
static STRAY: AtomicU32 = AtomicU32::new(0);

/// libc's close, counting the strays. A negative number is no file's.
#[unsafe(no_mangle)]
unsafe extern "C" fn close(fd: c_int) -> c_int {
    let rc = unsafe { libc::syscall(libc::SYS_close, fd) } as c_int;
    let failed = if rc != 0 { std::io::Error::last_os_error().raw_os_error() } else { None };
    if fd >= 0 && matches!(failed, Some(libc::EBADF | libc::ENOSYS)) {
        STRAY.fetch_add(1, Relaxed);
    }
    rc
}

#[test]
fn the_first_model_closes_no_number_twice() {
    // What a library opened later finds under the name.
    let found = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"close".as_ptr()) };
    assert_eq!(found, close as *mut libc::c_void, "the driver would call libc's close, not this file's");
    assert_eq!(unsafe { libc::close(c_int::MAX) }, -1);
    assert_eq!(STRAY.swap(0, Relaxed), 1, "a close of a number that is not open is counted");

    let mut rt = std::ptr::null_mut();
    assert_eq!(unsafe { turbo_runtime_create(std::ptr::null(), &mut rt, &mut new_error()) }, 0);
    let device = first_runnable(rt, "levelzero");
    unsafe { turbo_runtime_release(rt) };
    if let Err(why) = device {
        return skip_or_fail("the_first_model_closes_no_number_twice", "levelzero", &why);
    }
    let model = Loaded::load_on(&tiny_bundle(), |rt| first_of(rt, "levelzero").unwrap()).unwrap();
    let session = Session::create(model.m, Some(&session_desc(0, 0, TURBO_PRECISION_FASTEST))).unwrap();
    let info = session.info();
    if cfg!(feature = "levelzero-onednn") {
        assert_eq!(field(&info.choices), "linear=onednn;forced=", "SYCL did not start");
    }
    let tokens = Tokens::new(&vec![vec![1; info.max_seq as usize]; info.max_batch as usize], 0);
    session.write_tokens(&tokens.batch(), None).unwrap();
    session.run().unwrap();
    drop((session, model));
    assert_eq!(STRAY.load(Relaxed), 0, "closes of a number that was not open, or that no one answered");
}
