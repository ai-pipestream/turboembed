//! Runs whose frames do not come back in time (#939, #5022).
//! With TURBO_HAILO_FRAME_TIMEOUT_MS=0 a run's wait for a frame gives up
//! before the device answers, so the run fails as it does on a device that
//! stopped answering, with frames still in flight. The run then lets go of the
//! configured model, which brings those frames back. So the same session, one
//! made before it and one made after it run next, the release of the session
//! has nothing to wait for, and no frame's memory is kept, over failures
//! repeated.
//!
//! Its own test binary: the variable is read when a session is made, and
//! would reach the sessions of any test running beside it. Built with the
//! `hailo` feature, ignored unless asked for, with the bundle from
//! TURBO_TEST_BUNDLE (docs/hailo.md).

#![cfg(feature = "hailo")]

mod common;

use std::time::{Duration, Instant};

use common::*;
use turbo::status::{INVALID_ARGUMENT, RUNTIME};
use turbo::*;

unsafe extern "C" {
    /// Frame sets still charged after session release (core/hailo/devices.cpp).
    fn turbo_hailo_retired_frames() -> u32;
}

fn retired() -> u32 {
    unsafe { turbo_hailo_retired_frames() }
}

fn bundle() -> std::path::PathBuf {
    turbo_pins::require(std::path::PathBuf::from(
        std::env::var_os("TURBO_TEST_BUNDLE").expect("TURBO_TEST_BUNDLE is not set"),
    ))
}

/// A session made with the frame timeout set to `ms`, or its refusal.
fn session_at(l: &Loaded, batch: u32, ms: &str) -> Result<Session, Failure> {
    // SAFETY: this binary runs its one test, so no other thread reads the
    // environment.
    unsafe { std::env::set_var("TURBO_HAILO_FRAME_TIMEOUT_MS", ms) };
    let s = Session::create(l.m, Some(&session_desc(batch, 0, TURBO_PRECISION_MODEL)));
    unsafe { std::env::remove_var("TURBO_HAILO_FRAME_TIMEOUT_MS") };
    s
}

/// A run whose frames miss a timeout of 0. It fails, with its frames back.
fn times_out(s: &Session, texts: &[&str]) {
    let before = retired();
    s.write_text(texts, None).unwrap();
    let t = Instant::now();
    let Err(f) = s.run() else { panic!("a frame that did not come back in 0 ms fails the run") };
    println!("failed in {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(f.code, RUNTIME, "{f:?}");
    assert!(f.message.contains("frame "), "{f:?}");
    assert_eq!(retired(), before);
}

#[test]
#[ignore = "needs a Hailo device and TURBO_TEST_BUNDLE with a HEF for it"]
fn a_run_whose_frames_did_not_come_back_leaves_nothing_behind() {
    let l = Loaded::load_on(&bundle(), |rt| first_of(rt, "hailo").expect("a hailo device"))
        .unwrap_or_else(|e| panic!("{e:?}"));
    let batch = l.info().max_batch;
    let texts: Vec<String> = (0..batch).map(|i| format!("sentence number {i} about item {}", i * 7 % 13)).collect();
    let texts: Vec<&str> = texts.iter().map(String::as_str).collect();

    // A timeout that is not a whole number of ms up to ten minutes refuses
    // the session, rather than reaching HailoRT as a negative duration.
    for ms in ["", "-1", "10x", "600001", "18446744073709551616"] {
        let Err(f) = session_at(&l, batch, ms) else { panic!("{ms:?} is refused") };
        assert_eq!(f.code, INVALID_ARGUMENT, "{ms:?}: {f:?}");
    }

    let open = || Session::create(l.m, Some(&session_desc(batch, 0, TURBO_PRECISION_MODEL))).unwrap();
    let before = retired();
    let older = open();
    let right = older.embed(&texts, None).unwrap();
    assert_eq!((right.len(), right[0].len()), (batch as usize, l.info().dim as usize));

    // One session fails again and again, and in between the others give the
    // vectors they gave before.
    let hasty = session_at(&l, batch, "0").unwrap();
    for _ in 0..5 {
        times_out(&hasty, &texts);
        assert!(older.embed(&texts, None).unwrap() == right, "a session made before the failure");
        times_out(&hasty, &texts);
        assert!(open().embed(&texts, None).unwrap() == right, "a session made after the failure");
        times_out(&hasty, &texts);
        times_out(&hasty, &texts);
    }
    // Slots whose frames missed their time have new memory by now, and the
    // frames that had the old have given it back.
    assert_eq!(retired(), before, "frame sets kept after their frames came back");

    let t = Instant::now();
    drop(hasty);
    let took = t.elapsed();
    println!("released in {:.3} ms", took.as_secs_f64() * 1e3);
    assert!(took < Duration::from_millis(80), "the release took {took:?}");
    assert_eq!(retired(), before);

    // The session and the model released at once after such a run.
    let hasty = session_at(&l, batch, "0").unwrap();
    times_out(&hasty, &texts);
    let t = Instant::now();
    drop(hasty);
    drop(older);
    drop(l);
    let took = t.elapsed();
    println!("sessions and model released in {:.3} ms", took.as_secs_f64() * 1e3);
    assert!(took < Duration::from_secs(1), "the release took {took:?}");
    assert_eq!(retired(), before);
}
