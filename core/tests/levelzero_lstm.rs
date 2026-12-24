//! turbo::device::lstm on Level Zero, where a run fails partway (#860): an
//! append refused after others were queued leaves nothing running on memory
//! that is then freed or written, so the next run on the same workspace is
//! the CPU form's again and every allocation is freed when the LSTMs and
//! workspaces go. Without a listed device, or on one without 2D block
//! reads, which cannot build the encoder's module (UNSUPPORTED), it fails;
//! TURBO_TEST_REQUIRE_LEVELZERO=0 lets it say it was skipped, and pass. No
//! other error is skipped: a driver that is there and did not answer, or
//! weights the LSTM refuses, fail the test with or without the variable.

#![cfg(feature = "levelzero")]

use turbo::cpu::lstm as cpu;
use turbo::device::Device;
use turbo::device::lstm::{Lstm, Weights, Work};

fn values(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// What a test does where `why` says levelzero device 0 cannot run the
/// LSTM: it fails with `why`, unless TURBO_TEST_REQUIRE_LEVELZERO=0 lets
/// it skip, which it says with `why`.
fn skip_or_fail(why: &str) {
    assert!(
        turbo_pins::device_skip_allowed("levelzero"),
        "no LSTM on levelzero device 0 ({why}); TURBO_TEST_REQUIRE_LEVELZERO=0 lets the test skip"
    );
    println!("skipped: no LSTM on levelzero device 0 ({why})");
}

/// The status and the reason of a levelzero device's embed cell at MODEL.
fn device_capability(ordinal: u32) -> (u32, String) {
    let mut status = 0u32;
    let mut dtype = 0u32;
    let mut options = 0u32;
    let mut reason = [0 as std::ffi::c_char; 512];
    let mut err: turbo::turbo_error = unsafe { std::mem::zeroed() };
    let cap = turbo::levelzero::BACKEND.capability;
    let rc = unsafe {
        cap(
            ordinal,
            turbo::TURBO_TASK_EMBED,
            turbo::TURBO_PRECISION_MODEL,
            &mut status,
            &mut dtype,
            &mut options,
            reason.as_mut_ptr(),
            reason.len() as u32,
            &mut err,
        )
    };
    assert_eq!(rc, 0, "capability({ordinal}) failed with {rc}");
    let text = unsafe { std::ffi::CStr::from_ptr(reason.as_ptr()) }.to_string_lossy().into_owned();
    (status, text)
}

/// The LSTM on levelzero device 0, or None after saying the test is
/// skipped. Only a device that is not listed (DEVICE_NOT_FOUND) or one
/// without 2D block reads, which cannot build the encoder's module
/// (UNSUPPORTED, with that reason), is skipped, and only under
/// TURBO_TEST_REQUIRE_LEVELZERO=0; every other error, an UNSUPPORTED for
/// any other reason included, fails the test.
fn on_device(input: usize, hidden: usize, dirs: &[Weights<'_>]) -> Option<Lstm> {
    match Lstm::new(Device::LevelZero(0), input, hidden, dirs) {
        Ok(l) => Some(l),
        Err(e)
            if e.code == turbo::status::DEVICE_NOT_FOUND
                || (e.code == turbo::status::UNSUPPORTED && e.message.contains(turbo::levelzero::NO_BLOCK_READS)) =>
        {
            skip_or_fail(&e.message);
            None
        }
        Err(e) => panic!("no LSTM on levelzero device 0: {e}"),
    }
}

/// An error that is not a missing device fails the test: weights one
/// value short are refused before the device is looked up, on a host with
/// a device and on one without.
#[test]
#[should_panic(expected = "no LSTM on levelzero device 0: ")]
fn refused_weights_fail_the_test() {
    let (input, hidden) = (3, 2);
    let g = 4 * hidden;
    let (w, u, b) = (vec![0.1; g * input - 1], vec![0.1; g * hidden], vec![0.1; g]);
    let dirs = [Weights { w: &w, u: &u, b: &b, reverse: false }];
    on_device(input, hidden, &dirs);
}

/// The same under TURBO_TEST_REQUIRE_LEVELZERO=0, which lets a missing
/// device skip and nothing else.
#[test]
fn refused_weights_fail_the_test_under_the_opt_out() {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "refused_weights_fail_the_test", "--nocapture"])
        .env("TURBO_TEST_REQUIRE_LEVELZERO", "0")
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{text}");
    assert!(text.contains("1 passed") && !text.contains("skipped:"), "{text}");
}

/// A listed device without 2D block reads cannot build the encoder's
/// module, so the LSTM is refused as UNSUPPORTED with that reason, as the
/// device's capability cells say, and not as a driver fault with an empty
/// build log (#4804). The cells of a device that builds the module do not
/// give that reason; one that is not listed follows `on_device`.
#[test]
fn a_device_without_block_reads_refuses_the_lstm_with_the_reason() {
    let (input, hidden) = (3, 2);
    let g = 4 * hidden;
    let (w, u, b) = (vec![0.1; g * input], vec![0.1; g * hidden], vec![0.1; g]);
    let dirs = [Weights { w: &w, u: &u, b: &b, reverse: false }];
    match Lstm::new(Device::LevelZero(0), input, hidden, &dirs) {
        Ok(_) => {
            let (status, reason) = device_capability(0);
            assert!(
                status != turbo::backend::TURBO_CAP_UNSUPPORTED || !reason.contains(turbo::levelzero::NO_BLOCK_READS),
                "LSTM succeeded while capability reported no 2D block reads: {reason}"
            );
        }
        Err(e) if e.code == turbo::status::DEVICE_NOT_FOUND => skip_or_fail(&e.message),
        Err(e) if e.code == turbo::status::UNSUPPORTED => {
            let (status, reason) = device_capability(0);
            assert_eq!(status, turbo::backend::TURBO_CAP_UNSUPPORTED, "{e}");
            assert_eq!(e.message, reason, "{e}");
            assert!(e.message.contains(turbo::levelzero::NO_BLOCK_READS), "{e}");
        }
        Err(e) => panic!("no LSTM on levelzero device 0: {e}"),
    }
}

#[test]
fn a_run_failed_partway_leaves_the_workspace_and_memory_whole() {
    let (input, hidden) = (30, 24);
    let g = 4 * hidden;
    let mut seed = 77;
    let (w0, u0, b0) =
        (values(&mut seed, g * input, 0.4), values(&mut seed, g * hidden, 0.4), values(&mut seed, g, 0.5));
    let (w1, u1, b1) =
        (values(&mut seed, g * input, 0.4), values(&mut seed, g * hidden, 0.4), values(&mut seed, g, 0.5));
    let dirs = [Weights { w: &w0, u: &u0, b: &b0, reverse: false }, Weights { w: &w1, u: &u1, b: &b1, reverse: true }];
    let before = turbo::levelzero::live_allocations();
    let Some(lstm) = on_device(input, hidden, &dirs) else {
        return;
    };
    let lengths = [40, 33, 12, 1];
    let rows: usize = lengths.iter().sum();
    let x = values(&mut seed, rows * input, 1.0);
    let mut want = vec![0.0; rows * 2 * hidden];
    cpu::Lstm::new(input, hidden, &dirs).unwrap().run(&x, &lengths, &mut want, &mut cpu::Work::default()).unwrap();
    let mut w = Work::default();
    for fail_at in [1, 2, 20, 40] {
        turbo::levelzero::fail_lstm_append(Some(fail_at));
        let mut out = vec![0.0; want.len()];
        let e = lstm.run(&x, &lengths, &mut out, &mut w).expect_err("an injected failure");
        assert_eq!(e.code, turbo::status::RUNTIME, "{}", e.message);
        turbo::levelzero::fail_lstm_append(None);
        // The same workspace again, and a table made after the failure.
        lstm.run(&x, &lengths, &mut out, &mut w).unwrap();
        let worst = out.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(worst <= 1e-5, "after a failure at append {fail_at}: {worst}");
        let table = lstm.table(&values(&mut seed, 5 * 8 * hidden, 1.0)).unwrap();
        lstm.run_gathered(&table, &vec![3; rows], &lengths, &mut out, &mut w).unwrap();
    }
    drop((lstm, w));
    assert_eq!(turbo::levelzero::live_allocations(), before, "every LSTM allocation is freed");
}
