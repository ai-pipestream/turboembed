//! CUDA graph capture beside concurrent buffer work: sessions capturing
//! their graphs while another thread's LSTM runs grow and drop buffers,
//! or while another thread releases sessions and contexts.
//!
//! Built with the `cuda` feature only. A test that needs a device fails
//! when the backend lists none; nothing is run on anything else in its
//! place. TURBO_TEST_REQUIRE_CUDA=0 lets it say it was skipped, and pass.
//! docs/cuda.md says how to run them; tests/cuda_support/ holds what the
//! files share.

#![cfg(feature = "cuda")]

mod common;
#[path = "cuda_support/mod.rs"]
mod cuda_support;

use std::ffi::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use common::*;
use cuda_support::*;
use turbo::device::Device;
use turbo::device::lstm::{Lstm, Table, Weights, Work};
use turbo::*;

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
struct GraphCaptureMode;

impl GraphCaptureMode {
    fn pin() -> Self {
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
fn during_capture<F: FnOnce()>(ordinal: u32, f: F) {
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
fn assert_waits_out_capture(ordinal: u32, label: &str, op: impl FnOnce() + Send) {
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

/// Checks every repeated operation, so work before the final repetition
/// cannot escape the capture-window assertion.
fn assert_repeatedly_waits_out_capture(ordinal: u32, label: &str, mut op: impl FnMut() + Send) {
    let capturing = AtomicBool::new(false);
    let ready = Barrier::new(2);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            ready.wait();
            for _ in 0..128 {
                op();
                assert!(!capturing.load(Ordering::Acquire), "{label} finished while a graph capture held capture_lock");
            }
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

fn make_lstm(ordinal: u32) -> (Lstm, Table) {
    let (input, hidden) = (32usize, 32usize);
    let g = 4 * hidden;
    let w = vec![0.01f32; g * input];
    let u = vec![0.01f32; g * hidden];
    let b = vec![0.0f32; g];
    let dirs = [Weights { w: &w, u: &u, b: &b, reverse: false }, Weights { w: &w, u: &u, b: &b, reverse: true }];
    let lstm = Lstm::new(Device::Cuda(ordinal), input, hidden, &dirs)
        .unwrap_or_else(|e| panic!("LSTM on cuda:{ordinal}: {e:?}"));
    let table_vals = vec![0.02f32; 4 * lstm.projected_width()];
    let table = lstm.table(&table_vals).unwrap_or_else(|e| panic!("LSTM table on cuda:{ordinal}: {e:?}"));
    (lstm, table)
}

/// Warm LSTM runs (dense and gathered) allocate nothing and complete while
/// another thread holds `capture_lock` mid-capture; first-use stream
/// creation, dense buffer growth, gathered index buffer growth, and
/// workspace teardown each block on `capture_lock` until capture ends.
#[test]
fn lstm_allocations_and_frees_wait_out_capture_while_warm_runs_do_not() {
    let _t = turn();
    let test = "lstm_allocations_and_frees_wait_out_capture_while_warm_runs_do_not";
    let Some(_) = cuda_device(test) else { return };
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    let (lstm, table) = make_lstm(ordinal);
    let (input, width) = (lstm.input(), lstm.width());

    let small = vec![0.5f32; input];
    let mut warm_dense = Work::default();
    let mut small_out = vec![0.0f32; width];
    lstm.run(&small, &[1], &mut small_out, &mut warm_dense).unwrap();

    let mut warm_gathered = Work::default();
    lstm.run_gathered(&table, &[0], &[1], &mut small_out, &mut warm_gathered).unwrap();

    // Joined inside during_capture while the outer thread holds capture_lock:
    // any lock acquisition on a warm fit would deadlock here.
    during_capture(ordinal, || {
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let mut out = vec![0.0f32; width];
                    lstm.run(&small, &[1], &mut out, &mut warm_dense).unwrap();
                    lstm.run_gathered(&table, &[0], &[1], &mut out, &mut warm_gathered).unwrap();
                })
                .join()
                .unwrap();
        });
    });

    // 1. First-use workspace stream creation and initial buffer fits
    // (fresh outlives the closure so turbo_cuda_lstm_work_free is not what blocks).
    let mut fresh = Work::default();
    assert_waits_out_capture(ordinal, "first-use LSTM workspace creation", || {
        let mut out = vec![0.0f32; width];
        lstm.run(&small, &[1], &mut out, &mut fresh).unwrap();
    });

    let big_lengths = [4usize; 512];
    let big_rows: usize = big_lengths.iter().sum();
    let big = vec![0.5f32; big_rows * input];

    // 2. Growing dense run buffers from 1 row to big_rows.
    assert_waits_out_capture(ordinal, "dense LSTM buffer growth", || {
        let mut out = vec![0.0f32; big_rows * width];
        lstm.run(&big, &big_lengths, &mut out, &mut warm_dense).unwrap();
    });

    // 3. Growing w->index alone: warm_dense already sized out, len, start,
    // state, cell, and bad for big_rows, while w->index is still empty.
    let big_index = vec![0usize; big_rows];
    assert_waits_out_capture(ordinal, "gathered LSTM index buffer growth", || {
        let mut out = vec![0.0f32; big_rows * width];
        lstm.run_gathered(&table, &big_index, &big_lengths, &mut out, &mut warm_dense).unwrap();
    });

    // 4. Growing w->x and w->proj alone: size warm_gathered's shared buffers
    // to big_rows via run_gathered first, while w->x and w->proj stay empty.
    {
        let mut out = vec![0.0f32; big_rows * width];
        lstm.run_gathered(&table, &big_index, &big_lengths, &mut out, &mut warm_gathered).unwrap();
    }
    assert_waits_out_capture(ordinal, "dense LSTM x/proj buffer growth", || {
        let mut out = vec![0.0f32; big_rows * width];
        lstm.run(&big, &big_lengths, &mut out, &mut warm_gathered).unwrap();
    });

    // 5. Workspace drop (turbo_cuda_lstm_work_free: stream destroy + frees).
    assert_waits_out_capture(ordinal, "LSTM workspace free", move || {
        drop(warm_dense);
    });
}

/// Sessions opened in pinned graph-capture mode while four threads allocate,
/// grow (dense and gathered), and drop LSTM workspaces concurrently.
#[test]
fn sessions_open_while_an_lstm_grows_its_buffers() {
    let _t = turn();
    let test = "sessions_open_while_an_lstm_grows_its_buffers";
    let Some(_) = cuda_device(test) else { return };
    let _graphs = GraphCaptureMode::pin();
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    let (lstm, table) = make_lstm(ordinal);
    let (input, width) = (lstm.input(), lstm.width());
    let m = l.m as usize;
    let started = Barrier::new(5);
    let done = AtomicBool::new(false);
    let (opened, grown) = std::thread::scope(|scope| {
        let growers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let small = vec![0.5f32; input];
                    let big_lengths = [4usize; 1024];
                    let big_rows: usize = big_lengths.iter().sum();
                    let big = vec![0.5f32; big_rows * input];
                    let big_index = vec![0usize; big_rows];
                    let mut runs = 0usize;
                    loop {
                        let mut work = Work::default();
                        let mut out = vec![0.0f32; width];
                        lstm.run(&small, &[1], &mut out, &mut work)
                            .map_err(|e| format!("small LSTM run: {}", e.message))?;
                        let mut out = vec![0.0f32; big_rows * width];
                        lstm.run(&big, &big_lengths, &mut out, &mut work)
                            .map_err(|e| format!("growing dense LSTM run: {}", e.message))?;
                        lstm.run_gathered(&table, &big_index, &big_lengths, &mut out, &mut work)
                            .map_err(|e| format!("growing gathered LSTM run: {}", e.message))?;
                        drop(work);
                        runs += 1;
                        if runs == 1 {
                            started.wait();
                        }
                        if done.load(Ordering::Relaxed) {
                            break;
                        }
                    }
                    Ok::<usize, String>(runs)
                })
            })
            .collect();
        started.wait();
        let mut opened = Ok(());
        for i in 0..1000 {
            if let Err(e) = Session::create(m as *mut turbo_model, None) {
                opened = Err(format!("session {i}: {e:?}"));
                break;
            }
        }
        done.store(true, Ordering::Relaxed);
        let grown = growers
            .into_iter()
            .map(|g| g.join().unwrap_or_else(|_| Err("an LSTM thread panicked".to_string())))
            .collect::<Result<Vec<_>, _>>()
            .map(|rounds| rounds.iter().sum::<usize>());
        (opened, grown)
    });
    assert!(opened.is_ok(), "{}", opened.err().unwrap());
    let runs = grown.unwrap_or_else(|e| panic!("{e}"));
    assert!(runs >= 4, "expected positive grower rounds, got {runs}");
    println!("{test}: {runs} growing LSTM rounds beside 1000 graph-captured sessions");
}

/// A session's release and a context's release each wait out a capture
/// another thread holds under `capture_lock`: the event's and stream's
/// destruction, the graphs' and the device and page-locked frees are in
/// the lock, where only the cuBLAS handle's release was. A build with
/// cuBLAS already waited at that handle, so the context half witnesses
/// the change only in a build without it; the session half does in both.
#[test]
fn session_and_context_releases_wait_out_capture() {
    let _t = turn();
    let test = "session_and_context_releases_wait_out_capture";
    let Some(device) = cuda_device(test) else { return };
    let _graphs = GraphCaptureMode::pin();
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;

    // A session with its graphs captured and a write behind it: its
    // release has the write's event, the graphs, and device and
    // page-locked memory to give back.
    let s = Session::create(l.m, None).unwrap();
    s.embed(&TEXTS, None).unwrap();
    let s = std::mem::ManuallyDrop::new(s).0 as usize;
    assert_waits_out_capture(ordinal, "a session's release", move || unsafe {
        turbo_session_release(s as *mut turbo_session)
    });

    // A context nothing else holds, so its release reaches the backend.
    let rt = Rt::new();
    let c = std::mem::ManuallyDrop::new(context(&rt, device)).0 as usize;
    assert_waits_out_capture(ordinal, "a context's release", move || unsafe {
        turbo_context_release(c as *mut turbo_context)
    });
}

/// An owned device buffer is freed under the same lock, never inside
/// another thread's capture.
#[test]
fn buffer_release_waits_out_capture() {
    let _t = turn();
    let test = "buffer_release_waits_out_capture";
    let Some(_) = cuda_device(test) else { return };
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    let buffer = Ctx(l.ctx, false).alloc(TURBO_PLACE_DEVICE, 32).unwrap();
    let buffer = std::mem::ManuallyDrop::new(buffer).0 as usize;
    assert_waits_out_capture(ordinal, "a device buffer's release", move || unsafe {
        turbo_buffer_release(buffer as *mut turbo_buffer)
    });
}

/// Model tensors are freed under the same lock, never inside another
/// thread's capture.
#[test]
fn model_release_waits_out_capture() {
    let _t = turn();
    let test = "model_release_waits_out_capture";
    let Some(_) = cuda_device(test) else { return };
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    let (rt, ctx, model) = l.into_raw();
    let model = model as usize;
    assert_waits_out_capture(ordinal, "a model's release", move || unsafe {
        turbo_model_release(model as *mut turbo_model)
    });
    unsafe {
        turbo_context_release(ctx);
        turbo_runtime_release(rt);
    }
}

/// The exported quantize check synchronizes and frees its temporaries under
/// the same lock, never inside another thread's capture.
#[test]
fn quantize_waits_out_capture() {
    let _t = turn();
    let test = "quantize_waits_out_capture";
    let Some(_) = cuda_device(test) else { return };
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    let x = vec![0.5f32; 32];
    let ranges: Vec<f32> = (0..32).map(|_| -1.0).chain((0..32).map(|_| 1.0)).collect();
    let mut out = vec![0u8; 32];
    turbo::cuda::quantize(ordinal, TURBO_QUANTIZE_INT8, &x, &ranges, 1, 32, &mut out).unwrap();
    assert_repeatedly_waits_out_capture(ordinal, "device quantization", move || {
        turbo::cuda::quantize(ordinal, TURBO_QUANTIZE_INT8, &x, &ranges, 1, 32, &mut out).unwrap();
    });
}

/// Rounds of `round` until `done`, counted. The first round's end is
/// reported at `started` whether it failed or not, so the thread waiting
/// there never waits on a round that will not come.
fn rounds_until(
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

/// Sessions opened in pinned graph-capture mode while two threads open,
/// run and release sessions of their own and a third makes and releases
/// contexts: a release under `capture_lock` neither fails a capture nor
/// deadlocks against the context's lock the captures are taken under.
#[test]
fn sessions_open_while_sessions_and_contexts_are_released() {
    let _t = turn();
    let test = "sessions_open_while_sessions_and_contexts_are_released";
    let Some(device) = cuda_device(test) else { return };
    let _graphs = GraphCaptureMode::pin();
    let l = on_cuda(&tiny_bundle());
    let m = l.m as usize;
    let rt = Rt::new();
    let rt_raw = rt.0 as usize;
    let started = Barrier::new(4);
    let done = AtomicBool::new(false);
    let session_round = || {
        let s = Session::create(m as *mut turbo_model, None).map_err(|e| format!("a session to release: {e:?}"))?;
        s.embed(&TEXTS[..1], None).map_err(|e| format!("a run before the release: {e:?}"))?;
        Ok(())
    };
    let context_round = || {
        let mut c = std::ptr::null_mut();
        let mut err = new_error();
        match unsafe { turbo_context_create(rt_raw as *mut turbo_runtime, device, &mut c, &mut err) } {
            0 => {
                unsafe { turbo_context_release(c) };
                Ok(())
            }
            rc => Err(format!("a context to release: {:?}", failure(rc, &err))),
        }
    };
    let (opened, released) = std::thread::scope(|scope| {
        let releasing = [
            scope.spawn(|| rounds_until(&started, &done, session_round)),
            scope.spawn(|| rounds_until(&started, &done, session_round)),
            scope.spawn(|| rounds_until(&started, &done, context_round)),
        ];
        started.wait();
        let mut opened = Ok(());
        for i in 0..300 {
            if let Err(e) = Session::create(m as *mut turbo_model, None) {
                opened = Err(format!("session {i}: {e:?}"));
                break;
            }
        }
        done.store(true, Ordering::Relaxed);
        let released = releasing
            .into_iter()
            .map(|r| r.join().unwrap_or_else(|_| Err("a releasing thread panicked".to_string())))
            .collect::<Result<Vec<_>, _>>();
        (opened, released)
    });
    assert!(opened.is_ok(), "{}", opened.err().unwrap());
    let rounds = released.unwrap_or_else(|e| panic!("{e}"));
    assert!(rounds.iter().all(|&r| r >= 1), "every releasing thread ran a round: {rounds:?}");
    println!(
        "{test}: {} session and {} context releases beside 300 graph-captured sessions",
        rounds[0] + rounds[1],
        rounds[2]
    );
}
