//! CUDA graph capture beside concurrent buffer and model work: sessions
//! capturing their graphs while other threads grow and drop LSTM buffers,
//! release sessions, contexts, buffers, or models, evict cut graphs, or
//! tear down quantize and GEMM-check scratch.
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

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};

use common::*;
use cuda_support::*;
use serde_json::json;
use turbo::device::Device;
use turbo::device::lstm::{Lstm, Table, Weights, Work};
use turbo::*;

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

fn three_layer_fixture() -> Fixture {
    let mut m = model_manifest();
    m["architecture"]["layers"] = json!(3);
    let mut f = Fixture::new("cuda-capture-cuts", m);
    f.weights("weights/model.safetensors", &common::bert_weights(3, 8, 16, 0, 1.0));
    f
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

/// Owned device, pinned, and shared buffer releases, model release,
/// quantized-run scratch teardown, and the quantize and GEMM-check test
/// helpers wait out an active capture under `capture_lock`, while host
/// and imported buffer releases and warm unquantized runs do not block.
#[test]
fn sibling_teardowns_wait_out_capture_while_host_and_warm_paths_do_not() {
    let _t = turn();
    let test = "sibling_teardowns_wait_out_capture_while_host_and_warm_paths_do_not";
    let Some(device) = cuda_device(test) else { return };
    let _graphs = GraphCaptureMode::pin();
    let l = on_cuda(&tiny_bundle());
    let ordinal = rt_ordinal(&l) as u32;
    let dim = l.info().dim as usize;
    let warm = Session::create(l.m, None).unwrap();
    warm.embed(&TEXTS[..1], None).unwrap();
    let warm_raw = warm.0 as usize;

    let rt = Rt::new();
    let ctx = context(&rt, device);
    let backing = ctx.alloc(TURBO_PLACE_DEVICE, 64).unwrap();
    let imported = ctx.import(TURBO_PLACE_DEVICE, 64, backing.export(TURBO_HANDLE_CUDA_PTR).unwrap()).unwrap();
    let host_buf = ctx.alloc(TURBO_PLACE_HOST, 64).unwrap();
    let (imp_raw, host_raw) =
        (std::mem::ManuallyDrop::new(imported).0 as usize, std::mem::ManuallyDrop::new(host_buf).0 as usize);

    // Joined inside during_capture: taking capture_lock on host-only or
    // unowned buffer release, or on a warm unquantized run, would deadlock.
    during_capture(ordinal, || {
        std::thread::scope(|scope| {
            scope
                .spawn(move || unsafe {
                    turbo_buffer_release(imp_raw as *mut turbo_buffer);
                    turbo_buffer_release(host_raw as *mut turbo_buffer);
                    let warm_ref = std::mem::ManuallyDrop::new(Session(warm_raw as *mut turbo_session));
                    warm_ref.embed(&TEXTS[..1], None).unwrap();
                })
                .join()
                .unwrap();
        });
    });

    for (place, label) in [
        (TURBO_PLACE_DEVICE, "a device buffer's release"),
        (TURBO_PLACE_PINNED, "a pinned buffer's release"),
        (TURBO_PLACE_SHARED, "a shared buffer's release"),
    ] {
        let raw = std::mem::ManuallyDrop::new(ctx.alloc(place, 64).unwrap()).0 as usize;
        assert_waits_out_capture(ordinal, label, move || unsafe { turbo_buffer_release(raw as *mut turbo_buffer) });
    }

    // A model with stored and narrowed F16 weights on the device, its
    // context kept alive past release so only release_model runs inside.
    let m_loaded = on_cuda(&tiny_bundle());
    drop(Session::create(m_loaded.m, Some(&session_desc(0, 0, TURBO_PRECISION_FASTEST))).unwrap());
    let (m_rt, m_ctx, m_raw) = m_loaded.into_raw();
    let m_addr = m_raw as usize;
    assert_waits_out_capture(ordinal, "a model's release", move || unsafe {
        turbo_model_release(m_addr as *mut turbo_model)
    });
    unsafe {
        turbo_context_release(m_ctx);
        turbo_runtime_release(m_rt);
    }

    let ranges = vec![-1.0f32; dim].into_iter().chain(vec![1.0f32; dim]).collect::<Vec<_>>();
    assert_waits_out_capture(ordinal, "a quantized run's buffer teardown", move || {
        let warm_ref = std::mem::ManuallyDrop::new(Session(warm_raw as *mut turbo_session));
        let o = opts(|o| {
            o.quantization = TURBO_QUANTIZE_INT8;
            o.int8_ranges = ranges.as_ptr();
        });
        warm_ref.write_text(&TEXTS[..1], Some(&o)).unwrap();
        drop(warm_ref.run().unwrap());
    });

    let q_ranges = vec![-1.0f32; dim].into_iter().chain(vec![1.0f32; dim]).collect::<Vec<_>>();
    assert_waits_out_capture(ordinal, "the quantize helper's teardown", move || {
        let x = vec![0.25f32; dim];
        let mut codes = vec![0u8; dim];
        turbo::cuda::quantize(ordinal, TURBO_QUANTIZE_INT8, &x, &q_ranges, 1, dim as i32, &mut codes).unwrap();
    });

    if turbo::cuda::has_cublas() {
        assert_waits_out_capture(ordinal, "the GEMM check's teardown", || {
            use turbo::cuda::{Epilogue, Tile};
            turbo::cuda::gemm_check(ordinal, 16, 64, 64, Epilogue::Plain, false, false, Tile::T64x64, 1, 1).unwrap();
        });
    }
}

/// Sessions opened in pinned graph-capture mode while sibling threads
/// allocate and release device and pinned buffers, load and release models,
/// and alternate single-layer cut depths (`capture_cut`'s `drop_graphs`
/// under `Context::lock -> capture_lock()`).
#[test]
fn sessions_open_while_sibling_teardowns_and_cut_graphs_run() {
    let _t = turn();
    let test = "sessions_open_while_sibling_teardowns_and_cut_graphs_run";
    let Some(device) = cuda_device(test) else { return };
    let _graphs = GraphCaptureMode::pin();
    let dir = tiny_bundle();
    let l = on_cuda(&dir);
    let m = l.m as usize;
    let rt = Rt::new();
    let ctx = context(&rt, device);
    let ctx_raw = ctx.0 as usize;

    let cuts = three_layer_fixture();
    let cut_loaded = cuts.load_on(cuda).unwrap();
    let mut cut_desc = session_desc(0, 0, TURBO_PRECISION_EXACT);
    cut_desc.max_ranges = 8;
    let cut_sess = Session::create(cut_loaded.m, Some(&cut_desc)).unwrap();
    let cut_raw = cut_sess.0 as usize;
    let cut_rows = awkward_rows(&cuts.dir);
    let cut_span = [range(0, 0, 2)];

    let started = Barrier::new(4);
    let done = AtomicBool::new(false);
    let buffer_round = || {
        let work_ctx = Ctx(ctx_raw as *mut turbo_context, false);
        let _dev = work_ctx.alloc(TURBO_PLACE_DEVICE, 256).map_err(|e| format!("device alloc: {e:?}"))?;
        let _pin = work_ctx.alloc(TURBO_PLACE_PINNED, 256).map_err(|e| format!("pinned alloc: {e:?}"))?;
        Ok(())
    };
    let model_round = || {
        let mut mdl = std::ptr::null_mut();
        let mut err = new_error();
        let rc =
            unsafe { turbo_model_load(ctx_raw as *mut turbo_context, text(dir.to_str().unwrap()), &mut mdl, &mut err) };
        if rc != 0 {
            return Err(format!("model load: {:?}", failure(rc, &err)));
        }
        unsafe { turbo_model_release(mdl) };
        Ok(())
    };
    let mut toggle = false;
    let cut_round = || {
        let cut_ref = std::mem::ManuallyDrop::new(Session(cut_raw as *mut turbo_session));
        toggle = !toggle;
        let taps = if toggle { 2 } else { 3 };
        let o = opts(|o| {
            o.layers = taps;
            o.layer_alone = 1;
        });
        cut_ref.write_ranges(&cut_rows.batch(), &cut_span, Some(&o)).map_err(|e| format!("cut write: {e:?}"))?;
        cut_ref.run().map_err(|e| format!("cut run: {e:?}"))?;
        Ok(())
    };
    let (opened, counts) = std::thread::scope(|scope| {
        let workers = [
            scope.spawn(|| rounds_until(&started, &done, buffer_round)),
            scope.spawn(|| rounds_until(&started, &done, model_round)),
            scope.spawn(|| rounds_until(&started, &done, cut_round)),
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
        let counts = workers
            .into_iter()
            .map(|w| w.join().unwrap_or_else(|_| Err("a worker thread panicked".to_string())))
            .collect::<Result<Vec<_>, _>>();
        (opened, counts)
    });
    assert!(opened.is_ok(), "{}", opened.err().unwrap());
    let rounds = counts.unwrap_or_else(|e| panic!("{e}"));
    assert!(rounds.iter().all(|&r| r >= 1), "every sibling worker ran a round: {rounds:?}");
    println!(
        "{test}: {} buffer, {} model, and {} cut-graph rounds beside 300 graph-captured sessions",
        rounds[0], rounds[1], rounds[2]
    );
}
