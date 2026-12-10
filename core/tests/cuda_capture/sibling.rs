use std::time::Duration;

use serde_json::json;

use super::*;

struct MemoryTuningCache;

impl MemoryTuningCache {
    fn pin() -> Self {
        turbo::tuning::use_cache_dir(Some(None));
        Self
    }
}

impl Drop for MemoryTuningCache {
    fn drop(&mut self) {
        turbo::tuning::use_cache_dir(None);
    }
}

fn three_layer_fixture() -> Fixture {
    let mut m = model_manifest();
    m["architecture"]["layers"] = json!(3);
    let mut f = Fixture::new("cuda-capture-cuts", m);
    f.weights("weights/model.safetensors", &common::bert_weights(3, 8, 16, 0, 1.0));
    f
}

/// Eviction must wait even when there is no subsequent bin capture to
/// acquire the same lock and hide an unguarded graph destruction.
#[test]
fn cut_graph_eviction_waits_out_capture() {
    unsafe extern "C" {
        fn turbo_cuda_cut_eviction_check(ordinal: i32) -> i32;
    }

    let _t = turn();
    let Some(device) = cuda_device("cut_graph_eviction_waits_out_capture") else { return };
    let ordinal = Rt::new().info(device).ordinal;
    assert_waits_out_capture(ordinal, "cut graph eviction", move || {
        let rc = unsafe { turbo_cuda_cut_eviction_check(ordinal as i32) };
        assert_eq!(rc, 0, "cut graph depth change on cuda:{ordinal}");
    });
}

/// Owned device, pinned, and shared buffer releases, model release,
/// quantized-run scratch teardown, and the quantize and warmed GEMM-check
/// test helpers wait out an active capture under `capture_lock`, while host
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
        use turbo::cuda::{Epilogue, Tile};
        // Warm cuBLAS initialization (~170 ms cold vs <1 ms warm) so the
        // timed call reaches cublasDestroy inside the 25 ms capture window.
        turbo::cuda::gemm_check(ordinal, 16, 64, 64, Epilogue::Plain, false, false, Tile::T64x64, 1, 1).unwrap();
        assert_waits_out_capture(ordinal, "the GEMM check's teardown", || {
            turbo::cuda::gemm_check(ordinal, 16, 64, 64, Epilogue::Plain, false, false, Tile::T64x64, 1, 1).unwrap();
        });
    }
}

/// Autotuner `Events::~Events` waits on `capture_lock()` before `tune()`
/// returns and records `tune_ms`, rather than destroying its timing events
/// unlocked (~10 ms) and blocking only at the subsequent `capture_bins`.
#[test]
fn tuner_event_teardown_waits_out_capture() {
    let _t = turn();
    let test = "tuner_event_teardown_waits_out_capture";
    let Some(_) = cuda_device(test) else { return };
    let _graphs = GraphCaptureMode::pin();
    let _cache = MemoryTuningCache::pin();
    let (_f, g) = small_model("cuda-tune-capture");
    let ordinal = rt_ordinal(&g) as u32;
    let m_raw = g.m as usize;

    let mut desc = session_desc(1, 16, TURBO_PRECISION_FASTEST);
    desc.tuning = TURBO_AUTOTUNE_RETUNE;
    desc.tuning_budget_ms = 10;
    drop(Session::create(g.m, Some(&desc)).unwrap());

    let mut measured = false;
    for _ in 0..3 {
        let ready = Barrier::new(2);
        let capturing = AtomicBool::new(false);
        let info = std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                ready.wait();
                let s = Session::create(m_raw as *mut turbo_model, Some(&desc)).unwrap();
                assert!(
                    !capturing.load(Ordering::Acquire),
                    "tuned session creation finished while capture_lock was held"
                );
                s.info()
            });
            during_capture(ordinal, || {
                capturing.store(true, Ordering::Release);
                ready.wait();
                std::thread::sleep(Duration::from_millis(120));
                capturing.store(false, Ordering::Release);
            });
            worker.join().unwrap()
        });
        if info.tuned == TURBO_TUNED_MEASURED {
            assert!(
                info.tune_ms >= 80,
                "Events::~Events returned before the 120 ms capture ended (tune_ms = {} ms)",
                info.tune_ms
            );
            measured = true;
            break;
        }
    }
    assert!(measured, "the device stayed busy across three RETUNE attempts");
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
