//! DeBERTa-v2 at `TURBO_PRECISION_FASTEST` on CUDA: F16 linear weights and F16
//! tensor-core GEMMs with F32 sums, F32 softmax, F32 LayerNorm and F32
//! relative-position terms, held against the CPU F32 encoder across head
//! widths, tiled and general attention, stored weight dtypes, token ranges,
//! and F16 linear-weight overflow fallback.

#![cfg(feature = "cuda")]

mod common;
#[path = "cuda_support/mod.rs"]
mod cuda_support;
#[path = "common/deberta.rs"]
mod deberta_common;

use std::path::PathBuf;
use std::ptr;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use common::*;
use deberta_common::{HEADS_32, HEADS_128, SMALL, STEEP_300, Shape, TINY, fixture, half_fixture, overflow_fixture};
use turbo::*;

/// Lowest cosine similarity allowed between CUDA FASTEST (F16) and CPU F32.
const MIN_COSINE: f32 = 0.999;
/// Largest element difference allowed on normalized / small-scale DeBERTa runs.
const MAX_DIFF: f32 = 1.5e-2;
/// Largest element difference and lowest cosine allowed between FASTEST and
/// MODEL token rows of a real checkpoint: the bounds the GLiNER real-device
/// tests hold the same rows to (analysis/gliner/tests/real_device.rs).
const REAL_MAX_DIFF: f32 = 2.5e-2;
const REAL_MIN_COSINE: f32 = 0.99999;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn turn() -> MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner())
}

fn required() -> bool {
    std::env::var("TURBO_TEST_REQUIRE_CUDA").is_ok_and(|v| !v.is_empty() && v != "0")
}

fn device(test: &str) -> Option<u32> {
    match std::env::var("TURBO_TEST_DEVICE").as_deref() {
        Ok("cuda") => {}
        Ok(d) => panic!("{test}: TURBO_TEST_DEVICE={d}: this test runs on cuda alone"),
        Err(_) => {
            assert!(!required(), "{test}: TURBO_TEST_REQUIRE_CUDA=1 and TURBO_TEST_DEVICE is not cuda");
            println!("{test}: skipped: TURBO_TEST_DEVICE is not set");
            return None;
        }
    }
    let mut rt = ptr::null_mut();
    assert_eq!(unsafe { turbo_runtime_create(ptr::null(), &mut rt, &mut new_error()) }, 0);
    let d = first_of(rt, "cuda");
    unsafe { turbo_runtime_release(rt) };
    if d.is_none() {
        assert!(
            turbo_pins::device_skip_allowed("cuda"),
            "{test}: the cuda backend lists no device; TURBO_TEST_REQUIRE_CUDA=0 lets the test skip"
        );
        println!("{test}: skipped: the cuda backend lists no device");
    }
    d
}

fn on_gpu(f: &Fixture) -> Loaded {
    f.load_on(|rt| first_of(rt, "cuda").expect("a cuda device")).unwrap_or_else(|e| panic!("{e:?}"))
}

fn ids(row: usize, len: usize) -> Vec<i32> {
    (0..len).map(|p| 1000 + ((row * 7919 + p * 104_729) % 28_000) as i32).collect()
}

fn rows(lens: &[usize], left: &[usize], holes: &[(usize, usize)]) -> Tokens {
    let seq = *lens.iter().max().unwrap();
    let mut t = Tokens::new(&vec![vec![0; seq]; lens.len()], 0);
    t.mask.fill(0);
    for (r, &len) in lens.iter().enumerate() {
        let start = if left.contains(&r) { seq - len } else { 0 };
        for (p, id) in ids(r, len).into_iter().enumerate() {
            t.ids[r * seq + start + p] = id;
            t.mask[r * seq + start + p] = 1;
        }
    }
    for &(r, c) in holes {
        t.mask[r * seq + c] = 0;
    }
    t
}

fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    let mut worst_diff = 0.0_f32;
    let mut lowest_cos = 1.0_f32;
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len());
        let (mut dot, mut nx, mut ny) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&p, &q) in x.iter().zip(y) {
            assert!(p.is_finite() && q.is_finite(), "non-finite output: {p} vs {q}");
            worst_diff = worst_diff.max((p - q).abs());
            dot += f64::from(p) * f64::from(q);
            nx += f64::from(p) * f64::from(p);
            ny += f64::from(q) * f64::from(q);
        }
        if nx > 0.0 && ny > 0.0 {
            lowest_cos = lowest_cos.min((dot / (nx.sqrt() * ny.sqrt())) as f32);
        }
    }
    (worst_diff, lowest_cos)
}

fn check_shape(tag: &str, shape: &Shape, seq_cap: u32, lens: &[usize], left: &[usize], holes: &[(usize, usize)]) {
    let f = fixture(tag, shape);
    let (g, c) = (on_gpu(&f), f.load().unwrap());
    let cs = Session::create(c.m, Some(&session_desc(8, seq_cap, TURBO_PRECISION_EXACT))).unwrap();
    let gs = Session::create(g.m, Some(&session_desc(8, seq_cap, TURBO_PRECISION_FASTEST))).unwrap();
    assert_eq!(gs.info().compute_dtype, TURBO_DTYPE_F16, "{tag}");
    assert_eq!(gs.info().precision, TURBO_PRECISION_FASTEST, "{tag}");

    let t = rows(lens, left, holes);
    let unnorm = turbo_embed_options { pooling: TURBO_POOLING_MEAN, normalize: 0, ..embed_options() };
    cs.write_tokens(&t.batch(), Some(&unnorm)).unwrap();
    gs.write_tokens(&t.batch(), Some(&unnorm)).unwrap();
    let (diff, cos) = compare(&gs.run().unwrap().rows(), &cs.run().unwrap().rows());
    println!("{tag}: rows diff={diff:e} min_cos={cos:.6}");
    assert!(cos >= MIN_COSINE && diff < MAX_DIFF, "{tag}: diff={diff:e} cos={cos}");

    // Token-level range pooling over live columns (what GLiNER, GLiNER2, and GLiREL heads read).
    let seq = *lens.iter().max().unwrap();
    let ranges: Vec<turbo_token_range> = (0..seq)
        .filter(|&i| t.mask[i] != 0)
        .take(12)
        .map(|i| turbo_token_range { row: 0, start: i as u32, end: (i + 1) as u32 })
        .collect();
    let max_ranges = ranges.len() as u32;
    let gr = Session::create(
        g.m,
        Some(&turbo_session_desc { max_ranges, ..session_desc(8, seq_cap, TURBO_PRECISION_FASTEST) }),
    )
    .unwrap();
    let cr = Session::create(
        c.m,
        Some(&turbo_session_desc { max_ranges, ..session_desc(8, seq_cap, TURBO_PRECISION_EXACT) }),
    )
    .unwrap();
    gr.write_ranges(&t.batch(), &ranges, Some(&unnorm)).unwrap();
    cr.write_ranges(&t.batch(), &ranges, Some(&unnorm)).unwrap();
    let (rdiff, rcos) = compare(&gr.run().unwrap().rows(), &cr.run().unwrap().rows());
    println!("{tag}: token ranges diff={rdiff:e} min_cos={rcos:.6}");
    assert!(rcos >= MIN_COSINE && rdiff < MAX_DIFF, "{tag} ranges: diff={rdiff:e} cos={rcos}");
}

/// FASTEST runs across head widths 32, 64 (GLiNER-small shape), and 128,
/// plus steep relative-bucket geometries that take the general attention
/// kernel, with left padding and interior mask holes.
#[test]
fn fastest_matches_cpu_across_shapes_and_attention_paths() {
    let _t = turn();
    let Some(_) = device("fastest_matches_cpu_across_shapes_and_attention_paths") else { return };
    check_shape("cu-deb-f16-tiny", &TINY, 64, &[1, 9, 17, 31], &[1], &[(2, 4)]);
    check_shape("cu-deb-f16-h32", &HEADS_32, 128, &[7, 33, 96], &[2], &[(1, 10)]);
    check_shape("cu-deb-f16-small", &SMALL, 256, &[12, 65, 193], &[1], &[(2, 50)]);
    check_shape("cu-deb-f16-h128", &HEADS_128, 128, &[5, 48, 80], &[], &[(1, 15)]);
    check_shape("cu-deb-f16-steep", &STEEP_300, 512, &[19, 140, 320], &[0], &[(2, 100)]);

    // Explicitly force the general attention kernel at head_dim 64 as well.
    let f = fixture("cu-deb-f16-general", &SMALL);
    let (g, c) = (on_gpu(&f), f.load().unwrap());
    turbo::cuda::use_general_attention(true);
    let gs = Session::create(g.m, Some(&session_desc(4, 128, TURBO_PRECISION_FASTEST)));
    turbo::cuda::use_general_attention(false);
    let gs = gs.unwrap();
    assert_eq!(gs.info().compute_dtype, TURBO_DTYPE_F16);
    let cs = Session::create(c.m, Some(&session_desc(4, 128, TURBO_PRECISION_EXACT))).unwrap();
    let t = rows(&[16, 73, 128], &[1], &[(0, 5)]);
    gs.write_tokens(&t.batch(), None).unwrap();
    cs.write_tokens(&t.batch(), None).unwrap();
    let (diff, cos) = compare(&gs.run().unwrap().rows(), &cs.run().unwrap().rows());
    assert!(cos >= MIN_COSINE && diff < MAX_DIFF, "general F16: diff={diff:e} cos={cos}");
}

/// F16 and BF16 stored DeBERTa-v2 weights run at FASTEST in F16 and match
/// their widened F32 EXACT outputs on the same checkpoint.
#[test]
fn fastest_runs_f16_and_bf16_stored_weights() {
    let _t = turn();
    let Some(_) = device("fastest_runs_f16_and_bf16_stored_weights") else { return };
    for dtype in ["F16", "BF16"] {
        let f = half_fixture(&format!("cu-deb-half-{dtype}"), &TINY, dtype);
        let g = on_gpu(&f);
        let fast = Session::create(g.m, Some(&session_desc(4, 64, TURBO_PRECISION_FASTEST))).unwrap();
        let exact = Session::create(g.m, Some(&session_desc(4, 64, TURBO_PRECISION_EXACT))).unwrap();
        assert_eq!(fast.info().compute_dtype, TURBO_DTYPE_F16, "{dtype}");
        assert_eq!(exact.info().compute_dtype, TURBO_DTYPE_F32, "{dtype}");
        let got = fast.embed(&TEXTS, None).unwrap();
        let want = exact.embed(&TEXTS, None).unwrap();
        let (diff, cos) = compare(&got, &want);
        println!("half {dtype}: diff={diff:e} min_cos={cos:.6}");
        assert!(cos >= MIN_COSINE && diff < MAX_DIFF, "{dtype}: diff={diff:e} cos={cos}");
    }
}

/// When a linear weight overflows finite F16 (> 65504), FASTEST logs a
/// warning and computes in F32, reporting `TURBO_DTYPE_F32`.
#[test]
fn linear_weight_f16_overflow_falls_back_to_f32_with_warning() {
    let _t = turn();
    let Some(_) = device("linear_weight_f16_overflow_falls_back_to_f32_with_warning") else { return };
    let f = overflow_fixture("cu-deb-overflow", &TINY);
    let g = deberta_common::load_logged(&f, |rt| first_of(rt, "cuda").expect("a cuda device"));
    let s = Session::create(g.m, Some(&session_desc(4, 64, TURBO_PRECISION_FASTEST))).unwrap();
    assert_eq!(s.info().compute_dtype, TURBO_DTYPE_F32);
    let logged = deberta_common::LOGGED.lock().unwrap_or_else(|p| p.into_inner()).clone();
    assert!(
        logged.iter().any(|l| l.contains("past F16's range; FASTEST computes it in F32")),
        "expected overflow warning in {logged:?}"
    );
}

fn free_vram() -> usize {
    let (mut free, mut total) = (0usize, 0usize);
    assert_eq!(unsafe { cuda_support::cudaMemGetInfo(&mut free, &mut total) }, 0);
    free
}

fn fmt_ms(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    let at = |q: f64| ms[((q * (n - 1) as f64).round() as usize).min(n - 1)];
    format!("min {:.3} p50 {:.3} mean {:.3} p99 {:.3}", ms[0], at(0.5), ms.iter().sum::<f64>() / n as f64, at(0.99))
}

/// Real DeBERTa-v2 `encoder-bundle/` F16 (`TURBO_PRECISION_FASTEST`) vs F32
/// (`TURBO_PRECISION_MODEL`) GPU memory footprint, token-row parity, and
/// interleaved encoder pass latency across single-row and batched shapes.
/// Ignored by default; run with `TURBO_TEST_BUNDLE=<encoder-bundle>`.
#[test]
#[ignore]
fn real_bundle_f16_vs_f32_parity_memory_and_speed() {
    let _t = turn();
    let Some(_) = device("real_bundle_f16_vs_f32_parity_memory_and_speed") else { return };
    let bundle = turbo_pins::require(PathBuf::from(std::env::var("TURBO_TEST_BUNDLE").expect("TURBO_TEST_BUNDLE")));
    let reps: usize = std::env::var("TURBO_SPEED_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(30);

    let rt = cuda_support::Rt::new();
    let cuda_idx = first_of(rt.0, "cuda").expect("a cuda device");
    let mut ctx = ptr::null_mut();
    assert_eq!(unsafe { turbo_context_create(rt.0, cuda_idx, &mut ctx, &mut new_error()) }, 0);
    let before_load = free_vram();
    let mut m = ptr::null_mut();
    let path_str = bundle.to_str().unwrap();
    assert_eq!(unsafe { turbo_model_load(ctx, text(path_str), &mut m, &mut new_error()) }, 0);
    let after_load = free_vram();
    let s_f32 = Session::create(m, Some(&session_desc(1, 512, TURBO_PRECISION_MODEL))).unwrap();
    let after_f32_sess = free_vram();
    let s_f16 = Session::create(m, Some(&session_desc(1, 512, TURBO_PRECISION_FASTEST))).unwrap();
    let after_f16_sess = free_vram();
    assert_eq!(s_f32.info().compute_dtype, TURBO_DTYPE_F32);
    assert_eq!(s_f16.info().compute_dtype, TURBO_DTYPE_F16);
    println!(
        "memory {}: load_f32_stored_mib={:.2} first_f32_rel_and_sess_mib={:.2} f16_narrowed_and_sess_mib={:.2} choices={}",
        bundle.display(),
        before_load.saturating_sub(after_load) as f64 / (1024.0 * 1024.0),
        after_load.saturating_sub(after_f32_sess) as f64 / (1024.0 * 1024.0),
        after_f32_sess.saturating_sub(after_f16_sess) as f64 / (1024.0 * 1024.0),
        field(&s_f16.info().choices)
    );
    drop(s_f32);
    drop(s_f16);

    // Token-range parity between CUDA FASTEST (F16) and CUDA MODEL (F32).
    let t1 = rows(&[256], &[], &[]);
    let ranges: Vec<turbo_token_range> =
        (0..256u32).map(|i| turbo_token_range { row: 0, start: i, end: i + 1 }).collect();
    let r_f32 = Session::create(
        m,
        Some(&turbo_session_desc { max_ranges: 256, ..session_desc(1, 512, TURBO_PRECISION_MODEL) }),
    )
    .unwrap();
    let r_f16 = Session::create(
        m,
        Some(&turbo_session_desc { max_ranges: 256, ..session_desc(1, 512, TURBO_PRECISION_FASTEST) }),
    )
    .unwrap();
    let unnorm = turbo_embed_options { pooling: TURBO_POOLING_MEAN, normalize: 0, ..embed_options() };
    r_f32.write_ranges(&t1.batch(), &ranges, Some(&unnorm)).unwrap();
    r_f16.write_ranges(&t1.batch(), &ranges, Some(&unnorm)).unwrap();
    let (diff, cos) = compare(&r_f16.run().unwrap().rows(), &r_f32.run().unwrap().rows());
    println!(
        "parity {} (256 token rows, FASTEST vs MODEL): max_abs_diff={diff:e} min_cosine={cos:.9}",
        bundle.display()
    );
    assert!(diff < REAL_MAX_DIFF && cos >= REAL_MIN_COSINE, "256 token rows: {diff:e}, cosine {cos}");
    drop(r_f32);
    drop(r_f16);

    for (batch, seq) in [(1usize, 128usize), (1, 384), (1, 512), (8, 128), (8, 512)] {
        let f32s = Session::create(m, Some(&session_desc(batch as u32, seq as u32, TURBO_PRECISION_MODEL))).unwrap();
        let f16s = Session::create(m, Some(&session_desc(batch as u32, seq as u32, TURBO_PRECISION_FASTEST))).unwrap();
        let tb = rows(&vec![seq; batch], &[], &[]);
        let (mut t32, mut t16) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
        for r in 0..=reps {
            let s0 = Instant::now();
            f32s.write_tokens(&tb.batch(), None).unwrap();
            let _ = f32s.run().unwrap().rows();
            let d32 = s0.elapsed().as_secs_f64() * 1e3;
            let s1 = Instant::now();
            f16s.write_tokens(&tb.batch(), None).unwrap();
            let _ = f16s.run().unwrap().rows();
            let d16 = s1.elapsed().as_secs_f64() * 1e3;
            if r > 0 {
                t32.push(d32);
                t16.push(d16);
            }
        }
        println!("speed {batch}x{seq} MODEL(F32):   {}", fmt_ms(t32));
        println!("speed {batch}x{seq} FASTEST(F16): {}", fmt_ms(t16));
    }
    unsafe {
        turbo_model_release(m);
        turbo_context_release(ctx);
    }
}
