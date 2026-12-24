//! `turbo::device::mlm::MlmHead` against `turbo::mlm::MlmHead` (`#2612`):
//! realistic SPLADE `768 x 30,522` shapes, prime non-tile shapes across
//! multi-chunk token counts, empty/gapped/overlapping multi-document spans,
//! F16 `FASTEST` range checks and accuracy bounds, non-finite hidden state
//! and non-finite logit refusals, unsupported backend refusals, and warm
//! workspace reuse.

use turbo::device::mlm::{MlmHead, Work};
use turbo::device::{Device, Precision};
use turbo::head::Linear;
use turbo::mlm::MlmHead as CpuMlmHead;
use turbo::sparse::MaxLogPool;
#[cfg(feature = "cuda")]
use turbo::sparse::SparseOptions;
#[cfg(feature = "cuda")]
use turbo::status::DEVICE_NOT_FOUND;
use turbo::status::{INVALID_ARGUMENT, INVALID_SHAPE, UNSUPPORTED};

const MODEL_BOUND: f32 = 1e-5;
#[cfg(feature = "cuda")]
const FASTEST_BOUND: f32 = 1e-2;

/// The device TURBO_TEST_DEVICE names (the CPU when it names none), or
/// None, having said so, when it names a backend with no device MLM head (the NPU,
/// Hailo); the test then runs nothing, never the CPU in its place.
fn selected_device() -> Option<Device> {
    let named = std::env::var("TURBO_TEST_DEVICE").ok();
    let required = turbo_pins::device_required(&["cuda", "levelzero", "metal"]);
    match turbo_pins::op_test_device(named.as_deref(), required).unwrap_or_else(|e| panic!("{e}")) {
        turbo_pins::OpDevice::NotABackend(backend) => {
            println!("skipped: TURBO_TEST_DEVICE names the {backend} backend, which has no device MLM head");
            None
        }
        turbo_pins::OpDevice::Run(Some(name)) => {
            Some(Device::parse(name).unwrap_or_else(|e| panic!("TURBO_TEST_DEVICE={name}: {}", e.message)))
        }
        turbo_pins::OpDevice::Run(None) => Some(Device::Cpu),
    }
}

struct Rng(u64);

impl Rng {
    fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

fn make_cpu_head(hidden: usize, vocab: usize, seed: u64) -> CpuMlmHead {
    let mut rng = Rng(seed);
    let tw = rng.values(hidden * hidden, 0.08);
    let tb = rng.values(hidden, 0.05);
    let ln_w: Vec<f32> = rng.values(hidden, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let ln_b = rng.values(hidden, 0.05);
    let dw = rng.values(vocab * hidden, 0.08);
    let db = rng.values(vocab, 0.05);
    CpuMlmHead::new(
        hidden,
        vocab,
        Linear::new(hidden, hidden, tw, tb).unwrap(),
        ln_w,
        ln_b,
        1e-12,
        Linear::new(hidden, vocab, dw, db).unwrap(),
    )
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn compare_spans(
    dev_head: &MlmHead,
    cpu_head: &CpuMlmHead,
    states: &[f32],
    spans: &[(usize, usize)],
    work: &mut Work,
) -> f32 {
    let v = cpu_head.vocab;
    let h = cpu_head.hidden;
    let mut cpu_pools: Vec<MaxLogPool> = (0..spans.len()).map(|_| MaxLogPool::new(v)).collect();
    for (&(s, e), p) in spans.iter().zip(cpu_pools.iter_mut()) {
        cpu_head.relu_peak_into(&states[s * h..e * h], p).unwrap();
    }
    let mut dev_pools: Vec<MaxLogPool> = (0..spans.len()).map(|_| MaxLogPool::new(v)).collect();
    {
        let mut refs: Vec<&mut MaxLogPool> = dev_pools.iter_mut().collect();
        dev_head.relu_peaks_into(states, spans, &mut refs, work).unwrap();
    }
    cpu_pools.iter().zip(&dev_pools).map(|(want, got)| max_diff(&got.weights(), &want.weights())).fold(0.0, f32::max)
}

fn assert_device_parity(dev: Device) {
    let mut work = Work::default();
    let mut worst = 0.0f32;
    for &(h, v, seed) in &[(2, 3, 11), (37, 131, 22), (64, 509, 33)] {
        let cpu = make_cpu_head(h, v, seed);
        let head = MlmHead::new(dev, cpu.clone()).unwrap();
        assert_eq!((head.device(), head.precision(), head.hidden(), head.vocab()), (dev, Precision::Model, h, v));
        for &(tokens, spans) in &[
            (0usize, &[(0usize, 0usize)][..]),
            (1, &[(0, 1)][..]),
            (17, &[(0, 5), (5, 5), (5, 17)][..]),
            (65, &[(0, 16), (16, 33), (33, 65)][..]),
            (600, &[(0, 100), (100, 513), (513, 600)][..]),
            (40, &[(3, 19), (10, 28), (31, 39)][..]),
        ] {
            let states = Rng(seed + tokens as u64).values(tokens * h, 1.2);
            let d = compare_spans(&head, &cpu, &states, spans, &mut work);
            assert!(d <= MODEL_BOUND, "{dev:?} {h}x{v} tokens={tokens}: diff {d:e}");
            if dev == Device::Cpu {
                assert_eq!(d, 0.0, "CPU device wrapper diverged from CPU MlmHead");
            }
            worst = worst.max(d);
        }
    }
    // Realistic BERT / SPLADE vocabulary dimensions (768 -> 30,522).
    let splade_cpu = make_cpu_head(768, 30_522, 77);
    let splade_dev = MlmHead::new(dev, splade_cpu.clone()).unwrap();
    let states = Rng(88).values(40 * 768, 1.0);
    let d = compare_spans(&splade_dev, &splade_cpu, &states, &[(0, 12), (12, 12), (12, 40)], &mut work);
    assert!(d <= MODEL_BOUND, "{dev:?} 768x30522: diff {d:e}");
    worst = worst.max(d);
    println!("{dev:?} MODEL: max abs weight diff vs CPU = {worst:e}");
}

#[test]
fn runs_match_the_cpu_on_selected_device() {
    let Some(dev) = selected_device() else { return };
    if matches!(dev, Device::LevelZero(_) | Device::Metal(_)) {
        let cpu = make_cpu_head(4, 5, 1);
        assert_eq!(MlmHead::new(dev, cpu).err().unwrap().code, UNSUPPORTED);
        return;
    }
    assert_device_parity(dev);
}

#[cfg(feature = "cuda")]
fn cuda0_or_skip() -> Option<Device> {
    let probe = make_cpu_head(4, 5, 1);
    match MlmHead::new(Device::Cuda(0), probe) {
        Ok(_) => Some(Device::Cuda(0)),
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(
                turbo_pins::device_skip_allowed("cuda"),
                "CUDA device 0 not found while TURBO_TEST_REQUIRE_CUDA requires it: {}",
                e.message
            );
            println!("skipped: no CUDA device ({})", e.message);
            None
        }
        Err(e) => panic!("unexpected error creating CUDA MlmHead: {e}"),
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_model_and_fastest_match_cpu_and_reuse_workspace() {
    let Some(dev) = cuda0_or_skip() else { return };
    assert_device_parity(dev);

    // Shrinking and growing batches on the same Work handle + multi-window accumulation.
    let cpu = make_cpu_head(96, 1031, 91);
    let head = MlmHead::new(dev, cpu.clone()).unwrap();
    let mut work = Work::default();
    let (mut p_cpu, mut p_dev) = (MaxLogPool::new(1031), MaxLogPool::new(1031));
    for n in [5usize, 540, 16, 700, 1] {
        let states = Rng(200 + n as u64).values(n * 96, 1.0);
        cpu.relu_peak_into(&states, &mut p_cpu).unwrap();
        head.relu_peak_into(&states, &mut p_dev, &mut work).unwrap();
    }
    assert!(max_diff(&p_dev.weights(), &p_cpu.weights()) <= MODEL_BOUND);

    // FASTEST (F16 transform and decoder weights, F32 biases / LayerNorm / sums).
    let splade_cpu = make_cpu_head(768, 30_522, 105);
    let fastest = MlmHead::new_at(dev, Precision::Fastest, splade_cpu.clone()).unwrap();
    assert_eq!(fastest.precision(), Precision::Fastest);
    let states = Rng(106).values(48 * 768, 1.0);
    let d = compare_spans(&fastest, &splade_cpu, &states, &[(0, 16), (16, 48)], &mut work);
    assert!(d <= FASTEST_BOUND, "FASTEST 768x30522 diff {d:e} exceeds {FASTEST_BOUND}");
    println!("{dev:?} FASTEST: max abs weight diff vs CPU MODEL = {d:e}");

    // Biases and LayerNorm weights past 65504 stay F32 and succeed at FASTEST.
    let mut big_bias = make_cpu_head(16, 32, 107);
    big_bias.transform.bias_mut()[0] = 70_000.0;
    big_bias.decoder_mut().bias_mut()[3] = 80_000.0;
    big_bias.ln_bias[0] = 75_000.0;
    let fastest_bias = MlmHead::new_at(dev, Precision::Fastest, big_bias.clone()).unwrap();
    let s16 = Rng(108).values(4 * 16, 0.5);
    let got = fastest_bias.sparse_terms(&s16, &SparseOptions { top_k: 5, floor: 0.0 }, &mut work).unwrap();
    let want = big_bias.sparse_terms(&s16, &SparseOptions { top_k: 5, floor: 0.0 }).unwrap();
    assert_eq!(got.iter().map(|t| t.term).collect::<Vec<_>>(), want.iter().map(|t| t.term).collect::<Vec<_>>());
}

fn check_refusals_on(dev: Device) {
    let cpu = make_cpu_head(8, 100, 301);
    let head = MlmHead::new(dev, cpu.clone()).unwrap();
    let mut work = Work::default();

    // Shape mismatches.
    let mut bad_pool = MaxLogPool::new(99);
    assert_eq!(head.relu_peak_into(&[0.0; 8], &mut bad_pool, &mut work).unwrap_err().code, INVALID_SHAPE);
    let mut pool = MaxLogPool::new(100);
    assert_eq!(head.relu_peak_into(&[0.0; 7], &mut pool, &mut work).unwrap_err().code, INVALID_SHAPE);
    assert_eq!(head.relu_peaks_into(&[0.0; 16], &[(0, 1)], &mut [], &mut work).unwrap_err().code, INVALID_SHAPE);
    assert_eq!(
        head.relu_peaks_into(&[0.0; 16], &[(2, 1)], &mut [&mut pool], &mut work).unwrap_err().code,
        INVALID_SHAPE
    );
    assert_eq!(
        head.relu_peaks_into(&[0.0; 16], &[(0, 3)], &mut [&mut pool], &mut work).unwrap_err().code,
        INVALID_SHAPE
    );

    // Non-finite hidden state inside an active span is refused; outside active spans is ignored.
    let mut states = Rng(302).values(3 * 8, 1.0);
    states[8 + 3] = f32::NAN;
    let err = head.relu_peak_into(&states, &mut pool, &mut work).unwrap_err();
    assert_eq!(err.code, INVALID_ARGUMENT);
    assert!(err.message.contains("non-finite"), "{}", err.message);
    let mut p0 = MaxLogPool::new(100);
    let mut p2 = MaxLogPool::new(100);
    head.relu_peaks_into(&states, &[(0, 1), (2, 3)], &mut [&mut p0, &mut p2], &mut work).unwrap();

    states[8 + 3] = 0.0;
    states[2 * 8 + 5] = f32::INFINITY;
    let err = head.relu_peaks_into(&states, &[(0, 1), (2, 3)], &mut [&mut p0, &mut p2], &mut work).unwrap_err();
    assert_eq!(err.code, INVALID_ARGUMENT);

    // Overflowing logit on term 77 names term 77 on both CPU and device.
    let mut overflow_cpu = make_cpu_head(8, 100, 303);
    overflow_cpu.ln_weight.fill(2e20);
    overflow_cpu.decoder_mut().weight_mut()[77 * 8..(77 + 1) * 8].fill(2e20);
    let overflow_dev = MlmHead::new(dev, overflow_cpu.clone()).unwrap();
    let valid = vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5];
    let want_err = overflow_cpu.relu_peak_into(&valid, &mut MaxLogPool::new(100)).unwrap_err();
    let got_err = overflow_dev.relu_peak_into(&valid, &mut MaxLogPool::new(100), &mut work).unwrap_err();
    assert_eq!((got_err.code, want_err.code), (INVALID_ARGUMENT, INVALID_ARGUMENT));
    assert!(got_err.message.contains("term 77"), "got: {}", got_err.message);
    assert_eq!(got_err.message, want_err.message);
}

#[test]
fn refusals_and_f16_edges_match_contract() {
    check_refusals_on(Device::Cpu);
    #[cfg(feature = "cuda")]
    if let Some(dev) = cuda0_or_skip() {
        check_refusals_on(dev);
        assert_eq!(MlmHead::new(Device::Cuda(99), make_cpu_head(4, 5, 1)).err().unwrap().code, DEVICE_NOT_FOUND);
    }
    #[cfg(not(feature = "cuda"))]
    assert_eq!(MlmHead::new(Device::Cuda(0), make_cpu_head(4, 5, 1)).err().unwrap().code, UNSUPPORTED);

    for unsupported in [Device::LevelZero(0), Device::Metal(0)] {
        assert_eq!(MlmHead::new(unsupported, make_cpu_head(4, 5, 1)).err().unwrap().code, UNSUPPORTED);
    }

    // F16 range check edges on both transform and decoder weights.
    for (v, want) in
        [(65504.0, UNSUPPORTED), (-65504.0, UNSUPPORTED), (65505.0, INVALID_ARGUMENT), (-65505.0, INVALID_ARGUMENT)]
    {
        let mut bad_tw = make_cpu_head(4, 5, 401);
        bad_tw.transform.weight_mut()[2] = v;
        assert_eq!(MlmHead::new_at(Device::Cpu, Precision::Fastest, bad_tw).err().unwrap().code, want);

        let mut bad_dw = make_cpu_head(4, 5, 402);
        bad_dw.decoder_mut().weight_mut()[7] = v;
        assert_eq!(MlmHead::new_at(Device::Cpu, Precision::Fastest, bad_dw).err().unwrap().code, want);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "timing benchmark; run with --release -- --ignored --nocapture"]
fn mlm_cuda_vs_cpu_speed_receipt() {
    let dev = cuda0_or_skip().expect("CUDA device required for speed benchmark");
    let cpu = make_cpu_head(768, 30_522, 999);
    let _ = cpu.relu_peak_into(&vec![0.1f32; 768], &mut MaxLogPool::new(30_522));
    let cuda_model = MlmHead::new_at(dev, Precision::Model, cpu.clone()).unwrap();
    let cuda_fast = MlmHead::new_at(dev, Precision::Fastest, cpu.clone()).unwrap();
    let mut work_m = Work::default();
    let mut work_f = Work::default();

    type BenchCase = (&'static str, usize, Vec<(usize, usize)>);
    let cases: [BenchCase; 3] = [
        ("1x16 (single query)", 16, vec![(0, 16)]),
        ("1x256 (single passage)", 256, vec![(0, 256)]),
        ("16x64 (1024 tokens, 16 passages)", 1024, (0..16).map(|i| (i * 64, (i + 1) * 64)).collect()),
    ];
    for (label, tokens, spans) in &cases {
        let states = Rng(1200 + *tokens as u64).values(*tokens * 768, 1.0);
        // Warmup both CUDA workspaces so buffers are pre-sized.
        let _ = compare_spans(&cuda_model, &cpu, &states, spans, &mut work_m);
        let _ = compare_spans(&cuda_fast, &cpu, &states, spans, &mut work_f);

        let runs = 11usize;
        let (mut t_cpu, mut t_mod, mut t_fast) =
            (Vec::with_capacity(runs), Vec::with_capacity(runs), Vec::with_capacity(runs));
        for _ in 0..runs {
            let mut pools_c: Vec<MaxLogPool> = (0..spans.len()).map(|_| MaxLogPool::new(30_522)).collect();
            let t0 = std::time::Instant::now();
            for (&(s, e), p) in spans.iter().zip(pools_c.iter_mut()) {
                cpu.relu_peak_into(&states[s * 768..e * 768], p).unwrap();
            }
            t_cpu.push(t0.elapsed().as_secs_f64() * 1e3);

            let mut pools_m: Vec<MaxLogPool> = (0..spans.len()).map(|_| MaxLogPool::new(30_522)).collect();
            let mut refs_m: Vec<&mut MaxLogPool> = pools_m.iter_mut().collect();
            let t1 = std::time::Instant::now();
            cuda_model.relu_peaks_into(&states, spans, &mut refs_m, &mut work_m).unwrap();
            t_mod.push(t1.elapsed().as_secs_f64() * 1e3);

            let mut pools_f: Vec<MaxLogPool> = (0..spans.len()).map(|_| MaxLogPool::new(30_522)).collect();
            let mut refs_f: Vec<&mut MaxLogPool> = pools_f.iter_mut().collect();
            let t2 = std::time::Instant::now();
            cuda_fast.relu_peaks_into(&states, spans, &mut refs_f, &mut work_f).unwrap();
            t_fast.push(t2.elapsed().as_secs_f64() * 1e3);
        }
        t_cpu.sort_by(f64::total_cmp);
        t_mod.sort_by(f64::total_cmp);
        t_fast.sort_by(f64::total_cmp);
        let mid = runs / 2;
        println!(
            "{label}: CPU {:.3}/{:.3}/{:.3} ms | CUDA-Model {:.3}/{:.3}/{:.3} ms ({:.1}x) | CUDA-Fastest {:.3}/{:.3}/{:.3} ms ({:.1}x)",
            t_cpu[0],
            t_cpu[mid],
            t_cpu[runs - 1],
            t_mod[0],
            t_mod[mid],
            t_mod[runs - 1],
            t_cpu[mid] / t_mod[mid],
            t_fast[0],
            t_fast[mid],
            t_fast[runs - 1],
            t_cpu[mid] / t_fast[mid],
        );
    }
}
