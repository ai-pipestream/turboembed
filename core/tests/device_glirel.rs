//! `turbo::device::glirel::GlirelHead` F32 parity (`<= 1e-4`), split
//! `run_pass` + `run_pairs` vs zero-copy `run_full` equivalence, edge shapes,
//! and weight/input/device refusals (`#2924`).

use turbo::cpu::lstm as cpu_lstm;
use turbo::device::Device;
use turbo::device::gliner::LinearWeights;
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use turbo::device::glirel::Work as GlirelWork;
use turbo::device::glirel::{GlirelHead, GlirelWeights};
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use turbo::status::DEVICE_NOT_FOUND;
use turbo::status::{INVALID_ARGUMENT, INVALID_SHAPE, UNSUPPORTED};

#[cfg(any(feature = "cuda", feature = "levelzero"))]
const PARITY_BOUND: f32 = 1e-4;

struct Rng(u64);

impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

struct OwnedLinear {
    w: Vec<f32>,
    b: Vec<f32>,
    out_dim: usize,
    in_dim: usize,
}

impl OwnedLinear {
    fn new(rng: &mut Rng, out_dim: usize, in_dim: usize, scale: f32) -> Self {
        Self { w: rng.vec(out_dim * in_dim, scale), b: rng.vec(out_dim, scale * 0.5), out_dim, in_dim }
    }

    fn as_w(&self) -> LinearWeights<'_> {
        LinearWeights { weight: &self.w, bias: &self.b, out_dim: self.out_dim, in_dim: self.in_dim }
    }

    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    fn apply_one(&self, x: &[f32], relu: bool) -> Vec<f32> {
        self.apply_rows(x, 1, relu)
    }

    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    fn apply_rows(&self, x: &[f32], rows: usize, relu: bool) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * self.out_dim];
        for r in 0..rows {
            let xr = &x[r * self.in_dim..(r + 1) * self.in_dim];
            for o in 0..self.out_dim {
                let wr = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                let mut v = self.b[o] + wr.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>();
                if relu {
                    v = v.max(0.0);
                }
                out[r * self.out_dim + o] = v;
            }
        }
        out
    }
}

struct GlirelFx {
    enc: usize,
    h: usize,
    proj: OwnedLinear,
    wf: Vec<f32>,
    uf: Vec<f32>,
    bf: Vec<f32>,
    wr: Vec<f32>,
    ur: Vec<f32>,
    br: Vec<f32>,
    p0: OwnedLinear,
    p1: OwnedLinear,
    s0: OwnedLinear,
    s1: OwnedLinear,
    e0: OwnedLinear,
    e1: OwnedLinear,
    ef: OwnedLinear,
    el: OwnedLinear,
    pf: OwnedLinear,
    pl: OwnedLinear,
}

impl GlirelFx {
    fn make(enc: usize, h: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let l = h / 2;
        Self {
            enc,
            h,
            proj: OwnedLinear::new(&mut rng, h, enc, 0.18),
            wf: rng.vec(4 * l * h, 0.15),
            uf: rng.vec(4 * l * l, 0.15),
            bf: rng.vec(4 * l, 0.08),
            wr: rng.vec(4 * l * h, 0.15),
            ur: rng.vec(4 * l * l, 0.15),
            br: rng.vec(4 * l, 0.08),
            p0: OwnedLinear::new(&mut rng, 2 * h, h, 0.18),
            p1: OwnedLinear::new(&mut rng, h, 2 * h, 0.18),
            s0: OwnedLinear::new(&mut rng, 2 * h, h, 0.18),
            s1: OwnedLinear::new(&mut rng, h, 2 * h, 0.18),
            e0: OwnedLinear::new(&mut rng, 2 * h, h, 0.18),
            e1: OwnedLinear::new(&mut rng, h, 2 * h, 0.18),
            ef: OwnedLinear::new(&mut rng, 2 * h, 2 * h, 0.18),
            el: OwnedLinear::new(&mut rng, h, 2 * h, 0.18),
            pf: OwnedLinear::new(&mut rng, 2 * h, 2 * h, 0.18),
            pl: OwnedLinear::new(&mut rng, h, 2 * h, 0.18),
        }
    }

    fn dirs(&self) -> [cpu_lstm::Weights<'_>; 2] {
        [
            cpu_lstm::Weights { w: &self.wf, u: &self.uf, b: &self.bf, reverse: false },
            cpu_lstm::Weights { w: &self.wr, u: &self.ur, b: &self.br, reverse: true },
        ]
    }

    fn weights(&self) -> GlirelWeights<'_> {
        let [lstm_fwd, lstm_rev] = self.dirs();
        GlirelWeights {
            enc_width: self.enc,
            width: self.h,
            projection: self.proj.as_w(),
            lstm_fwd,
            lstm_rev,
            prompt: [self.p0.as_w(), self.p1.as_w()],
            start: [self.s0.as_w(), self.s1.as_w()],
            end: [self.e0.as_w(), self.e1.as_w()],
            entity_first: self.ef.as_w(),
            entity_last: self.el.as_w(),
            pair_first: self.pf.as_w(),
            pair_last: self.pl.as_w(),
        }
    }

    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    fn cpu_ref(
        &self,
        rows: &[f32],
        n_words: usize,
        n_labels: usize,
        entities: &[i32],
        pairs: &[i32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = self.h;
        let projected = self.proj.apply_rows(rows, n_words + 2 * n_labels, false);
        let mut lstm_out = vec![0.0f32; n_words * h];
        if n_words > 0 {
            let lstm = cpu_lstm::Lstm::new(h, h / 2, &self.dirs()).unwrap();
            lstm.run(&projected[..n_words * h], &[n_words], &mut lstm_out, &mut cpu_lstm::Work::default()).unwrap();
        }
        let means: Vec<f32> = projected[n_words * h..]
            .chunks_exact(2 * h)
            .flat_map(|pr| pr[..h].iter().zip(&pr[h..]).map(|(a, b)| 0.5 * (a + b)))
            .collect();
        let types = self.p1.apply_rows(&self.p0.apply_rows(&means, n_labels, true), n_labels, false);
        let k = entities.len() / 2;
        let mut ent_reps = Vec::with_capacity(k * h);
        for &[e0, e1] in entities.as_chunks::<2>().0 {
            let (s, e) = (e0 as usize, e1 as usize);
            let ps = self.s1.apply_one(&self.s0.apply_one(&lstm_out[s * h..(s + 1) * h], true), true);
            let pe = self.e1.apply_one(&self.e0.apply_one(&lstm_out[e * h..(e + 1) * h], true), true);
            let mut cat = ps;
            cat.extend_from_slice(&pe);
            ent_reps.extend_from_slice(&self.el.apply_one(&self.ef.apply_one(&cat, true), false));
        }
        let mut logits = Vec::with_capacity((pairs.len() / 2) * n_labels);
        for &[p0, p1] in pairs.as_chunks::<2>().0 {
            let (a, b) = (p0 as usize, p1 as usize);
            let mut cat = ent_reps[a * h..(a + 1) * h].to_vec();
            cat.extend_from_slice(&ent_reps[b * h..(b + 1) * h]);
            let pair_rep = self.pl.apply_one(&self.pf.apply_one(&cat, true), false);
            for l in 0..n_labels {
                let tr = &types[l * h..(l + 1) * h];
                logits.push(pair_rep.iter().zip(tr).map(|(x, y)| x * y).sum());
            }
        }
        (lstm_out, types, logits)
    }
}

#[test]
fn glirel_head_refuses_unsupported_devices_and_bad_shapes() {
    let mut gr = GlirelFx::make(12, 8, 22);
    for dev in [Device::Cpu, Device::Metal(0)] {
        assert_eq!(GlirelHead::new(dev, &gr.weights()).err().unwrap().code, UNSUPPORTED);
    }
    #[cfg(not(feature = "cuda"))]
    assert_eq!(GlirelHead::new(Device::Cuda(0), &gr.weights()).err().unwrap().code, UNSUPPORTED);
    #[cfg(not(feature = "levelzero"))]
    assert_eq!(GlirelHead::new(Device::LevelZero(0), &gr.weights()).err().unwrap().code, UNSUPPORTED);
    gr.ef.w[1] = f32::NAN;
    assert_eq!(GlirelHead::new(Device::Cpu, &gr.weights()).err().unwrap().code, INVALID_ARGUMENT);
    gr.ef.w[1] = 0.0;
    let mut bad = gr.weights();
    bad.width = 9;
    assert_eq!(GlirelHead::new(Device::Cpu, &bad).err().unwrap().code, INVALID_SHAPE);
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
fn check_glirel_matches_cpu_reference(dev: Device, missing: Device, backend: &str) {
    let gr = GlirelFx::make(44, 34, 55);
    let headr = match GlirelHead::new(dev, &gr.weights()) {
        Ok(h) => h,
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed(backend), "{backend} required: {}", e.message);
            return;
        }
        Err(e) => panic!("unexpected {backend} error: {e}"),
    };
    assert_eq!(headr.device(), dev);
    let mut wr = GlirelWork::default();
    let mut rng = Rng(66);
    let mut worstr = 0.0f32;
    for &(n_words, n_ent, n_labels) in &[(0, 0, 3), (1, 1, 4), (35, 24, 11)] {
        let rows = rng.vec((n_words + 2 * n_labels) * 44, 1.0);
        let entities: Vec<i32> = (0..n_ent)
            .flat_map(|i| {
                let s = (i * 3) % n_words;
                [s as i32, (s + i % 3).min(n_words - 1) as i32]
            })
            .collect();
        let pairs: Vec<i32> = (0..n_ent)
            .flat_map(|a| (0..n_ent).filter(move |&b| b != a || n_ent == 1).flat_map(move |b| [a as i32, b as i32]))
            .collect();
        let (want_lstm, want_types, want_logits) = gr.cpu_ref(&rows, n_words, n_labels, &entities, &pairs);
        let (mut got_lstm, mut got_types) = (vec![0.0; n_words * 34], vec![0.0; n_labels * 34]);
        headr.run_pass(&rows, n_words, n_labels, &mut got_lstm, &mut got_types, &mut wr).unwrap();
        let mut split_logits = vec![0.0; want_logits.len()];
        headr.run_pairs(&got_lstm, &got_types, &entities, &pairs, &mut split_logits, &mut wr).unwrap();
        let mut full_logits = vec![0.0; want_logits.len()];
        headr.run_full(&rows, n_words, n_labels, &entities, &pairs, &mut full_logits, &mut wr).unwrap();
        assert_eq!(split_logits, full_logits, "run_full diverged from run_pass + run_pairs");
        for (a, b) in got_lstm
            .iter()
            .zip(&want_lstm)
            .chain(got_types.iter().zip(&want_types))
            .chain(full_logits.iter().zip(&want_logits))
        {
            worstr = worstr.max((a - b).abs());
        }
    }
    assert!(worstr <= PARITY_BOUND, "GLiREL max diff {worstr:e} > {PARITY_BOUND:e}");
    assert_eq!(GlirelHead::new(missing, &gr.weights()).err().unwrap().code, DEVICE_NOT_FOUND);
    let mut bad_rows = vec![0.1f32; 3 * 44];
    bad_rows[5] = f32::NAN;
    assert_eq!(
        headr.run_full(&bad_rows, 1, 1, &[0, 0], &[0, 0], &mut [0.0], &mut wr).unwrap_err().code,
        INVALID_ARGUMENT
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_glirel_matches_cpu_reference_within_1e_4() {
    check_glirel_matches_cpu_reference(Device::Cuda(0), Device::Cuda(99), "cuda");
}

#[cfg(feature = "levelzero")]
#[test]
fn levelzero_glirel_matches_cpu_reference_within_1e_4() {
    check_glirel_matches_cpu_reference(Device::LevelZero(0), Device::LevelZero(99), "levelzero");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_glirel_grid_stride_pair_tiles_and_work_handoff_match_cpu() {
    let gr = GlirelFx::make(8, 8, 901);
    let head0 = match GlirelHead::new(Device::Cuda(0), &gr.weights()) {
        Ok(h) => h,
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed("cuda"), "CUDA required: {}", e.message);
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };
    let (n_words, n_ent, n_labels) = (16usize, 16usize, 2usize);
    let rows = Rng(902).vec((n_words + 2 * n_labels) * 8, 1.0);
    let entities: Vec<i32> = (0..n_ent).flat_map(|i| [i as i32, i as i32]).collect();
    let unique_pairs: Vec<i32> = (0..n_ent).flat_map(|a| (0..n_ent).flat_map(move |b| [a as i32, b as i32])).collect();
    let (_, _, ref_logits) = gr.cpu_ref(&rows, n_words, n_labels, &entities, &unique_pairs);

    // 2,100,037 pairs -> 65,627 tiles (> 65,535), exercising multi-iteration pair_ab reads across warps 0..7.
    let num_pairs = 2_100_037usize;
    let mut pairs = Vec::with_capacity(num_pairs * 2);
    let mut map_idx = Vec::with_capacity(num_pairs);
    for gp in 0..num_pairs {
        let u = (gp * 137 + (gp / 32) * 29) % (n_ent * n_ent);
        map_idx.push(u);
        pairs.push(unique_pairs[u * 2]);
        pairs.push(unique_pairs[u * 2 + 1]);
    }
    let mut got = vec![0.0f32; num_pairs * n_labels];
    let mut work = GlirelWork::default();
    head0.run_full(&rows, n_words, n_labels, &entities, &pairs, &mut got, &mut work).unwrap();

    let mut worst = 0.0f32;
    for (gp, &u) in map_idx.iter().enumerate() {
        for l in 0..n_labels {
            worst = worst.max((got[gp * n_labels + l] - ref_logits[u * n_labels + l]).abs());
        }
    }
    assert!(worst <= PARITY_BOUND, "grid-stride GLiREL max diff {worst:e} > {PARITY_BOUND:e}");

    // If a second GPU is present, hand the live Work across ordinals 0 -> 1 -> 0 to exercise ensure_glirel_work cleanup.
    if let Ok(head1) = GlirelHead::new(Device::Cuda(1), &gr.weights()) {
        let mut small = [0.0f32; 2];
        head1.run_full(&rows, n_words, n_labels, &entities[..2], &[0, 0], &mut small, &mut work).unwrap();
        head0.run_full(&rows, n_words, n_labels, &entities[..2], &[0, 0], &mut small, &mut work).unwrap();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_glirel_rejects_dimension_overflows_with_invalid_shape() {
    let gr = GlirelFx::make(1, 8, 909);
    let head = match GlirelHead::new(Device::Cuda(0), &gr.weights()) {
        Ok(h) => h,
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed("cuda"), "CUDA required: {}", e.message);
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };
    let mut work = GlirelWork::default();
    for (n_words, n_labels) in [(1_500_000_000, 400_000_000), (1, 1_100_000_000), (usize::MAX, 1), (1, usize::MAX)] {
        assert_eq!(head.run_pass(&[], n_words, n_labels, &mut [], &mut [], &mut work).unwrap_err().code, INVALID_SHAPE);
        assert_eq!(
            head.run_full(&[], n_words, n_labels, &[], &[], &mut [], &mut work).unwrap_err().code,
            INVALID_SHAPE
        );
    }
}
