//! `turbo::device::gliner2::Gliner2Head` F32 parity (`<= 1e-4`), multi-task
//! batching (`count == 0`, `max_instances == 1`, multi-instance relation/record
//! tasks), edge shapes, and weight/input/device refusals (`#2924`).

use turbo::device::Device;
use turbo::device::gliner::LinearWeights;
use turbo::device::gliner2::{Gliner2Head, Gliner2Weights, TransformerLayerWeights};
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use turbo::device::gliner2::{TaskSpec, Work as Gliner2Work};
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use turbo::head::sigmoid;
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

struct OwnedLayer {
    in_proj: OwnedLinear,
    out_proj: OwnedLinear,
    linear1: OwnedLinear,
    linear2: OwnedLinear,
    n1w: Vec<f32>,
    n1b: Vec<f32>,
    n2w: Vec<f32>,
    n2b: Vec<f32>,
}

impl OwnedLayer {
    fn new(rng: &mut Rng, m: usize, ffn: usize) -> Self {
        Self {
            in_proj: OwnedLinear::new(rng, 3 * m, m, 0.16),
            out_proj: OwnedLinear::new(rng, m, m, 0.16),
            linear1: OwnedLinear::new(rng, ffn, m, 0.16),
            linear2: OwnedLinear::new(rng, m, ffn, 0.16),
            n1w: rng.vec(m, 0.2).into_iter().map(|v| 1.0 + v).collect(),
            n1b: rng.vec(m, 0.05),
            n2w: rng.vec(m, 0.2).into_iter().map(|v| 1.0 + v).collect(),
            n2b: rng.vec(m, 0.05),
        }
    }

    fn as_w(&self) -> TransformerLayerWeights<'_> {
        TransformerLayerWeights {
            in_proj: self.in_proj.as_w(),
            out_proj: self.out_proj.as_w(),
            linear1: self.linear1.as_w(),
            linear2: self.linear2.as_w(),
            norm1_weight: &self.n1w,
            norm1_bias: &self.n1b,
            norm2_weight: &self.n2w,
            norm2_bias: &self.n2b,
        }
    }

    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    fn apply(&self, x: &mut [f32], n: usize) {
        let m = self.out_proj.out_dim;
        let hd = m / 4;
        let qkv = self.in_proj.apply_rows(x, n, false);
        let scale = (hd as f32).sqrt().recip();
        let mut ctx = vec![0.0f32; n * m];
        for h in 0..4 {
            for i in 0..n {
                let q = &qkv[i * 3 * m + h * hd..][..hd];
                let mut s: Vec<f32> = (0..n)
                    .map(|j| {
                        q.iter().zip(&qkv[j * 3 * m + m + h * hd..][..hd]).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let top = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                s.iter_mut().for_each(|v| *v = (*v - top).exp());
                let sum: f32 = s.iter().sum();
                for (j, p) in s.iter().enumerate() {
                    let v = &qkv[j * 3 * m + 2 * m + h * hd..][..hd];
                    for (c, &vv) in ctx[i * m + h * hd..][..hd].iter_mut().zip(v) {
                        *c += p / sum * vv;
                    }
                }
            }
        }
        let norm = |row: &mut [f32], nw: &[f32], nb: &[f32]| {
            let cols = row.len() as f64;
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / cols;
            let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / cols;
            let sc = (var + 1e-5).sqrt().recip();
            for ((v, &w), &b) in row.iter_mut().zip(nw).zip(nb) {
                *v = ((f64::from(*v) - mean) * sc * f64::from(w) + f64::from(b)) as f32;
            }
        };
        for (row, c) in x.chunks_exact_mut(m).zip(ctx.chunks_exact(m)) {
            let add1 = self.out_proj.apply_one(c, false);
            row.iter_mut().zip(&add1).for_each(|(a, b)| *a += *b);
            norm(row, &self.n1w, &self.n1b);
            let add2 = self.linear2.apply_one(&self.linear1.apply_one(row, true), false);
            row.iter_mut().zip(&add2).for_each(|(a, b)| *a += *b);
            norm(row, &self.n2w, &self.n2b);
        }
    }
}

struct Gliner2Fx {
    d: usize,
    max_w: usize,
    c0: OwnedLinear,
    c1: OwnedLinear,
    pos: Vec<f32>,
    gru_ih: OwnedLinear,
    gru_hh: OwnedLinear,
    tr_in: OwnedLinear,
    l0: OwnedLayer,
    l1: OwnedLayer,
    o0: OwnedLinear,
    o1: OwnedLinear,
    o2: OwnedLinear,
    s0: OwnedLinear,
    s1: OwnedLinear,
    e0: OwnedLinear,
    e1: OwnedLinear,
    sf: OwnedLinear,
    sl: OwnedLinear,
}

impl Gliner2Fx {
    fn make(d: usize, max_w: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let (m, ffn) = (32, 64);
        Self {
            d,
            max_w,
            c0: OwnedLinear::new(&mut rng, 2 * d, d, 0.2),
            c1: OwnedLinear::new(&mut rng, 5, 2 * d, 0.3),
            pos: rng.vec(6 * d, 0.2),
            gru_ih: OwnedLinear::new(&mut rng, 3 * d, d, 0.16),
            gru_hh: OwnedLinear::new(&mut rng, 3 * d, d, 0.16),
            tr_in: OwnedLinear::new(&mut rng, m, d, 0.16),
            l0: OwnedLayer::new(&mut rng, m, ffn),
            l1: OwnedLayer::new(&mut rng, m, ffn),
            o0: OwnedLinear::new(&mut rng, d, m + d, 0.16),
            o1: OwnedLinear::new(&mut rng, d, d, 0.16),
            o2: OwnedLinear::new(&mut rng, d, d, 0.16),
            s0: OwnedLinear::new(&mut rng, 2 * d, d, 0.16),
            s1: OwnedLinear::new(&mut rng, d, 2 * d, 0.16),
            e0: OwnedLinear::new(&mut rng, 2 * d, d, 0.16),
            e1: OwnedLinear::new(&mut rng, d, 2 * d, 0.16),
            sf: OwnedLinear::new(&mut rng, 2 * d, 2 * d, 0.16),
            sl: OwnedLinear::new(&mut rng, d, 2 * d, 0.16),
        }
    }

    fn weights(&self) -> Gliner2Weights<'_> {
        Gliner2Weights {
            width: self.d,
            max_width: self.max_w,
            count_pred: [self.c0.as_w(), self.c1.as_w()],
            positions: &self.pos,
            gru_ih: self.gru_ih.as_w(),
            gru_hh: self.gru_hh.as_w(),
            in_projector: self.tr_in.as_w(),
            layers: [self.l0.as_w(), self.l1.as_w()],
            out_projector: [self.o0.as_w(), self.o1.as_w(), self.o2.as_w()],
            start: [self.s0.as_w(), self.s1.as_w()],
            end: [self.e0.as_w(), self.e1.as_w()],
            span_first: self.sf.as_w(),
            span_last: self.sl.as_w(),
        }
    }

    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    fn cpu_task(&self, words: &[f32], n_words: usize, task: &TaskSpec<'_>) -> (usize, usize, Vec<f32>) {
        let d = self.d;
        let cl = self.c1.apply_one(&self.c0.apply_one(task.p_row, true), false);
        let mut best = 0;
        for (i, &v) in cl.iter().enumerate() {
            if v > cl[best] {
                best = i;
            }
        }
        let count = best.min(self.pos.len() / d);
        let inst = count.min(task.max_instances);
        let nf = task.n_fields;
        if inst == 0 || nf == 0 || n_words == 0 {
            return (count, inst, Vec::new());
        }
        let mut states: Vec<Vec<f32>> = (0..nf).map(|f| task.fields[f * d..(f + 1) * d].to_vec()).collect();
        let m = self.tr_in.out_dim;
        let mut cats = Vec::with_capacity(inst * nf * (m + d));
        for t in 0..inst {
            let gi = self.gru_ih.apply_one(&self.pos[t * d..(t + 1) * d], false);
            let mut step = vec![0.0f32; nf * d];
            for (f_idx, h) in states.iter_mut().enumerate() {
                let gh = self.gru_hh.apply_one(h, false);
                for j in 0..d {
                    let r = sigmoid(gi[j] + gh[j]);
                    let z = sigmoid(gi[d + j] + gh[d + j]);
                    let g = (gi[2 * d + j] + r * gh[2 * d + j]).tanh();
                    h[j] = (1.0 - z) * g + z * h[j];
                    step[f_idx * d + j] = h[j] + task.fields[f_idx * d + j];
                }
            }
            let mut x = self.tr_in.apply_rows(&step, nf, false);
            self.l0.apply(&mut x, nf);
            self.l1.apply(&mut x, nf);
            for f_idx in 0..nf {
                cats.extend_from_slice(&x[f_idx * m..(f_idx + 1) * m]);
                cats.extend_from_slice(&step[f_idx * d..(f_idx + 1) * d]);
            }
        }
        let q = inst * nf;
        let queries = self.o2.apply_rows(&self.o1.apply_rows(&self.o0.apply_rows(&cats, q, true), q, true), q, false);
        let starts = self.s1.apply_rows(&self.s0.apply_rows(words, n_words, true), n_words, true);
        let ends = self.e1.apply_rows(&self.e0.apply_rows(words, n_words, true), n_words, true);
        let mut logits = vec![f32::NEG_INFINITY; q * n_words * self.max_w];
        for i in 0..n_words {
            for w in 0..self.max_w.min(n_words - i) {
                let mut cat = Vec::with_capacity(2 * d);
                cat.extend_from_slice(&starts[i * d..(i + 1) * d]);
                cat.extend_from_slice(&ends[(i + w) * d..(i + w + 1) * d]);
                let rep = self.sl.apply_one(&self.sf.apply_one(&cat, true), false);
                for qi in 0..q {
                    let qr = &queries[qi * d..(qi + 1) * d];
                    logits[qi * (n_words * self.max_w) + i * self.max_w + w] =
                        rep.iter().zip(qr).map(|(a, b)| a * b).sum();
                }
            }
        }
        (count, inst, logits)
    }
}

#[test]
fn gliner2_head_refuses_unsupported_devices_and_bad_shapes() {
    let mut g2 = Gliner2Fx::make(16, 4, 11);
    for dev in [Device::Cpu, Device::Metal(0)] {
        assert_eq!(Gliner2Head::new(dev, &g2.weights()).err().unwrap().code, UNSUPPORTED);
    }
    #[cfg(not(feature = "cuda"))]
    assert_eq!(Gliner2Head::new(Device::Cuda(0), &g2.weights()).err().unwrap().code, UNSUPPORTED);
    #[cfg(not(feature = "levelzero"))]
    assert_eq!(Gliner2Head::new(Device::LevelZero(0), &g2.weights()).err().unwrap().code, UNSUPPORTED);
    g2.pos[2] = f32::INFINITY;
    assert_eq!(Gliner2Head::new(Device::Cpu, &g2.weights()).err().unwrap().code, INVALID_ARGUMENT);
    g2.pos[2] = 0.0;
    let mut bad = g2.weights();
    bad.max_width = 0;
    assert_eq!(Gliner2Head::new(Device::Cpu, &bad).err().unwrap().code, INVALID_SHAPE);
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
fn check_gliner2_matches_cpu_reference(dev: Device, missing: Device, backend: &str) {
    let g2 = Gliner2Fx::make(36, 6, 33);
    let head2 = match Gliner2Head::new(dev, &g2.weights()) {
        Ok(h) => h,
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed(backend), "{backend} required: {}", e.message);
            return;
        }
        Err(e) => panic!("unexpected {backend} error: {e}"),
    };
    assert_eq!((head2.device(), head2.width(), head2.max_width()), (dev, 36, 6));
    let mut w2 = Gliner2Work::default();
    let mut rng = Rng(44);
    let p_zero = {
        let mut fx_z = Gliner2Fx::make(36, 6, 33);
        fx_z.c1.b = vec![9.0, -5.0, -5.0, -5.0, -5.0];
        let hz = Gliner2Head::new(dev, &fx_z.weights()).unwrap();
        let p = rng.vec(36, 0.5);
        let f = rng.vec(72, 0.5);
        let words = rng.vec(5 * 36, 0.8);
        let out =
            hz.run(&words, 5, &[TaskSpec { p_row: &p, fields: &f, n_fields: 2, max_instances: 10 }], &mut w2).unwrap();
        assert_eq!((out[0].count, out[0].instances, out[0].logits.len()), (0, 0, 0));
        p
    };

    let (p1, p2) = (rng.vec(36, 1.2), rng.vec(36, 1.2));
    let (f0, f1, f2) = (rng.vec(3 * 36, 0.9), rng.vec(2 * 36, 0.9), rng.vec(4 * 36, 0.9));
    let specs = [
        TaskSpec { p_row: &p_zero, fields: &f0, n_fields: 3, max_instances: 1 },
        TaskSpec { p_row: &p1, fields: &f1, n_fields: 2, max_instances: usize::MAX },
        TaskSpec { p_row: &p2, fields: &f2, n_fields: 4, max_instances: usize::MAX },
    ];
    let mut worst2 = 0.0f32;
    for n_words in [0usize, 1, 29] {
        let words = rng.vec(n_words * 36, 1.0);
        let got = head2.run(&words, n_words, &specs, &mut w2).unwrap();
        for (s, g) in specs.iter().zip(&got) {
            let (wc, wi, wl) = g2.cpu_task(&words, n_words, s);
            assert_eq!((g.count, g.instances, g.logits.len()), (wc, wi, wl.len()));
            for (&a, &b) in g.logits.iter().zip(&wl) {
                if b.is_infinite() {
                    assert_eq!(a, f32::NEG_INFINITY);
                } else {
                    worst2 = worst2.max((a - b).abs());
                }
            }
        }
    }
    assert!(worst2 <= PARITY_BOUND, "GLiNER2 max logit diff {worst2:e} > {PARITY_BOUND:e}");
    assert_eq!(Gliner2Head::new(missing, &g2.weights()).err().unwrap().code, DEVICE_NOT_FOUND);
    let mut bad_words = vec![0.1f32; 36];
    bad_words[7] = f32::NAN;
    assert_eq!(head2.run(&bad_words, 1, &specs[..1], &mut w2).unwrap_err().code, INVALID_ARGUMENT);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gliner2_matches_cpu_reference_within_1e_4() {
    check_gliner2_matches_cpu_reference(Device::Cuda(0), Device::Cuda(99), "cuda");
}

#[cfg(feature = "levelzero")]
#[test]
fn levelzero_gliner2_matches_cpu_reference_within_1e_4() {
    check_gliner2_matches_cpu_reference(Device::LevelZero(0), Device::LevelZero(99), "levelzero");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gliner2_grid_stride_pair_tiles_with_sentinels_match_cpu() {
    let mut fx = Gliner2Fx::make(8, 25, 811);
    fx.c1.b = vec![-5.0, 9.0, -5.0, -5.0, -5.0];
    let head = match Gliner2Head::new(Device::Cuda(0), &fx.weights()) {
        Ok(h) => h,
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed("cuda"), "CUDA required: {}", e.message);
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };
    let mut rng = Rng(812);
    let base_words = rng.vec(32 * 8, 0.9);
    let (p_row, fields) = (rng.vec(8, 0.7), rng.vec(2 * 8, 0.7));
    let task = TaskSpec { p_row: &p_row, fields: &fields, n_fields: 2, max_instances: 1 };

    // Reference on 57 periodic words covers every (i % 32, w < 25) valid span without boundary truncation.
    let ref_words: Vec<f32> =
        (0..57).flat_map(|i| base_words[(i % 32) * 8..(i % 32 + 1) * 8].iter().copied()).collect();
    let (_, ref_inst, ref_logits) = fx.cpu_task(&ref_words, 57, &task);
    assert_eq!(ref_inst, 1);

    // 84,050 * 25 = 2,101,250 spans -> 65,665 tiles (> 65,535), with mixed valid and b < 0 sentinel pairs across m=0..31.
    let n_words = 84_050usize;
    let num_spans = n_words * 25;
    let words: Vec<f32> =
        (0..n_words).flat_map(|i| base_words[(i % 32) * 8..(i % 32 + 1) * 8].iter().copied()).collect();
    let mut work = Gliner2Work::default();
    let got = head.run(&words, n_words, &[task], &mut work).unwrap();
    assert_eq!((got[0].instances, got[0].logits.len()), (1, 2 * num_spans));

    let (mut valid_m, mut sentinel_m, mut worst) = ([0usize; 32], [0usize; 32], 0.0f32);
    for gp in 0..num_spans {
        let (i, w) = (gp / 25, gp % 25);
        for q in 0..2 {
            let actual = got[0].logits[q * num_spans + gp];
            if i + w >= n_words {
                assert_eq!(actual, f32::NEG_INFINITY, "sentinel pair gp={gp} q={q} must be -inf");
                if gp >= 65_535 * 32 {
                    sentinel_m[gp & 31] += 1;
                }
            } else {
                let want = ref_logits[q * (57 * 25) + (i % 32) * 25 + w];
                worst = worst.max((actual - want).abs());
                if gp >= 65_535 * 32 {
                    valid_m[gp & 31] += 1;
                }
            }
        }
    }
    assert!(valid_m.iter().all(|&c| c > 0) && sentinel_m.iter().all(|&c| c > 0));
    assert!(worst <= PARITY_BOUND, "grid-stride GLiNER2 max diff {worst:e} > {PARITY_BOUND:e}");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gliner2_rejects_dimension_overflows_with_invalid_shape() {
    let wide_fx = Gliner2Fx::make(1, 100_000, 821);
    let wide_head = match Gliner2Head::new(Device::Cuda(0), &wide_fx.weights()) {
        Ok(h) => h,
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed("cuda"), "CUDA required: {}", e.message);
            return;
        }
        Err(e) => panic!("unexpected CUDA error: {e}"),
    };
    let mut work = Gliner2Work::default();
    let words_30k = vec![0.0f32; 30_000];
    assert_eq!(wide_head.run(&words_30k, 30_000, &[], &mut work).unwrap_err().code, INVALID_SHAPE);
    let zero_q = [TaskSpec { p_row: &[0.0], fields: &[0.0], n_fields: 1, max_instances: 0 }];
    assert_eq!(wide_head.run(&words_30k, 30_000, &zero_q, &mut work).unwrap_err().code, INVALID_SHAPE);

    let mut pos_fx = Gliner2Fx::make(1, 4, 822);
    pos_fx.pos = vec![0.01f32; 100_000];
    let pos_head = Gliner2Head::new(Device::Cuda(0), &pos_fx.weights()).unwrap();
    let fields_30k = vec![0.0f32; 30_000];
    let over_q = [TaskSpec { p_row: &[0.0], fields: &fields_30k, n_fields: 30_000, max_instances: 100_000 }];
    assert_eq!(pos_head.run(&[], 0, &over_q, &mut work).unwrap_err().code, INVALID_SHAPE);

    let shared_fields = vec![0.0f32; 32_000];
    let over_fields =
        vec![TaskSpec { p_row: &[0.0], fields: &shared_fields, n_fields: 32_000, max_instances: 0 }; 70_000];
    assert_eq!(pos_head.run(&[], 0, &over_fields, &mut work).unwrap_err().code, INVALID_SHAPE);
}
