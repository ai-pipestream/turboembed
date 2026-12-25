//! `turbo::device::gliner::GlinerHead` F32 parity (`<= 1e-4`), threshold
//! compaction (including overflow retry and `threshold == 0.5`), edge shapes
//! (`0` words/spans, `1`-word text, max-width spans, prime widths), and
//! weight/input/device refusals (`#2924`).

use turbo::cpu::lstm as cpu_lstm;
use turbo::device::Device;
#[cfg(any(feature = "cuda", feature = "levelzero"))]
use turbo::device::gliner::Work;
use turbo::device::gliner::{GlinerHead, GlinerWeights, LinearWeights, PromptWeights, SpanWeights};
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

    fn as_weights(&self) -> LinearWeights<'_> {
        LinearWeights { weight: &self.w, bias: &self.b, out_dim: self.out_dim, in_dim: self.in_dim }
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

struct Fixture {
    enc: usize,
    d: usize,
    proj: OwnedLinear,
    prompt0: OwnedLinear,
    prompt1: OwnedLinear,
    wf: Vec<f32>,
    uf: Vec<f32>,
    bf: Vec<f32>,
    wr: Vec<f32>,
    ur: Vec<f32>,
    br: Vec<f32>,
    s0: OwnedLinear,
    s1: OwnedLinear,
    e0: OwnedLinear,
    e1: OwnedLinear,
    out_mlp0: OwnedLinear,
    out_mlp1: OwnedLinear,
    out_lin: OwnedLinear,
    tok_p: OwnedLinear,
    lbl_p: OwnedLinear,
    tok_m0: OwnedLinear,
    tok_m1: OwnedLinear,
}

impl Fixture {
    fn make(enc: usize, d: usize, inter: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let h = d / 2;
        Self {
            enc,
            d,
            proj: OwnedLinear::new(&mut rng, d, enc, 0.18),
            prompt0: OwnedLinear::new(&mut rng, inter, d, 0.18),
            prompt1: OwnedLinear::new(&mut rng, d, inter, 0.18),
            wf: rng.vec(4 * h * d, 0.15),
            uf: rng.vec(4 * h * h, 0.15),
            bf: rng.vec(4 * h, 0.08),
            wr: rng.vec(4 * h * d, 0.15),
            ur: rng.vec(4 * h * h, 0.15),
            br: rng.vec(4 * h, 0.08),
            s0: OwnedLinear::new(&mut rng, inter, d, 0.18),
            s1: OwnedLinear::new(&mut rng, d, inter, 0.18),
            e0: OwnedLinear::new(&mut rng, inter, d, 0.18),
            e1: OwnedLinear::new(&mut rng, d, inter, 0.18),
            out_mlp0: OwnedLinear::new(&mut rng, inter, 2 * d, 0.18),
            out_mlp1: OwnedLinear::new(&mut rng, d, inter, 0.18),
            out_lin: OwnedLinear::new(&mut rng, d, 2 * d, 0.18),
            tok_p: OwnedLinear::new(&mut rng, 2 * d, d, 0.18),
            lbl_p: OwnedLinear::new(&mut rng, 2 * d, d, 0.18),
            tok_m0: OwnedLinear::new(&mut rng, 4 * d, 3 * d, 0.15),
            tok_m1: OwnedLinear::new(&mut rng, 3, 4 * d, 0.25),
        }
    }

    fn dirs(&self) -> [cpu_lstm::Weights<'_>; 2] {
        [
            cpu_lstm::Weights { w: &self.wf, u: &self.uf, b: &self.bf, reverse: false },
            cpu_lstm::Weights { w: &self.wr, u: &self.ur, b: &self.br, reverse: true },
        ]
    }

    fn weights(&self, prompt_mlp: bool, mode: u8) -> GlinerWeights<'_> {
        let [lstm_fwd, lstm_rev] = self.dirs();
        let prompt = if prompt_mlp {
            PromptWeights::Mlp { first: self.prompt0.as_weights(), last: self.prompt1.as_weights() }
        } else {
            PromptWeights::Identity
        };
        let span = match mode {
            0 => SpanWeights::Marker {
                start_first: self.s0.as_weights(),
                start_last: self.s1.as_weights(),
                end_first: self.e0.as_weights(),
                end_last: self.e1.as_weights(),
                out_first: self.out_mlp0.as_weights(),
                out_last: Some(self.out_mlp1.as_weights()),
            },
            1 => SpanWeights::Marker {
                start_first: self.s0.as_weights(),
                start_last: self.s1.as_weights(),
                end_first: self.e0.as_weights(),
                end_last: self.e1.as_weights(),
                out_first: self.out_lin.as_weights(),
                out_last: None,
            },
            _ => SpanWeights::Token {
                proj_token: self.tok_p.as_weights(),
                proj_label: self.lbl_p.as_weights(),
                out_first: self.tok_m0.as_weights(),
                out_last: self.tok_m1.as_weights(),
            },
        };
        GlinerWeights {
            enc_hidden: self.enc,
            hidden: self.d,
            projection: self.proj.as_weights(),
            prompt,
            lstm_fwd,
            lstm_rev,
            span,
        }
    }

    #[cfg(any(feature = "cuda", feature = "levelzero"))]
    fn cpu_reference(
        &self,
        prompt_mlp: bool,
        mode: u8,
        states: &[f32],
        n_labels: usize,
        n_words: usize,
        pairs: &[i32],
    ) -> (Vec<f32>, Vec<f32>) {
        let d = self.d;
        let projected = self.proj.apply_rows(states, n_labels + n_words, false);
        let prompts = if prompt_mlp {
            let mid = self.prompt0.apply_rows(&projected[..n_labels * d], n_labels, true);
            self.prompt1.apply_rows(&mid, n_labels, false)
        } else {
            projected[..n_labels * d].to_vec()
        };
        let mut words = vec![0.0f32; n_words * d];
        if n_words > 0 {
            let lstm = cpu_lstm::Lstm::new(d, d / 2, &self.dirs()).unwrap();
            lstm.run(&projected[n_labels * d..], &[n_words], &mut words, &mut cpu_lstm::Work::default()).unwrap();
        }
        let num_spans = pairs.len() / 2;
        let mut logits = Vec::with_capacity(num_spans * n_labels);
        if mode < 2 {
            let starts = self.s1.apply_rows(&self.s0.apply_rows(&words, n_words, true), n_words, true);
            let ends = self.e1.apply_rows(&self.e0.apply_rows(&words, n_words, true), n_words, true);
            for &[p0, p1] in pairs.as_chunks::<2>().0 {
                let (s, e) = (p0 as usize, p1 as usize);
                let mut cat = Vec::with_capacity(2 * d);
                cat.extend_from_slice(&starts[s * d..(s + 1) * d]);
                cat.extend_from_slice(&ends[e * d..(e + 1) * d]);
                let span_rep = if mode == 0 {
                    let mid = self.out_mlp0.apply_rows(&cat, 1, true);
                    self.out_mlp1.apply_rows(&mid, 1, false)
                } else {
                    self.out_lin.apply_rows(&cat, 1, false)
                };
                for l in 0..n_labels {
                    let pr = &prompts[l * d..(l + 1) * d];
                    logits.push(span_rep.iter().zip(pr).map(|(a, b)| a * b).sum());
                }
            }
        } else {
            let tok = self.tok_p.apply_rows(&words, n_words, false);
            let lbl = self.lbl_p.apply_rows(&prompts, n_labels, false);
            let mut feat = Vec::with_capacity(n_words * n_labels * 3 * d);
            for i in 0..n_words {
                let t = &tok[i * 2 * d..(i + 1) * 2 * d];
                for l in 0..n_labels {
                    let p = &lbl[l * 2 * d..(l + 1) * 2 * d];
                    feat.extend_from_slice(&t[..d]);
                    feat.extend_from_slice(&p[..d]);
                    feat.extend(t[d..].iter().zip(&p[d..]).map(|(a, b)| a * b));
                }
            }
            let tok_scores = self.tok_m1.apply_rows(
                &self.tok_m0.apply_rows(&feat, n_words * n_labels, true),
                n_words * n_labels,
                false,
            );
            for &[p0, p1] in pairs.as_chunks::<2>().0 {
                let (s, e) = (p0 as usize, p1 as usize);
                for l in 0..n_labels {
                    let st = tok_scores[(s * n_labels + l) * 3];
                    let en = tok_scores[(e * n_labels + l) * 3 + 1];
                    let ins = (s..=e).map(|t| tok_scores[(t * n_labels + l) * 3 + 2]).fold(f32::INFINITY, f32::min);
                    logits.push(st.min(en).min(ins));
                }
            }
        }
        let scores = logits.iter().map(|&x| sigmoid(x)).collect();
        (logits, scores)
    }
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
fn span_pairs(n_words: usize, max_width: usize) -> Vec<i32> {
    let mut out = Vec::new();
    for i in 0..n_words {
        for j in i..n_words.min(i + max_width) {
            out.push(i as i32);
            out.push(j as i32);
        }
    }
    out
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
fn device_or_skip(dev: Device, backend: &str) -> Option<Device> {
    let fx = Fixture::make(8, 8, 12, 1);
    match GlinerHead::new(dev, &fx.weights(true, 0)) {
        Ok(_) => Some(dev),
        Err(e) if e.code == DEVICE_NOT_FOUND => {
            assert!(turbo_pins::device_skip_allowed(backend), "{backend} required: {}", e.message);
            None
        }
        Err(e) => panic!("unexpected {backend} probe error: {e}"),
    }
}

#[test]
fn unsupported_devices_and_invalid_weights_are_refused() {
    let mut fx = Fixture::make(12, 8, 16, 7);
    for dev in [Device::Cpu, Device::Metal(0)] {
        assert_eq!(GlinerHead::new(dev, &fx.weights(true, 0)).err().unwrap().code, UNSUPPORTED);
    }
    #[cfg(not(feature = "cuda"))]
    assert_eq!(GlinerHead::new(Device::Cuda(0), &fx.weights(true, 0)).err().unwrap().code, UNSUPPORTED);
    #[cfg(not(feature = "levelzero"))]
    assert_eq!(GlinerHead::new(Device::LevelZero(0), &fx.weights(true, 0)).err().unwrap().code, UNSUPPORTED);

    fx.s0.w[3] = f32::NAN;
    assert_eq!(GlinerHead::new(Device::Cpu, &fx.weights(true, 0)).err().unwrap().code, INVALID_ARGUMENT);
    fx.s0.w[3] = 0.0;
    let mut odd = fx.weights(true, 0);
    odd.hidden = 7;
    assert_eq!(GlinerHead::new(Device::Cpu, &odd).err().unwrap().code, INVALID_SHAPE);
}

#[cfg(any(feature = "cuda", feature = "levelzero"))]
fn check_gliner_modes_edges_compaction_and_refusals(dev: Device, missing: Device, backend: &str) {
    let Some(dev) = device_or_skip(dev, backend) else { return };
    let mut work = Work::default();
    let mut worst_logit = 0.0f32;
    let mut worst_score = 0.0f32;

    for &(enc, d, inter) in &[(37, 34, 70), (64, 64, 128)] {
        let fx = Fixture::make(enc, d, inter, (enc + d) as u64);
        for (prompt_mlp, mode) in [(true, 0u8), (false, 1u8), (true, 2u8)] {
            let head = GlinerHead::new(dev, &fx.weights(prompt_mlp, mode)).unwrap();
            assert_eq!((head.device(), head.enc_hidden(), head.hidden()), (dev, enc, d));
            for &(n_labels, n_words, max_w) in &[(0, 5, 4), (4, 0, 4), (1, 1, 12), (5, 19, 12), (17, 48, 12)] {
                let states = Rng(900 + (n_labels * 31 + n_words) as u64).vec((n_labels + n_words) * enc, 1.1);
                let pairs = span_pairs(n_words, max_w);
                let total = (pairs.len() / 2) * n_labels;
                let (want_l, want_s) = fx.cpu_reference(prompt_mlp, mode, &states, n_labels, n_words, &pairs);
                let (mut got_l, mut got_s) = (vec![0.0f32; total], vec![0.0f32; total]);
                head.score_all(&states, n_labels, n_words, &pairs, &mut got_l, &mut got_s, &mut work).unwrap();
                for i in 0..total {
                    worst_logit = worst_logit.max((got_l[i] - want_l[i]).abs());
                    worst_score = worst_score.max((got_s[i] - want_s[i]).abs());
                }

                // Threshold compaction including 0.01 (triggers >1024 overflow retry on 48w x 17l) and 0.5.
                for threshold in [0.01f32, 0.5, 0.85] {
                    let compact =
                        head.score_threshold(&states, n_labels, n_words, &pairs, threshold, &mut work).unwrap();
                    let mut got_map: Vec<_> = compact.iter().map(|c| (c.span_idx, c.label, c.logit, c.score)).collect();
                    got_map.sort_by_key(|c| (c.0, c.1));
                    let mut want_keys = Vec::new();
                    for idx in 0..total {
                        let (l, s) = (got_l[idx], got_s[idx]);
                        if s > threshold || (threshold == 0.5 && l > 0.0 && s >= 0.5) {
                            want_keys.push(((idx / n_labels) as i32, (idx % n_labels) as i32));
                        }
                    }
                    let got_keys: Vec<_> = got_map.iter().map(|c| (c.0, c.1)).collect();
                    assert_eq!(got_keys, want_keys, "mode={mode} labels={n_labels} words={n_words} thr={threshold}");
                }
            }
        }
    }
    assert!(worst_logit <= PARITY_BOUND, "max logit diff {worst_logit:e} > {PARITY_BOUND:e}");
    assert!(worst_score <= PARITY_BOUND, "max score diff {worst_score:e} > {PARITY_BOUND:e}");

    // Refusals: absent ordinal, bad shapes/spans/thresholds, and non-finite input states.
    let fx = Fixture::make(8, 8, 16, 42);
    assert_eq!(GlinerHead::new(missing, &fx.weights(true, 0)).err().unwrap().code, DEVICE_NOT_FOUND);
    let head = GlinerHead::new(dev, &fx.weights(true, 0)).unwrap();
    let mut out_l = [0.0f32; 2];
    let mut out_s = [0.0f32; 2];
    assert_eq!(
        head.score_all(&[0.0; 15], 1, 1, &[0, 0], &mut out_l[..1], &mut out_s[..1], &mut work).unwrap_err().code,
        INVALID_SHAPE
    );
    assert_eq!(
        head.score_all(&[0.0; 16], 1, 1, &[0, 1], &mut out_l[..1], &mut out_s[..1], &mut work).unwrap_err().code,
        INVALID_ARGUMENT
    );
    assert_eq!(head.score_threshold(&[0.0; 16], 1, 1, &[0, 0], 1.5, &mut work).unwrap_err().code, INVALID_ARGUMENT);

    let mut bad_states = vec![0.25f32; 24];
    bad_states[9] = f32::NAN;
    assert_eq!(
        head.score_all(&bad_states, 1, 2, &[0, 1], &mut out_l[..1], &mut out_s[..1], &mut work).unwrap_err().code,
        INVALID_ARGUMENT
    );
    assert_eq!(head.score_threshold(&bad_states, 1, 2, &[0, 1], 0.5, &mut work).unwrap_err().code, INVALID_ARGUMENT);

    let mut overflow_fx = Fixture::make(8, 8, 16, 43);
    overflow_fx.proj.w.fill(2e20);
    let overflow_head = GlinerHead::new(dev, &overflow_fx.weights(true, 0)).unwrap();
    let finite_big = vec![2e20f32; 16];
    assert_eq!(
        overflow_head
            .score_all(&finite_big, 1, 1, &[0, 0], &mut out_l[..1], &mut out_s[..1], &mut work)
            .unwrap_err()
            .code,
        INVALID_ARGUMENT
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gliner_modes_edges_compaction_and_refusals_match_reference() {
    check_gliner_modes_edges_compaction_and_refusals(Device::Cuda(0), Device::Cuda(99), "cuda");
}

#[cfg(feature = "levelzero")]
#[test]
fn levelzero_gliner_modes_edges_compaction_and_refusals_match_reference() {
    check_gliner_modes_edges_compaction_and_refusals(Device::LevelZero(0), Device::LevelZero(99), "levelzero");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gliner_grid_stride_pair_tiles_match_cpu_across_all_warps() {
    let Some(dev) = device_or_skip(Device::Cuda(0), "cuda") else { return };
    let fx = Fixture::make(8, 8, 16, 701);
    let head = GlinerHead::new(dev, &fx.weights(true, 0)).unwrap();
    let (n_labels, n_words) = (2usize, 24usize);
    let states = Rng(702).vec((n_labels + n_words) * 8, 1.0);
    let unique_pairs = span_pairs(n_words, n_words);
    let n_unique = unique_pairs.len() / 2;
    let (ref_l, ref_s) = fx.cpu_reference(true, 0, &states, n_labels, n_words, &unique_pairs);

    // 2,100,037 pairs -> 65,627 pair tiles (> gridDim.y cap 65,535), forcing multi-tile grid-stride loops.
    let num_pairs = 2_100_037usize;
    let mut pairs = Vec::with_capacity(num_pairs * 2);
    let mut map_idx = Vec::with_capacity(num_pairs);
    for gp in 0..num_pairs {
        let u = (gp * 131 + (gp / 32) * 17) % n_unique;
        map_idx.push(u);
        pairs.push(unique_pairs[u * 2]);
        pairs.push(unique_pairs[u * 2 + 1]);
    }
    let (mut got_l, mut got_s) = (vec![0.0f32; num_pairs * n_labels], vec![0.0f32; num_pairs * n_labels]);
    let mut work = Work::default();
    head.score_all(&states, n_labels, n_words, &pairs, &mut got_l, &mut got_s, &mut work).unwrap();

    let mut seen_second_iter_m = [0usize; 32];
    let mut worst = 0.0f32;
    for (gp, &u) in map_idx.iter().enumerate() {
        if gp >= 65_535 * 32 {
            seen_second_iter_m[gp & 31] += 1;
        }
        for l in 0..n_labels {
            worst = worst.max((got_l[gp * n_labels + l] - ref_l[u * n_labels + l]).abs());
            worst = worst.max((got_s[gp * n_labels + l] - ref_s[u * n_labels + l]).abs());
        }
    }
    assert!(seen_second_iter_m.iter().all(|&c| c > 0), "all warp lanes m=0..31 must run in second pt iteration");
    assert!(worst <= PARITY_BOUND, "grid-stride GLiNER max diff {worst:e} > {PARITY_BOUND:e}");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_gliner_rejects_dimension_overflows_with_invalid_shape() {
    let Some(dev) = device_or_skip(Device::Cuda(0), "cuda") else { return };
    let fx = Fixture::make(1, 8, 16, 709);
    let tok_head = GlinerHead::new(dev, &fx.weights(true, 2)).unwrap();
    let mut work = Work::default();
    let states = vec![0.05f32; 100_000];
    assert_eq!(
        tok_head.score_all(&states, 50_000, 50_000, &[], &mut [], &mut [], &mut work).unwrap_err().code,
        INVALID_SHAPE
    );
    assert_eq!(tok_head.score_threshold(&states, 50_000, 50_000, &[], 0.5, &mut work).unwrap_err().code, INVALID_SHAPE);

    let half_over = (i32::MAX as usize) / 2 + 2;
    assert_eq!(
        tok_head.score_all(&[], half_over, half_over, &[], &mut [], &mut [], &mut work).unwrap_err().code,
        INVALID_SHAPE
    );
    assert_eq!(tok_head.score_threshold(&[], usize::MAX, 1, &[], 0.5, &mut work).unwrap_err().code, INVALID_SHAPE);
}
