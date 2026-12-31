//! The heads' BiLSTM on turbo::cpu::lstm (#859) against PyTorch's LSTM
//! formula in f64, its two biases added separately, on the real-weight
//! head slice: one sequence of 1, 2 and 40 projected words. And out_project,
//! whose first layer runs once a word, against its product over each span,
//! alone and on every path that scores spans.
use super::{Dense, Heads, LastLayer, Mlp, OutputHead, PairLayer, SpanHead, Work};
use turbo::cpu::MatrixWorkers;
use turbo::head::sigmoid_f64 as sigmoid;
use turbo::safetensors::{Dtype, File};

/// The heads of the fixture, a slice of a real checkpoint.
fn fixture() -> Heads {
    let config = crate::Config {
        hidden: 16,
        projection_factor: 4,
        prompt_factor: 4,
        out_project_mlp: true,
        token_level: false,
        prompt_projection: true,
        max_width: 3,
        entity_token: 12,
        separator_token: 13,
        cls_token: 1,
        eos_token: 2,
    };
    let ec = turbo::deberta::Config {
        hidden: 32,
        heads: 2,
        intermediate: 48,
        layers: 2,
        vocabulary: 16,
        max_sequence: 32,
        position_buckets: 8,
        max_relative_positions: 32,
        layer_norm_eps: 1e-7,
    };
    Heads::load(&config, &ec, HEADS).unwrap()
}

fn token_heads() -> Heads {
    let mut heads = fixture();
    heads.hidden = 1;
    heads.head = SpanHead::Token {
        proj_token: Dense::new(&[1.0, 1.0], vec![0.0; 2], 2, 1).unwrap(),
        proj_label: Dense::new(&[1.0, 1.0], vec![0.0; 2], 2, 1).unwrap(),
        out: Box::new(Mlp {
            first: Dense::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], vec![0.0; 4], 4, 3)
                .unwrap(),
            last: Dense::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], vec![0.0; 3], 3, 4)
                .unwrap(),
        }),
    };
    heads
}

#[test]
fn token_spans_use_the_running_inside_minimum() {
    let candidates = token_heads().score_token(&[3.0, 2.0, 1.0], &[1.0], 3, &mut Work::default()).unwrap();
    let spans: Vec<(usize, usize)> = candidates.iter().map(|x| (x.start, x.end)).collect();
    let logits: Vec<f32> = candidates.iter().map(|x| x.logit).collect();
    assert_eq!(spans, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
    assert_eq!(logits, [3.0, 2.0, 1.0, 2.0, 1.0, 1.0]);
}

const HEADS: &[u8] = include_bytes!("../tests/fixtures/heads.safetensors");

/// One direction of `torch.nn.LSTM` over `x` [n, k], states in row order.
fn torch(x: &[Vec<f64>], suffix: &str) -> Vec<Vec<f64>> {
    let f = File::parse("heads", HEADS).unwrap();
    let t = |name: &str| -> Vec<f64> {
        let rank = if name.starts_with("bias") { 1 } else { 2 };
        let tensor = f.get(&format!("rnn.lstm.{name}_l0{suffix}"), Dtype::F32, rank).unwrap();
        tensor.f32s().into_iter().map(f64::from).collect()
    };
    let (wi, wh, bi, bh) = (t("weight_ih"), t("weight_hh"), t("bias_ih"), t("bias_hh"));
    let (g, k) = (bi.len(), x[0].len());
    let h = g / 4;
    let (mut state, mut cell) = (vec![0.0; h], vec![0.0; h]);
    let order: Vec<usize> = if suffix.is_empty() { (0..x.len()).collect() } else { (0..x.len()).rev().collect() };
    let mut out = vec![Vec::new(); x.len()];
    for i in order {
        let dot = |w: &[f64], v: &[f64], r: usize, n: usize| (0..n).map(|c| w[r * n + c] * v[c]).sum::<f64>();
        let gate: Vec<f64> = (0..g).map(|r| dot(&wi, &x[i], r, k) + bi[r] + dot(&wh, &state, r, h) + bh[r]).collect();
        for j in 0..h {
            cell[j] = sigmoid(gate[h + j]) * cell[j] + sigmoid(gate[j]) * gate[2 * h + j].tanh();
            state[j] = sigmoid(gate[3 * h + j]) * cell[j].tanh();
        }
        out[i] = state.clone();
    }
    out
}

#[test]
fn the_bilstm_matches_torch_at_1_2_and_40_words() {
    let heads = fixture();
    let mut seed = 7u32;
    let mut work = Work::default();
    for n in [1, 2, 40] {
        let x: Vec<f32> = (0..n * 16)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / (1 << 24) as f32 * 4.0 - 2.0
            })
            .collect();
        heads.words(&x, n, &mut work).unwrap();
        let rows: Vec<Vec<f64>> = x.chunks(16).map(|r| r.iter().map(|&v| f64::from(v)).collect()).collect();
        let (fwd, bwd) = (torch(&rows, ""), torch(&rows, "_reverse"));
        let want = fwd.iter().zip(&bwd).flat_map(|(f, b)| f.iter().chain(b).copied());
        let worst = work.words.iter().zip(want).map(|(&a, b)| (f64::from(a) - b).abs()).fold(0.0, f64::max);
        assert_eq!(work.words.len(), n * 16);
        assert!(worst < 1e-5, "{n} words: max abs diff {worst:e}");
    }
}

/// `len` values in [-2, 2).
fn values(seed: &mut u32, len: usize) -> Vec<f32> {
    let next = |_| {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*seed >> 8) as f32 / (1 << 24) as f32 * 4.0 - 2.0
    };
    (0..len).map(next).collect()
}

/// x W^T + b in f64 for one row x, W [b.len(), x.len()].
fn product(w: &[f32], b: &[f32], x: &[f64]) -> Vec<f64> {
    let row = |(w, &b): (&[f32], &f32)| w.iter().zip(x).map(|(&w, x)| f64::from(w) * x).sum::<f64>() + f64::from(b);
    w.chunks_exact(x.len()).zip(b).map(row).collect()
}

#[test]
fn a_span_adds_its_two_words_rows_to_out_projects_product() {
    let (d, words) = (6, 5);
    let spans: Vec<(usize, usize)> = (0..words).flat_map(|i| (i..words).map(move |j| (i, j))).collect();
    let mut seed = 11;
    let (starts, ends) = (values(&mut seed, words * d), values(&mut seed, words * d));
    // An MLP of 9, as GLiNER 0.2 has it, and one layer, as before it.
    for middle in [Some(9), None] {
        let n = middle.unwrap_or(d);
        let (w, b) = (values(&mut seed, n * 2 * d), values(&mut seed, n));
        let (w1, b1) = (values(&mut seed, d * n), values(&mut seed, d));
        let head = OutputHead {
            first: PairLayer::new(w.clone(), b.clone(), n, d).unwrap(),
            last: middle.map(|_| LastLayer::new(w1.clone(), b1.clone(), d, n).unwrap()),
        };
        let (mut firsts, mut lasts, mut mid, mut y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut workers = MatrixWorkers::default();
        head.first.run((&starts, &ends), words, &mut firsts, &mut lasts, &mut workers).unwrap();
        // Four labels, fewer than out_project's width, as a call has them.
        let prompts = values(&mut seed, 4 * d);
        let scorer = head.scorer(&prompts).unwrap();
        head.run(&spans, (&firsts, &lasts), &scorer, &mut mid, &mut y).unwrap();
        assert_eq!(y.len(), spans.len() * 4);
        for (&(i, j), got) in spans.iter().zip(y.as_chunks::<4>().0) {
            let x: Vec<f64> =
                starts[i * d..(i + 1) * d].iter().chain(&ends[j * d..(j + 1) * d]).map(|&v| f64::from(v)).collect();
            let mut want = product(&w, &b, &x);
            if middle.is_some() {
                want.iter_mut().for_each(|v| *v = v.max(0.0));
                want = product(&w1, &b1, &want);
            }
            let want = product(&prompts, &[0.0; 4], &want);
            let worst = got.iter().zip(&want).map(|(&a, b)| (f64::from(a) - b).abs()).fold(0.0, f64::max);
            assert!(worst < 2e-5, "words {i} to {j}, middle {middle:?}: max abs diff {worst:e}");
        }
    }
}

/// A call, the trainer's features and the stage profile all give a span the
/// start row of its first word and the end row of its last.
#[test]
fn every_path_scores_a_span_by_its_own_two_words() {
    let heads = fixture();
    let SpanHead::Marker { start, end, span } = &heads.head else { unreachable!() };
    let (d, width, words) = (heads.hidden, heads.projection.k, 7);
    let states = values(&mut 5, (2 + words) * width);
    let rows: Vec<usize> = (0..2 + words).collect();
    let (prompts, rows) = rows.split_at(2);
    let (input, trained) = heads.training(&states, width, prompts, rows, 3).unwrap();

    let (mut work, mut starts, mut ends) = (Work::default(), Vec::new(), Vec::new());
    start.run(&input.words, words, &mut work.mid, &mut starts, &mut work.workers).unwrap();
    end.run(&input.words, words, &mut work.mid, &mut ends, &mut work.workers).unwrap();
    let last = span.last.as_ref().unwrap();
    let mut want = Vec::new();
    for (&(i, j), kept) in input.pairs.iter().zip(input.spans.chunks_exact(2 * d)) {
        let own = starts[i * d..(i + 1) * d].iter().chain(&ends[(j - 1) * d..j * d]);
        let own: Vec<f32> = own.map(|v| v.max(0.0)).collect();
        assert_eq!(kept, own, "the trainer's row of words {i} to {j}");
        let own: Vec<f64> = own.into_iter().map(f64::from).collect();
        let hidden: Vec<f64> = product(&span.first.raw, &span.first.b, &own).iter().map(|v| v.max(0.0)).collect();
        want.extend(product(&input.prompts, &[0.0; 2], &product(&last.raw, &last.b, &hidden)));
    }
    assert_eq!(want.len(), 2 * (3 * words - 3));

    let mut profile = crate::StageProfile::default();
    let profiled = heads.score_profiled(&states, width, prompts, rows, 3, &mut work, &mut profile).unwrap();
    for (path, got) in [
        ("a call", heads.score(&states, width, prompts, rows, 3).unwrap()),
        ("the trainer", trained),
        ("the profile", profiled),
    ] {
        assert_eq!(got.len(), want.len(), "{path}");
        for (c, want) in got.iter().zip(&want) {
            let error = (f64::from(c.logit) - want).abs();
            assert!(error < 1e-7, "{path}, words {} to {}: {} and not {want}", c.start, c.end, c.logit);
        }
    }
}

#[test]
fn out_project_refuses_other_shapes_and_values_that_are_not_finite() {
    for (weight, bias, n, d) in [(11, 2, 2, 3), (12, 3, 2, 3), (12, 2, 3, 2), (0, 2, 2, 0), (0, 0, 0, 3)] {
        let layer = PairLayer::new(vec![1.0; weight], vec![0.0; bias], n, d);
        assert_eq!(layer.err().as_deref(), Some("gliner head shape mismatch"), "{weight} {bias} {n} {d}");
    }
    for (weight, bias, n, k) in [(5, 2, 2, 3), (6, 3, 2, 3), (0, 2, 2, 0), (0, 0, 0, 3)] {
        let layer = LastLayer::new(vec![1.0; weight], vec![0.0; bias], n, k);
        assert_eq!(layer.err().as_deref(), Some("gliner head shape mismatch"), "{weight} {bias} {n} {k}");
    }
    // A label's prompt row is as wide as out_project's output, 2 for both
    // heads here; the MLP's first layer is 3 wide, which no prompt follows.
    let one = OutputHead { first: PairLayer::new(vec![1.0; 8], vec![0.0; 2], 2, 2).unwrap(), last: None };
    let mlp = OutputHead {
        first: PairLayer::new(vec![1.0; 12], vec![0.0; 3], 3, 2).unwrap(),
        last: Some(LastLayer::new(vec![1.0; 6], vec![0.0; 2], 2, 3).unwrap()),
    };
    for head in [&one, &mlp] {
        let mlp = head.last.is_some();
        for len in [1, 3, 5] {
            let made = head.scorer(&vec![1.0; len]).map(|s| s.bias.len());
            assert_eq!(made, Err("gliner head shape mismatch".to_string()), "{len} values, MLP {mlp}");
        }
        assert_eq!(head.scorer(&[1.0; 4]).map(|s| s.bias.len()), Ok(2), "two labels, MLP {mlp}");
    }
    // The ReLU that follows would turn a NaN into 0.
    let layer = PairLayer::new(vec![1.0; 4], vec![0.0; 1], 1, 2).unwrap();
    let (mut firsts, mut lasts, mut workers) = (Vec::new(), Vec::new(), MatrixWorkers::default());
    for bad in 0..4 {
        let mut rows = [0.5; 4];
        rows[bad] = f32::NAN;
        let made = layer.run((&rows[..2], &rows[2..]), 1, &mut firsts, &mut lasts, &mut workers);
        assert_eq!(made, Err("gliner non-finite head activation".to_string()), "row value {bad}");
    }
    // Two finite rows can add up to an infinity, and the ReLU turns -inf into 0 too.
    let (mut mid, mut y) = (Vec::new(), Vec::new());
    for last in [None, Some(LastLayer::new(vec![1.0, 1.0], vec![0.5; 2], 2, 1).unwrap())] {
        let head = OutputHead { first: PairLayer::new(vec![1.0; 4], vec![0.0; 1], 1, 2).unwrap(), last };
        let mlp = head.last.is_some();
        let scorer = head.scorer(if mlp { &[1.0; 2] } else { &[1.0] }).unwrap();
        for (first, last) in [(-2.5e38, -2.5e38), (2.5e38, 2.5e38), (f32::NAN, 1.0), (1.0, f32::NAN)] {
            let made = head.run(&[(0, 0)], (&[first], &[last]), &scorer, &mut mid, &mut y);
            assert_eq!(made, Err("gliner non-finite head activation".to_string()), "{first} + {last}, MLP {mlp}");
        }
    }
    // A label's product can overflow where every span row is finite: in p W
    // (1e10 x 1e30), or only once it meets the span (2e35 x 2e4).
    for (weight, prompt, word) in [(1e30, 1e10, 1.0), (1e15, 1e20, 1e4)] {
        let head = OutputHead {
            first: PairLayer::new(vec![1.0; 4], vec![0.0; 1], 1, 2).unwrap(),
            last: Some(LastLayer::new(vec![weight; 2], vec![0.0; 2], 2, 1).unwrap()),
        };
        let scorer = head.scorer(&[prompt; 2]).unwrap();
        let made = head.run(&[(0, 0)], (&[word], &[word]), &scorer, &mut mid, &mut y);
        assert_eq!(made, Err("gliner non-finite span score".to_string()), "weights {weight}, prompt {prompt}");
    }
}
