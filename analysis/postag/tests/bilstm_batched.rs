//! The packed tagger on `turbo::cpu::lstm` (#859) at the trainer's default
//! sizes with random weights: its emissions match the f64 reference, a
//! sentence scores the same alone as in a batch, and a release timing of
//! the batched path.

mod bilstm_random;

use std::time::Instant;

use bilstm_random::{model, sentences};
use turbo::device::Device;
use turbo::device::lstm::{Lstm, Weights, Work};
use turbo_postag::neural::{BilstmPosTagger, Numerics};

fn max_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f64::max)
}

#[test]
fn packed_emissions_match_the_f64_reference() {
    for (seed, stacked, crf) in [(1, false, true), (2, true, true), (3, false, false)] {
        let m = model(seed, stacked, crf);
        let packed = BilstmPosTagger::new(m.clone());
        assert_eq!(packed.numerics(), Numerics::Packed);
        let reference = BilstmPosTagger::jvm_parity(m);
        let mut worst = 0f64;
        for sentence in sentences(seed, 24) {
            let got = packed.emissions(&sentence).unwrap();
            worst = worst.max(max_diff(&got, &reference.emissions(&sentence).unwrap()));
        }
        println!("stacked {stacked}, crf {crf}: max abs emission diff {worst:e}");
        assert!(worst < 1e-5, "stacked {stacked}: max abs diff {worst:e}");
    }
}

#[test]
fn a_sentence_scores_the_same_alone_and_in_a_batch() {
    let m = model(4, true, true);
    let batch = sentences(4, 16);
    let together = BilstmPosTagger::new(m.clone()).best_sequences(&batch).unwrap();
    // A fresh tagger per sentence, so no representation comes from the cache.
    for (sentence, seq) in batch.iter().zip(&together) {
        let alone = BilstmPosTagger::new(m.clone()).best_sequences(&[sentence]).unwrap().remove(0);
        assert_eq!(alone.outcomes(), seq.outcomes());
        let bits = |p: &[f64]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(alone.probs()), bits(seq.probs()), "{sentence:?}");
    }
}

/// 1, 32, 64 and 256 sentences per call: `cold` on a fresh tagger (every
/// word through the char LSTM), `warm` with the representations cached (the
/// sentence layers, output layer and CRF only). Medians of `BILSTM_REPS`
/// calls.
#[test]
#[ignore = "timing; run in release on an idle machine"]
fn batched_tagger_timing() {
    let reps: usize = std::env::var("BILSTM_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(15);
    for (stacked, n) in [false, true].into_iter().flat_map(|s| [1, 32, 64, 256].map(|n| (s, n))) {
        let batch = sentences(5, n);
        let words: usize = batch.iter().map(Vec::len).sum();
        let m = model(5, stacked, true);
        let (mut cold, mut warm) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            let tagger = BilstmPosTagger::new(m.clone());
            for call in [&mut cold, &mut warm] {
                let t = Instant::now();
                std::hint::black_box(tagger.best_sequences(&batch).unwrap());
                call.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        for v in [&mut cold, &mut warm] {
            v.sort_by(f64::total_cmp);
        }
        let (c, w) = (cold[reps / 2], warm[reps / 2]);
        let layers = 1 + stacked as usize;
        println!("layers {layers}, {n} sentences ({words} words): cold median {c:.3} ms, warm median {w:.3} ms");
    }
}

/// The sentence BiLSTM of `batched_tagger_timing` by itself on the CPU,
/// over rows of the same lengths: what a device's recurrence is compared
/// with (docs/receipts/bilstm-npu-860/).
#[test]
#[ignore = "timing; run in release on an idle machine"]
fn sentence_lstm_timing() {
    let (input, hidden) = (200, 128);
    let values = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|i| ((i * 7919 % 2003) as f32 / 1001.5 - 1.0) * scale).collect()
    };
    let (w, u, b) = (values(4 * hidden * input, 0.1), values(4 * hidden * hidden, 0.1), values(4 * hidden, 0.1));
    let dirs = [false, true].map(|reverse| Weights { w: &w, u: &u, b: &b, reverse });
    let lstm = Lstm::new(Device::Cpu, input, hidden, &dirs).unwrap();
    let mut work = Work::default();
    for n in [1, 32, 64, 256] {
        let mut lengths: Vec<usize> = sentences(5, n).iter().map(Vec::len).collect();
        lengths.sort_unstable_by_key(|&l| std::cmp::Reverse(l));
        let words: usize = lengths.iter().sum();
        let x = values(words * input, 0.5);
        let mut out = vec![0.0; words * lstm.width()];
        let mut ms: Vec<f64> = (0..55)
            .map(|_| {
                let t = Instant::now();
                lstm.run(&x, &lengths, std::hint::black_box(&mut out), &mut work).unwrap();
                t.elapsed().as_secs_f64() * 1e3
            })
            .skip(5)
            .collect();
        ms.sort_by(f64::total_cmp);
        println!("{n} sentences ({words} words, longest {}): sentence BiLSTM p50 {:.3} ms", lengths[0], ms[25]);
    }
}
