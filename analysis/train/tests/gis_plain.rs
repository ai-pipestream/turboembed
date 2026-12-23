//! GIS training against the plain loops of `GISTrainer`: every parameter
//! after every iteration must be what those loops compute, bit for bit,
//! on one thread and on several.

use turbo_train::gis::{GisParams, Smoothing, train_model};
use turbo_train::monitor::{LogLikelihoodThresholdBreached, TrainingConfiguration};
use turbo_train::{DataIndex, Event, GisModel, IndexParams, IndexerKind, JavaString};

/// A fixed sequence of numbers.
struct Sequence(u64);

impl Sequence {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as usize
    }
}

/// Events over `outcomes` outcomes: a few predicates in nearly every
/// event, so that some have every outcome, and many rare ones; some
/// predicates twice in a context and some events several times.
fn index_of(outcomes: usize, real: bool, numbers: &mut Sequence) -> DataIndex {
    let mut events = Vec::new();
    for _ in 0..400 {
        let context: Vec<JavaString> = (0..2 + numbers.below(5))
            .map(|i| {
                let p = if i < 2 { numbers.below(3) } else { 3 + numbers.below(60) };
                JavaString::new(&format!("p{p}"))
            })
            .collect();
        let values = real.then(|| context.iter().map(|_| 0.25 + numbers.below(8) as f32 * 0.25).collect());
        let event = Event::with_values(format!("o{}", numbers.below(outcomes)), context, values).unwrap();
        for _ in 0..1 + numbers.below(3) {
            events.push(event.clone());
        }
    }
    let kind = if real { IndexerKind::OnePassRealValue } else { IndexerKind::OnePass };
    DataIndex::index(&events, &IndexParams::new(kind, 0, true)).unwrap()
}

/// `gaussianUpdate`.
fn gaussian_update(param: f64, model: f64, observed: f64, constant: f64, sigma: f64) -> f64 {
    let mut x0 = 0.0;
    for _ in 0..50 {
        let tmp = model * (constant * x0).exp();
        let f = tmp + (param + x0) / sigma - observed;
        let fp = tmp * constant + 1.0 / sigma;
        if fp == 0.0 {
            break;
        }
        let x = x0 - f / fp;
        let close = (x - x0).abs() < 0.000001;
        x0 = x;
        if close {
            break;
        }
    }
    x0
}

/// The parameters after each of `iterations` iterations, computed one
/// event, one predicate and one outcome at a time. The outcome patterns
/// are the trained model's.
fn plain(index: &DataIndex, model: &GisModel, smoothing: Smoothing, iterations: usize) -> Vec<Vec<f64>> {
    let outcomes = index.outcome_labels().len();
    let predicates = index.pred_labels().len();
    let n = index.num_unique_events();
    let mut constant = 0.0f64;
    let mut counts = vec![0.0f32; predicates * outcomes];
    for ei in 0..n {
        let values = index.values(ei);
        let len = match values {
            None => index.context(ei).len() as f64,
            Some(v) => f64::from(v[1..].iter().fold(v[0], |sum, &x| sum + x)),
        };
        if len > constant {
            constant = len;
        }
        let seen = index.seen(ei) as f32;
        for (j, &p) in index.context(ei).iter().enumerate() {
            counts[p as usize * outcomes + index.outcome(ei) as usize] += values.map_or(seen, |v| seen * v[j]);
        }
    }
    let mut starts = vec![0];
    let mut observed = Vec::new();
    for p in 0..predicates {
        for &oi in model.pattern(p) {
            let count = counts[p * outcomes + oi as usize];
            observed.push(match smoothing {
                Smoothing::Simple { observation } if count <= 0.0 => observation,
                _ => f64::from(count),
            });
        }
        starts.push(observed.len());
    }
    let mut params = vec![0.0; observed.len()];
    let mut after = Vec::new();
    for _ in 0..iterations {
        let mut expects = vec![0.0; params.len()];
        for ei in 0..n {
            let values = index.values(ei);
            let mut dist = vec![(1.0 / outcomes as f64).ln(); outcomes];
            for (j, &p) in index.context(ei).iter().enumerate() {
                let value = values.map_or(1.0, |v| f64::from(v[j]));
                for (k, &oi) in model.pattern(p as usize).iter().enumerate() {
                    dist[oi as usize] += params[starts[p as usize] + k] * value;
                }
            }
            let mut normal = 0.0;
            for d in dist.iter_mut() {
                *d = d.exp();
                normal += *d;
            }
            for d in dist.iter_mut() {
                *d /= normal;
            }
            let seen = f64::from(index.seen(ei));
            for (j, &p) in index.context(ei).iter().enumerate() {
                for (k, &oi) in model.pattern(p as usize).iter().enumerate() {
                    expects[starts[p as usize] + k] += match values {
                        Some(v) => dist[oi as usize] * f64::from(v[j]) * seen,
                        None => dist[oi as usize] * seen,
                    };
                }
            }
        }
        for i in 0..params.len() {
            params[i] += match smoothing {
                Smoothing::Gaussian { sigma } => gaussian_update(params[i], expects[i], observed[i], constant, sigma),
                _ => (observed[i].ln() - expects[i].ln()) / constant,
            };
        }
        after.push(params.clone());
    }
    after
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn training_is_the_plain_loops_bit_for_bit() {
    let mut numbers = Sequence(5);
    let mut whole_patterns = 0;
    for outcomes in [2, 7] {
        for real in [false, true] {
            let index = index_of(outcomes, real, &mut numbers);
            for smoothing in
                [Smoothing::None, Smoothing::Simple { observation: 0.1 }, Smoothing::Gaussian { sigma: 2.0 }]
            {
                for threads in [1, 2, 3, 4] {
                    let params = GisParams { iterations: 12, threads, smoothing };
                    let stop = LogLikelihoodThresholdBreached::default();
                    let mut seen = Vec::new();
                    let mut config = TrainingConfiguration::default();
                    let model =
                        train_model(&index, &params, &mut config, &stop, &mut |_, p| seen.push(bits(p))).unwrap();
                    whole_patterns +=
                        (0..model.num_predicates()).filter(|&p| model.pattern(p).len() == outcomes).count();
                    let expected = plain(&index, &model, smoothing, seen.len());
                    assert!(seen.len() > 3, "{}", seen.len());
                    for (i, (got, expected)) in seen.iter().zip(&expected).enumerate() {
                        let what = format!(
                            "iteration {}, {outcomes} outcomes, real {real}, {smoothing:?}, threads {threads}",
                            i + 1
                        );
                        assert_eq!(got, &bits(expected), "{what}");
                    }
                }
            }
        }
    }
    // Both kinds of predicate were trained: with every outcome and without.
    assert!(whole_patterns > 0);
}
