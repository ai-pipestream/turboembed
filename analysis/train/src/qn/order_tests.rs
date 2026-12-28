//! The objective and the minimizer against the plain loops they stand
//! for: every sum must come out as those loops add it, bit for bit.

use super::minimizer::{Search, UpdateInfo, constrained_trial};
use super::objective::NegLogLikelihood;
use super::*;
use crate::index::IndexerKind;

/// A fixed sequence of numbers in `[0, 1)`.
struct Sequence(u64);

impl Sequence {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }

    fn vector(&mut self, len: usize) -> Vec<f64> {
        (0..len).map(|_| self.next() * 4.0 - 2.0).collect()
    }
}

/// Events over `outcomes` outcomes and thirty predicates, some predicates
/// twice in a context and some events several times.
fn index_of(outcomes: usize, real: bool, numbers: &mut Sequence) -> DataIndex {
    let mut events = Vec::new();
    for _ in 0..90 {
        let context: Vec<JavaString> =
            (0..1 + numbers.below(6)).map(|_| JavaString::new(&format!("p{}", numbers.below(30)))).collect();
        let values = real.then(|| context.iter().map(|_| 0.25 + numbers.below(8) as f32 * 0.25).collect());
        let event = Event::with_values(format!("o{}", numbers.below(outcomes)), context, values).unwrap();
        for _ in 0..1 + numbers.below(3) {
            events.push(event.clone());
        }
    }
    let kind = if real { IndexerKind::OnePassRealValue } else { IndexerKind::OnePass };
    DataIndex::index(&events, &IndexParams::new(kind, 0, true)).unwrap()
}

/// `NegLogLikelihood.valueAt` and `gradientAt` with the L2 term, as the
/// loops of the Java code add them, reading the point where it lies.
fn plain(index: &DataIndex, l2_cost: f64, x: &[f64]) -> (f64, Vec<f64>) {
    let outcomes = index.outcome_labels().len();
    let features = index.pred_labels().len();
    let mut value = 0.0;
    let mut gradient = vec![0.0; x.len()];
    let mut sums = vec![0.0; outcomes];
    for ei in 0..index.num_unique_events() {
        let context = index.context(ei);
        let values = index.values(ei);
        for (oi, sum) in sums.iter_mut().enumerate() {
            *sum = 0.0;
            for (ai, &p) in context.iter().enumerate() {
                *sum += values.map_or(1.0, |v| f64::from(v[ai])) * x[oi * features + p as usize];
            }
        }
        let lse = log_sum_of_exps(&sums);
        let outcome = index.outcome(ei) as usize;
        let seen = f64::from(index.seen(ei));
        value -= (sums[outcome] - lse) * seen;
        for (oi, &sum) in sums.iter().enumerate() {
            let probability = (sum - lse).exp();
            let empirical = if outcome == oi { 1.0 } else { 0.0 };
            for (ai, &p) in context.iter().enumerate() {
                let v = values.map_or(1.0, |v| f64::from(v[ai]));
                gradient[oi * features + p as usize] += v * (probability - empirical) * seen;
            }
        }
    }
    if l2_cost > 0.0 {
        value += l2_cost * inner_product(x, x);
        for (g, &xi) in gradient.iter_mut().zip(x) {
            *g += 2.0 * l2_cost * xi;
        }
    }
    (value, gradient)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn the_objective_is_the_plain_loops_bit_for_bit() {
    let mut numbers = Sequence(7);
    // Outcome counts on both sides of the exact-count loops, and counts
    // that leave the threads uneven shares.
    for outcomes in [2, 3, 5, 8, 9, 23] {
        for real in [false, true] {
            let index = index_of(outcomes, real, &mut numbers);
            for l2_cost in [0.0, 0.1] {
                for threads in [1, 2, 3, 4] {
                    let params = QnParams { threads, l2_cost, ..QnParams::default() };
                    let function = NegLogLikelihood::new(&index, &params);
                    let mut scratch = vec![0.0; function.scratch()];
                    let mut gradient = vec![f64::NAN; function.dimension];
                    // The origin, then points that reuse the scratch.
                    let mut x = vec![0.0; function.dimension];
                    for _ in 0..3 {
                        let (value, expected) = plain(&index, l2_cost, &x);
                        let what = format!("{outcomes} outcomes, real {real}, L2 {l2_cost}, threads {threads}");
                        assert_eq!(function.value_at(&x, &mut scratch).unwrap().to_bits(), value.to_bits(), "{what}");
                        function.gradient_at(&x, &mut scratch, &mut gradient).unwrap();
                        assert_eq!(bits(&gradient), bits(&expected), "{what}");
                        x = numbers.vector(function.dimension);
                    }
                }
            }
        }
    }
}

/// `computeDirection` with a pass per inner product and per update.
fn plain_direction(u: &UpdateInfo, k: usize, direction: &mut [f64]) {
    let mut alpha = vec![0.0; k];
    for i in (0..k).rev() {
        alpha[i] = u.rho[i] * inner_product(&u.s[u.slot[i]], direction);
        for (d, &yj) in direction.iter_mut().zip(&u.y[u.slot[i]]) {
            *d -= alpha[i] * yj;
        }
    }
    for (i, &alpha) in alpha.iter().enumerate() {
        let beta = u.rho[i] * inner_product(&u.y[u.slot[i]], direction);
        for (d, &sj) in direction.iter_mut().zip(&u.s[u.slot[i]]) {
            *d += sj * (alpha - beta);
        }
    }
    for d in direction.iter_mut() {
        *d = -*d;
    }
}

fn search(numbers: &mut Sequence, dimension: usize) -> Search {
    Search {
        step_size: 1.0,
        value_at_curr: 0.0,
        value_at_next: 0.0,
        grad_at_curr: numbers.vector(dimension),
        grad_at_next: numbers.vector(dimension),
        pseudo_grad: numbers.vector(dimension),
        curr_point: numbers.vector(dimension),
        next_point: numbers.vector(dimension),
        sign: numbers.vector(dimension),
        fct_eval_count: 0,
    }
}

#[test]
fn the_direction_is_the_two_loop_recursion_bit_for_bit() {
    let mut numbers = Sequence(11);
    let dimension = 13;
    let mut updates = UpdateInfo::new(3, dimension);
    // None kept, some kept, all kept, then discards that alias slots.
    for kept in 0..7usize {
        let gradient = numbers.vector(dimension);
        let mut expected = gradient.clone();
        plain_direction(&updates, kept.min(3), &mut expected);
        let mut direction = gradient;
        updates.direction(&mut direction);
        assert_eq!(bits(&direction), bits(&expected), "{kept} corrections");
        updates.update(&search(&mut numbers, dimension));
    }
}

#[test]
fn a_constrained_trial_is_the_four_passes_bit_for_bit() {
    let mut numbers = Sequence(13);
    let dimension = 40;
    for step in [1.0, 0.5, 0.03125] {
        let mut s = search(&mut numbers, dimension);
        // Coordinates at zero and coordinates the step stops at zero.
        s.next_point[3] = 0.0;
        s.sign[5] = 0.0;
        let direction = numbers.vector(dimension);
        let mut next = vec![f64::NAN; dimension];
        let (norm, dir_gradient) = constrained_trial(&s, &direction, step, &mut next);

        let mut expected: Vec<f64> = s.next_point.iter().zip(&direction).map(|(&x, &d)| x + d * step).collect();
        for (n, &sign) in expected.iter_mut().zip(&s.sign) {
            if *n * sign <= 0.0 {
                *n = 0.0;
            }
        }
        let mut product = 0.0;
        for ((&n, &x), &pg) in expected.iter().zip(&s.next_point).zip(&s.pseudo_grad) {
            product += (n - x) * pg;
        }
        assert!(expected.contains(&0.0));
        assert_eq!(bits(&next), bits(&expected));
        assert_eq!(norm.to_bits(), l1_norm(&expected).to_bits());
        assert_eq!(dir_gradient.to_bits(), product.to_bits());
    }
}
