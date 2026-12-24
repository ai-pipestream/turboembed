//! The linear-chain CRF decode in plain f64, the default numerics' host
//! side: Viterbi by max-plus and the marginals by forward-backward, on
//! probabilities scaled at each step, or in log space where the scores of a
//! sentence spread too far for that. [`CrfScorer`](super::CrfScorer) gives the JVM's bits by summing
//! exactly and is the opt-in parity path; this one rounds each sum as it
//! goes, so it can pick another path only where two paths' scores are
//! within rounding of each other, and runs far faster.
//!
//! Rounding grows with the size of the scores: a path's score is a sum of
//! `steps + 1` terms, each rounded to its own magnitude, and with weights
//! near `1e300` or `f64::MAX` the plain sums lose every digit or overflow.
//! [`trusted`] says when they cannot; the caller decodes with the exact
//! scorer otherwise.

/// The largest bound on a path's absolute score ([`trusted`]) decoded in
/// plain f64: its rounding then stays near `1e6 * f64::EPSILON`, about
/// `2e-10` in log space.
const TRUSTED_BOUND: f64 = 1e6;

/// The widest [`spread`] of a sentence's weights and emissions whose
/// marginals [`scaled`] computes. A state's share of its step is at least
/// `exp(-SCALED_SPREAD)` divided by the square of the tag count, forward and
/// backward, so a product of the two stays far above f64's smallest normal
/// number (`exp(-708)`) and no path that counts is lost.
const SCALED_SPREAD: f64 = 300.0;

/// The largest absolute value of `rows`, for [`trusted`]; infinite if one
/// is `NaN`.
pub(crate) fn magnitude<'a>(rows: impl IntoIterator<Item = &'a [f64]>) -> f64 {
    rows.into_iter().flatten().fold(0.0, |m: f64, &x| if x.is_nan() { f64::INFINITY } else { m.max(x.abs()) })
}

/// Whether the plain decode is trusted for `emissions`, given `weights`,
/// the [`magnitude`] of the transition, start and end weights: every
/// path's score is bounded by `(steps + 1) * (weights + emissions)`, and
/// that bound must be finite and at most [`TRUSTED_BOUND`].
pub(crate) fn trusted(emissions: &[Vec<f64>], weights: f64) -> bool {
    let bound = (emissions.len() as f64 + 1.0) * (weights + magnitude(emissions.iter().map(Vec::as_slice)));
    bound <= TRUSTED_BOUND
}

/// `log(sum(exp(v)))` over `v`, from its maximum.
fn log_sum_exp(v: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = v.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + v.map(|x| (x - max).exp()).sum::<f64>().ln()
}

/// The highest-scoring tag sequence; a tie goes to the lower tag index, as
/// in [`CrfScorer::viterbi`](super::CrfScorer::viterbi). The dimensions
/// are the caller's to check.
pub(crate) fn viterbi(emissions: &[Vec<f64>], transitions: &[Vec<f64>], start: &[f64], end: &[f64]) -> Vec<usize> {
    let (steps, tags) = (emissions.len(), start.len());
    if steps == 0 {
        return Vec::new();
    }
    // The best score of a path to each tag of each step. A step takes one
    // previous tag at a time and keeps only the larger sum, so its loop
    // over the next tags runs on vectors.
    let mut best = vec![0.0f64; steps * tags];
    for ((b, s), e) in best.iter_mut().zip(start).zip(&emissions[0]) {
        *b = s + e;
    }
    for (t, row) in emissions.iter().enumerate().skip(1) {
        let (before, after) = best.split_at_mut(t * tags);
        let (before, after) = (&before[(t - 1) * tags..], &mut after[..tags]);
        after.fill(f64::NEG_INFINITY);
        for (p, weights) in before.iter().zip(transitions) {
            for (b, w) in after.iter_mut().zip(weights) {
                let s = p + w;
                *b = if s > *b { s } else { *b };
            }
        }
        for (b, e) in after.iter_mut().zip(row) {
            *b += e;
        }
    }
    // Which previous tag gave a sum is worked out again for the one tag of
    // each step that is on the best path.
    let mut path = vec![0usize; steps];
    path[steps - 1] = first_largest(best[(steps - 1) * tags..].iter().zip(end).map(|(b, e)| b + e));
    for t in (1..steps).rev() {
        let next = path[t];
        let before = best[(t - 1) * tags..t * tags].iter().zip(transitions);
        path[t - 1] = first_largest(before.map(|(b, weights)| b + weights[next]));
    }
    path
}

/// The index of the largest of `v`, the lowest of equal ones.
fn first_largest(v: impl Iterator<Item = f64>) -> usize {
    let mut largest = (0, f64::NEG_INFINITY);
    for (i, x) in v.enumerate() {
        if x > largest.1 {
            largest = (i, x);
        }
    }
    largest.0
}

/// `P(y_t = k | x)` for every token and tag, as
/// [`CrfScorer::marginals`](super::CrfScorer::marginals) defines them.
pub(crate) fn marginals(emissions: &[Vec<f64>], transitions: &[Vec<f64>], start: &[f64], end: &[f64]) -> Vec<Vec<f64>> {
    if emissions.is_empty() {
        return Vec::new();
    }
    // A sentence of one word makes no transition.
    let transitions = if emissions.len() == 1 { &[] } else { transitions };
    let weights = spread(transitions.iter().flatten()).max(spread(start)).max(spread(end));
    let emitted = emissions.iter().map(spread).fold(0.0, f64::max);
    if weights + emitted <= SCALED_SPREAD {
        scaled(emissions, transitions, start, end)
    } else {
        log_space(emissions, transitions, start, end)
    }
}

/// The largest of `v` less its smallest.
fn spread<'a>(v: impl IntoIterator<Item = &'a f64>) -> f64 {
    let (low, high) = v.into_iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| (l.min(x), h.max(x)));
    high - low
}

/// `exp(v - max(v))`: weights as factors of at most 1.
fn factors<'a>(v: impl Iterator<Item = &'a f64> + Clone) -> Vec<f64> {
    let max = v.clone().copied().fold(f64::NEG_INFINITY, f64::max);
    v.map(|x| (x - max).exp()).collect()
}

/// Divides `v` by its sum.
fn normalize(v: &mut [f64]) {
    let sum: f64 = v.iter().sum();
    v.iter_mut().for_each(|x| *x /= sum);
}

/// `out[k] = sum over j of x[j] * m[j][k]` for the row-major square `m`,
/// one row at a time so the loop over `k` runs on vectors.
fn times(x: &[f64], m: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (x, row) in x.iter().zip(m.chunks_exact(out.len())) {
        for (o, w) in out.iter_mut().zip(row) {
            *o += x * w;
        }
    }
}

/// The marginals by forward-backward on probabilities, each step's states
/// divided by their sum. A constant factor of a step's states, or of all the
/// transitions, is the same for every tag and cancels in the last division,
/// so weights enter as [`factors`].
fn scaled(emissions: &[Vec<f64>], transitions: &[Vec<f64>], start: &[f64], end: &[f64]) -> Vec<Vec<f64>> {
    let (steps, tags) = (emissions.len(), start.len());
    let to_next = factors(transitions.iter().flatten());
    let to_previous: Vec<f64> = (0..to_next.len()).map(|i| to_next[i % tags * tags + i / tags]).collect();
    let emitted: Vec<Vec<f64>> = emissions.iter().map(|row| factors(row.iter())).collect();

    let mut out: Vec<Vec<f64>> = Vec::with_capacity(steps);
    for (t, row) in emitted.iter().enumerate() {
        let mut state = match t {
            0 => factors(start.iter()),
            _ => {
                let mut state = vec![0.0f64; tags];
                times(&out[t - 1], &to_next, &mut state);
                state
            }
        };
        state.iter_mut().zip(row).for_each(|(s, e)| *s *= e);
        normalize(&mut state);
        out.push(state);
    }

    let mut behind = factors(end.iter());
    for t in (0..steps).rev() {
        out[t].iter_mut().zip(&behind).for_each(|(p, b)| *p *= b);
        normalize(&mut out[t]);
        if t == 0 {
            break;
        }
        let ahead: Vec<f64> = behind.iter().zip(&emitted[t]).map(|(b, e)| b * e).collect();
        times(&ahead, &to_previous, &mut behind);
        normalize(&mut behind);
    }
    out
}

/// The marginals by forward-backward on log probabilities, which holds any
/// spread [`trusted`] lets through.
fn log_space(emissions: &[Vec<f64>], transitions: &[Vec<f64>], start: &[f64], end: &[f64]) -> Vec<Vec<f64>> {
    let (steps, tags) = (emissions.len(), start.len());
    let mut alpha = vec![vec![0.0f64; tags]; steps];
    for j in 0..tags {
        alpha[0][j] = start[j] + emissions[0][j];
    }
    for t in 1..steps {
        for k in 0..tags {
            let a = &alpha[t - 1];
            alpha[t][k] = emissions[t][k] + log_sum_exp((0..tags).map(|j| a[j] + transitions[j][k]));
        }
    }
    let mut beta = vec![vec![0.0f64; tags]; steps];
    beta[steps - 1].copy_from_slice(end);
    for t in (0..steps - 1).rev() {
        for j in 0..tags {
            let (e, b) = (&emissions[t + 1], &beta[t + 1]);
            beta[t][j] = log_sum_exp((0..tags).map(|k| transitions[j][k] + e[k] + b[k]));
        }
    }
    let z = log_sum_exp((0..tags).map(|j| alpha[steps - 1][j] + end[j]));
    alpha.iter().zip(&beta).map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a + b - z).exp()).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::super::CrfScorer;
    use super::*;
    use crate::neural::JavaRng;

    fn random(rng: &mut JavaRng, rows: usize, cols: usize, scale: f64) -> Vec<Vec<f64>> {
        (0..rows).map(|_| (0..cols).map(|_| (rng.next_double() * 2.0 - 1.0) * scale).collect()).collect()
    }

    #[test]
    fn plain_decode_agrees_with_the_exact_scorer() {
        let mut rng = JavaRng::new(206);
        for (steps, tags) in [(1, 1), (1, 5), (2, 3), (7, 17), (40, 17), (3, 50)] {
            let e = random(&mut rng, steps, tags, 4.0);
            let tr = random(&mut rng, tags, tags, 2.0);
            let (st, en) = (random(&mut rng, 1, tags, 1.0).remove(0), random(&mut rng, 1, tags, 1.0).remove(0));
            assert_eq!(viterbi(&e, &tr, &st, &en), CrfScorer::viterbi(&e, &tr, &st, &en).unwrap(), "{steps}x{tags}");
            let exact = CrfScorer::marginals(&e, &tr, &st, &en).unwrap();
            for (p, q) in marginals(&e, &tr, &st, &en).iter().flatten().zip(exact.iter().flatten()) {
                assert!((p - q).abs() < 1e-12, "{steps}x{tags}: {p} against {q}");
            }
        }
        assert!(viterbi(&[], &[], &[], &[]).is_empty() && marginals(&[], &[], &[], &[]).is_empty());
    }

    #[test]
    fn marginals_agree_with_the_exact_scorer_on_both_sides_of_the_scaled_spread() {
        let mut rng = JavaRng::new(4847);
        // Emissions and transitions reach `scale` either way, so a sentence
        // spreads over nearly `4 * scale`.
        for (scale, wide) in [(20.0, false), (70.0, false), (90.0, true), (2000.0, true)] {
            for (steps, tags) in [(9, 17), (60, 17)] {
                let e = random(&mut rng, steps, tags, scale);
                let tr = random(&mut rng, tags, tags, scale);
                let (st, en) = (random(&mut rng, 1, tags, scale).remove(0), random(&mut rng, 1, tags, scale).remove(0));
                let spreads = spread(tr.iter().flatten()) + e.iter().map(spread).fold(0.0, f64::max);
                assert_eq!(spreads > SCALED_SPREAD, wide, "{steps}x{tags}: {spreads}");
                let exact = CrfScorer::marginals(&e, &tr, &st, &en).unwrap();
                let got = marginals(&e, &tr, &st, &en);
                for (p, q) in got.iter().flatten().zip(exact.iter().flatten()) {
                    assert!((p - q).abs() < 1e-9, "{steps}x{tags} at {scale}: {p} against {q}");
                }
            }
        }
    }

    #[test]
    fn scaled_marginals_keep_the_smallest_probabilities() {
        let mut rng = JavaRng::new(860);
        let e = random(&mut rng, 30, 17, 70.0);
        let tr = random(&mut rng, 17, 17, 70.0);
        let (st, en) = (random(&mut rng, 1, 17, 70.0).remove(0), random(&mut rng, 1, 17, 70.0).remove(0));
        let (a, b) = (scaled(&e, &tr, &st, &en), log_space(&e, &tr, &st, &en));
        let smallest = a.iter().flatten().copied().fold(1.0, f64::min);
        assert!(smallest > 0.0 && smallest < 1e-60, "{smallest:e}");
        for (p, q) in a.iter().flatten().zip(b.iter().flatten()) {
            assert!((p / q - 1.0).abs() < 1e-9, "{p:e} against {q:e}");
        }
    }

    #[test]
    fn huge_or_non_finite_scores_are_not_trusted() {
        let e = vec![vec![0.5, -2.0]; 3];
        assert!(trusted(&e, 10.0) && trusted(&[], 0.0));
        assert!(!trusted(&e, 1e300) && !trusted(&e, f64::MAX) && !trusted(&e, 3e5));
        assert!(!trusted(&[vec![f64::NAN, 0.0]], 0.0) && !trusted(&e, f64::INFINITY));
        assert_eq!(magnitude([[1.0, -4.0].as_slice(), &[2.0]]), 4.0);
    }

    #[test]
    fn ties_go_to_the_lower_tag() {
        let e = vec![vec![0.0; 3]; 4];
        let tr = vec![vec![0.0; 3]; 3];
        let z = vec![0.0; 3];
        assert_eq!(viterbi(&e, &tr, &z, &z), vec![0; 4]);
        assert_eq!(viterbi(&e, &tr, &z, &z), CrfScorer::viterbi(&e, &tr, &z, &z).unwrap());
    }
}
