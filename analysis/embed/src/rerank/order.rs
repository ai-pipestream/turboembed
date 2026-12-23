//! Relevance order: highest score first, ties in input order, with a
//! score of `-0.0` read as `0.0`.

/// `x`, with `-0.0` read as `0.0`. `total_cmp` orders `-0.0` below
/// `0.0`, so a relevance sort reads its scores through here first: two
/// scores of zero are then a tie, and keep the order a tie keeps. NaN
/// passes as it is.
#[inline]
pub fn one_zero<F: Float>(x: F) -> F {
    if x == F::ZERO { F::ZERO } else { x }
}

/// The score types [`one_zero`] reads: `f32` and `f64`.
pub trait Float: Copy + PartialEq + sealed::Sealed {
    /// `0.0`.
    const ZERO: Self;
}
impl Float for f32 {
    const ZERO: Self = 0.0;
}
impl Float for f64 {
    const ZERO: Self = 0.0;
}
mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// The positions of `scores`, highest first, ties in input order.
/// `total_cmp` is a total order, so a NaN from a model cannot break the
/// sort (`partial_cmp` treating NaN as equal to everything is not an
/// order, and the standard sort may panic on it); `Reranked::check` then
/// refuses the non-finite score. Each score is read through [`one_zero`]
/// in place first, so an item scored `-0.0` ties one scored `0.0`.
pub fn best_first(scores: &mut [f32]) -> Vec<usize> {
    for s in scores.iter_mut() {
        *s = one_zero(*s);
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
}

#[cfg(test)]
mod tests {
    use super::{best_first, one_zero};

    #[test]
    fn a_score_of_minus_zero_reads_as_zero_and_nothing_else_changes() {
        assert_eq!(one_zero(-0.0f32).to_bits(), 0.0f32.to_bits());
        assert_eq!(one_zero(-0.0f64).to_bits(), 0.0f64.to_bits());
        for x in [0.0f32, 1.0, -1.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(one_zero(x).to_bits(), x.to_bits());
        }
        let nan = f32::from_bits(0xffc0_0001);
        assert_eq!(one_zero(nan).to_bits(), nan.to_bits());
    }

    #[test]
    fn best_first_orders_by_score_with_ties_in_input_order() {
        assert_eq!(best_first(&mut [0.5, 2.0, 0.5, -1.0, 2.0]), [1, 4, 0, 2, 3]);
        assert!(best_first(&mut []).is_empty());
    }

    #[test]
    fn scores_of_zero_are_a_tie_whatever_their_sign() {
        // total_cmp alone puts 0.0 ahead of -0.0, giving [1, 3, 0, 2].
        let mut scores = [-0.0, 0.0, -0.0, 0.0];
        assert_eq!(best_first(&mut scores), [0, 1, 2, 3]);
        assert!(scores.iter().all(|s| s.to_bits() == 0), "each zero reads 0.0: {scores:?}");
        assert_eq!(best_first(&mut [-0.0, 1.0, 0.0, -1.0]), [1, 0, 2, 3]);
    }

    #[test]
    fn a_nan_score_does_not_break_the_sort() {
        // Every seventh score NaN among a few hundred: a comparator that
        // calls NaN equal to everything is not a total order, and the
        // standard sort panics on most such inputs of this size.
        let mut scores: Vec<f32> =
            (0..300u32).map(|i| if i % 7 == 0 { f32::NAN } else { (i * 37 % 101) as f32 }).collect();
        let order = best_first(&mut scores);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..scores.len()).collect::<Vec<_>>(), "every item exactly once");
        let finite: Vec<f32> = order.iter().map(|&i| scores[i]).filter(|s| s.is_finite()).collect();
        assert!(finite.windows(2).all(|w| w[0] >= w[1]), "finite scores highest first");
    }
}
