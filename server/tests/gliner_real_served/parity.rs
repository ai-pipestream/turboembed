/// Tolerance for probability scores (GLiNER entity scores and GLiNER2
/// relation scores), both in `[0, 1]`.
pub const PROBABILITY_TOLERANCE: f32 = 1e-4;
/// Tolerance for raw GLiNER logits, which are not probabilities.
pub const LOGIT_TOLERANCE: f32 = 1e-4;

/// One served GLiNER row: `(start, end, label, probability, logit)`.
pub type GlinerRow = (u32, u32, String, f32, f32);

#[derive(Debug, PartialEq)]
pub struct GlinerParity {
    pub max_probability_diff: f32,
    pub max_logit_diff: f32,
    pub near_threshold_decision_divergences: usize,
}

/// Compares unfiltered served GLiNER rows, as the GLiNER2 and GLiREL
/// patterns in this suite do. A row whose probability lies within
/// `PROBABILITY_TOLERANCE` of `threshold` is near-threshold; if the two
/// sides then disagree on the threshold decision (present on one side
/// only, or on opposite sides of `threshold`), that is counted as a
/// near-threshold decision divergence and fails the comparison instead
/// of being filtered out of either side.
pub fn compare_gliner_rows(want: &[GlinerRow], got: &[GlinerRow], threshold: f32) -> Result<GlinerParity, String> {
    fn key(r: &GlinerRow) -> (u32, u32, &str) {
        (r.0, r.1, r.2.as_str())
    }
    let near = |r: &GlinerRow| (r.3 - threshold).abs() <= PROBABILITY_TOLERANCE;
    let mut divergences = 0usize;
    for w in want {
        match got.iter().find(|g| key(g) == key(w)) {
            None if near(w) => divergences += 1,
            Some(g) if (w.3 >= threshold) != (g.3 >= threshold) && (near(w) || near(g)) => divergences += 1,
            _ => {}
        }
    }
    divergences += got.iter().filter(|g| near(g) && !want.iter().any(|w| key(w) == key(g))).count();
    if divergences > 0 {
        return Err(format!(
            "{divergences} near-threshold decision divergence(s) at threshold {threshold}: want {want:?} vs got {got:?}"
        ));
    }
    if want.len() != got.len() {
        return Err(format!("row count {} vs {}: want {want:?} vs got {got:?}", want.len(), got.len()));
    }
    let mut parity =
        GlinerParity { max_probability_diff: 0.0, max_logit_diff: 0.0, near_threshold_decision_divergences: 0 };
    for (w, g) in want.iter().zip(got) {
        if key(w) != key(g) {
            return Err(format!("row key {:?} vs {:?}", key(w), key(g)));
        }
        if (w.3 >= threshold) != (g.3 >= threshold) {
            return Err(format!("decision at threshold {threshold} for {:?}: probability {} vs {}", key(w), w.3, g.3));
        }
        let dp = (w.3 - g.3).abs();
        if dp > PROBABILITY_TOLERANCE {
            return Err(format!("probability diff {dp} for {:?}: {} vs {}", key(w), w.3, g.3));
        }
        let dl = (w.4 - g.4).abs();
        if dl > LOGIT_TOLERANCE {
            return Err(format!("logit diff {dl} for {:?}: {} vs {}", key(w), w.4, g.4));
        }
        parity.max_probability_diff = parity.max_probability_diff.max(dp);
        parity.max_logit_diff = parity.max_logit_diff.max(dl);
    }
    Ok(parity)
}

#[cfg(test)]
mod parity_unit_tests {
    use super::*;

    fn row(probability: f32, logit: f32) -> GlinerRow {
        (0, 4, "person".to_owned(), probability, logit)
    }

    #[test]
    fn missing_near_threshold_row_is_a_decision_divergence() {
        let err = compare_gliner_rows(&[row(0.50005, 0.0002)], &[], 0.5).unwrap_err();
        assert!(err.contains("1 near-threshold decision divergence"), "{err}");
    }

    #[test]
    fn opposite_sides_of_threshold_is_a_decision_divergence() {
        let err = compare_gliner_rows(&[row(0.50005, 0.0002)], &[row(0.49995, -0.0002)], 0.5).unwrap_err();
        assert!(err.contains("1 near-threshold decision divergence"), "{err}");
    }

    #[test]
    fn equal_near_threshold_rows_pass() {
        let parity = compare_gliner_rows(&[row(0.50005, 0.0002)], &[row(0.50005, 0.0002)], 0.5).unwrap();
        assert_eq!(parity.near_threshold_decision_divergences, 0);
        assert_eq!(parity.max_probability_diff, 0.0);
        assert_eq!(parity.max_logit_diff, 0.0);
    }
}
