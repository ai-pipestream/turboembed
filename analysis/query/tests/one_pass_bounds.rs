//! Numeric bound cues in front of a money or quantity value (`#2339`): a
//! negated bound flips the comparison and keeps the equal case, and the
//! filter's span takes in the whole cue, so no cue word is left behind as a
//! free-text term.

use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp};

fn bound(query: &str) -> (String, QueryComparisonOp, Vec<String>) {
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(plan.filters.len(), 1, "{query}: {:?}", plan.filters);
    let residual = plan.residual_terms.iter().map(|t| t.term.clone()).collect();
    (plan.filters[0].surface.clone(), plan.filters[0].comparison, residual)
}

#[test]
fn a_negated_bound_flips_the_comparison_and_keeps_equality() {
    for (query, surface, op) in [
        ("laptops no less than $50", "no less than $50", QueryComparisonOp::Gte),
        ("laptops not less than $50", "not less than $50", QueryComparisonOp::Gte),
        ("laptops no fewer than $50", "no fewer than $50", QueryComparisonOp::Gte),
        ("laptops no more than $50", "no more than $50", QueryComparisonOp::Lte),
        ("laptops not more than $50", "not more than $50", QueryComparisonOp::Lte),
        ("laptops no greater than $50", "no greater than $50", QueryComparisonOp::Lte),
        ("drones no less than 500 g", "no less than 500 g", QueryComparisonOp::Gte),
    ] {
        let (got_surface, got_op, residual) = bound(query);
        assert_eq!((got_surface.as_str(), got_op), (surface, op), "{query}");
        assert!(!residual.iter().any(|t| t == "no" || t == "not"), "{query}: {residual:?}");
    }
}

#[test]
fn a_negated_bound_joined_by_a_separator_still_flips_the_comparison() {
    for (query, surface, op) in [
        ("laptops no-more than $50", "no-more than $50", QueryComparisonOp::Lte),
        ("laptops not-more than $50", "not-more than $50", QueryComparisonOp::Lte),
        ("laptops no\u{200b}more than $50", "no\u{200b}more than $50", QueryComparisonOp::Lte),
        ("laptops no \u{2060} more than $50", "no \u{2060} more than $50", QueryComparisonOp::Lte),
        ("laptops no \u{feff} more than $50", "no \u{feff} more than $50", QueryComparisonOp::Lte),
        ("laptops no\u{2060} more than $50", "no\u{2060} more than $50", QueryComparisonOp::Lte),
        ("laptops no-greater than $50", "no-greater than $50", QueryComparisonOp::Lte),
        ("laptops no-more than 50 dollars", "no-more than 50 dollars", QueryComparisonOp::Lte),
        ("laptops no-less than $50", "no-less than $50", QueryComparisonOp::Gte),
        ("laptops no\u{200b}less than $50", "no\u{200b}less than $50", QueryComparisonOp::Gte),
        ("laptops no-fewer than $50", "no-fewer than $50", QueryComparisonOp::Gte),
        ("drones no-more than 500 g", "no-more than 500 g", QueryComparisonOp::Lte),
        ("drones no\u{200b}less than 500 g", "no\u{200b}less than 500 g", QueryComparisonOp::Gte),
        ("laptops not-over $50", "not-over $50", QueryComparisonOp::Lte),
        ("laptops not-under $50", "not-under $50", QueryComparisonOp::Gte),
    ] {
        let (got_surface, got_op, residual) = bound(query);
        assert_eq!((got_surface.as_str(), got_op), (surface, op), "{query:?}");
        assert!(!residual.iter().any(|t| t == "no" || t == "not"), "{query:?}: {residual:?}");
    }
}

#[test]
fn a_negated_bound_across_wide_whitespace_still_flips_the_comparison() {
    for (query, surface, op) in [
        ("no     more than $50", "no     more than $50", QueryComparisonOp::Lte),
        ("no\u{2003}\u{2003}more than $50", "no\u{2003}\u{2003}more than $50", QueryComparisonOp::Lte),
        ("not     over $20", "not     over $20", QueryComparisonOp::Lte),
        ("no     less than 5 kg", "no     less than 5 kg", QueryComparisonOp::Gte),
    ] {
        let (got_surface, got_op, _) = bound(query);
        assert_eq!((got_surface.as_str(), got_op), (surface, op), "{query:?}");
    }
}

#[test]
fn punctuation_still_separates_a_negation_from_a_numeric_bound() {
    for (query, surface, op) in [
        ("no, more than $50", "more than $50", QueryComparisonOp::Gt),
        ("no. more than $50", "more than $50", QueryComparisonOp::Gt),
        ("no -more than $50", "more than $50", QueryComparisonOp::Gt),
        ("no- more than $50", "more than $50", QueryComparisonOp::Gt),
        ("no--more than $50", "more than $50", QueryComparisonOp::Gt),
    ] {
        let (got_surface, got_op, _) = bound(query);
        assert_eq!((got_surface.as_str(), got_op), (surface, op), "{query:?}");
    }
}

#[test]
fn a_plain_bound_is_unchanged() {
    for (query, surface, op) in [
        ("laptops less than $50", "less than $50", QueryComparisonOp::Lt),
        ("laptops more than $50", "more than $50", QueryComparisonOp::Gt),
        ("laptops at least $50", "at least $50", QueryComparisonOp::Gte),
        ("laptops at most $50", "at most $50", QueryComparisonOp::Lte),
        ("laptops under $50", "under $50", QueryComparisonOp::Lt),
        // A "no" that is not next to the bound does not negate it.
        ("no laptops less than $50", "less than $50", QueryComparisonOp::Lt),
    ] {
        let (got_surface, got_op, _) = bound(query);
        assert_eq!((got_surface.as_str(), got_op), (surface, op), "{query}");
    }
}

#[test]
fn a_negated_bound_preserves_the_value_at_a_token_boundary() {
    use turbo_query::StructuredFilterPayload;

    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    for (query, surface, value, op, amount) in [
        ("no more than\u{2060}500 g", "no more than\u{2060}500 g", "500 g", QueryComparisonOp::Lte, "500"),
        ("no more than\u{feff}500 g", "no more than\u{feff}500 g", "500 g", QueryComparisonOp::Lte, "500"),
        (
            "no more than\u{2060}50 dollars",
            "no more than\u{2060}50 dollars",
            "50 dollars",
            QueryComparisonOp::Lte,
            "50",
        ),
        (
            "no more than\u{feff}50 dollars",
            "no more than\u{feff}50 dollars",
            "50 dollars",
            QueryComparisonOp::Lte,
            "50",
        ),
        ("no more than -5 kg", "no more than -5 kg", "-5 kg", QueryComparisonOp::Lte, "-5"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query:?}: {:?}", plan.filters) };
        let decimal = match &filter.payload {
            StructuredFilterPayload::Money { raw, .. } => &raw.decimal_text,
            StructuredFilterPayload::Quantity { raw, .. } => &raw.decimal_text,
            payload => panic!("{query:?}: {payload:?}"),
        };
        assert_eq!(
            (filter.surface.as_str(), &query[filter.value_span.range()], filter.comparison, decimal.as_str()),
            (surface, value, op, amount),
            "{query:?}"
        );
    }
}

#[test]
fn a_hyphen_before_the_value_does_not_join_the_cue() {
    let (surface, op, _) = bound("not over-5 kg");
    assert_eq!((surface.as_str(), op), ("5 kg", QueryComparisonOp::Eq));
}
