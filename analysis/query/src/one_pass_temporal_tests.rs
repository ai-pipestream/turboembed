use std::sync::OnceLock;

use turbo_analysis::Span;
use turbo_analysis_layers::Relation;

use crate::model::TemporalFilter;
use crate::one_pass_types::QueryComparisonOp::{self, Gt, Gte, Lt, Lte, Range};
use crate::{OnePassQueryAnalyzer, StructuredFilterPayload};

type Bounds = (Option<i64>, Option<i64>);

/// The `3pm` filter with the given relation and bounds.
fn filter(relation: Relation, (start, end): Bounds) -> TemporalFilter {
    static THREE_PM: OnceLock<TemporalFilter> = OnceLock::new();
    let mut t = THREE_PM
        .get_or_init(|| {
            let plan = OnePassQueryAnalyzer::builder().build().unwrap().analyze("3pm").unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
            t.clone()
        })
        .clone();
    (t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation) = (start, end, relation);
    t
}

/// `src` is `<cue> 3pm`; the bound is on `3pm`.
fn negate(src: &str, op: QueryComparisonOp, t: TemporalFilter) -> (Span, QueryComparisonOp, TemporalFilter) {
    let at = src.find("3pm").unwrap() as u32;
    let toks = [Span::new(0, at - 1), Span::new(at, at + 3)];
    super::negate_temporal(src, &toks, toks[1], op, t, false)
}

#[test]
fn a_duration_without_a_length_cannot_supply_a_threshold() {
    let plan = OnePassQueryAnalyzer::builder().build().unwrap().analyze("3 hours").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(duration) = &filter.payload else { panic!("{filter:?}") };
    let unresolved = TemporalFilter { duration_ms: None, ..duration.clone() };
    let amount = Span::new(6, 13);
    let tokens = [Span::new(2, 5), Span::new(6, 7), Span::new(8, 13)];
    let got = super::beside::relate_temporal("> the 3 hours", &tokens, amount, unresolved.clone(), None);
    assert_eq!(got, Some((amount, QueryComparisonOp::Eq, unresolved)));
}

#[test]
fn a_negation_flips_each_one_sided_bound() {
    const B: Option<i64> = Some(54_000);
    for (op, relation, bounds, want_op, want_relation, want_bounds) in [
        (Lt, Relation::Before, (None, B), Gte, Relation::Since, (B, None)),
        (Lte, Relation::Until, (None, B), Gt, Relation::After, (B, None)),
        // `after` the end of a period (inclusive) flips to `before` it.
        (Gte, Relation::After, (B, None), Lt, Relation::Before, (None, B)),
        (Gt, Relation::After, (B, None), Lte, Relation::Until, (None, B)),
        (Gte, Relation::Since, (B, None), Lt, Relation::Before, (None, B)),
        // A bound the fallback read off a word keeps its empty relation.
        (Gt, Relation::None, (B, None), Lte, Relation::None, (None, B)),
    ] {
        for cue in ["not", "No"] {
            let (span, got_op, got) = negate(&format!("{cue} 3pm"), op, filter(relation, bounds));
            assert_eq!(span, Span::new(0, cue.len() as u32 + 4), "{cue} {op:?}");
            let want = TemporalFilter {
                start_inclusive: want_op != Gt,
                end_inclusive: want_op == Lte,
                ..filter(want_relation, want_bounds)
            };
            assert_eq!((got_op, got), (want_op, want), "{cue} {op:?}");
        }
    }
}

#[test]
fn only_a_one_sided_bound_after_no_or_not_flips() {
    const B: Option<i64> = Some(54_000);
    for (src, op, relation, bounds) in [
        // Another word, or a range, or a duration with no bound to move.
        ("now 3pm", Lt, Relation::Before, (None, B)),
        ("not 3pm", Range, Relation::None, (B, Some(57_600))),
        ("not 3pm", Gt, Relation::More, (None, None)),
        ("not 3pm", Lt, Relation::Before, (B, B)),
    ] {
        let t = filter(relation, bounds);
        let (span, got_op, got) = negate(src, op, t.clone());
        assert_eq!((span, got_op, got), (Span::new(4, 7), op, t), "{src} {op:?}");
    }
}

#[test]
fn a_hyphen_glued_only_to_a_separator_does_not_join_a_negation() {
    let joins = super::joins_temporal_negation;
    // A hyphen that touches its words joins, with or without a space gap.
    assert!(joins("no", "-", "less than 3 hours", false));
    assert!(joins("not", "-", "less than 3 hours", false));
    assert!(joins("no", " ", "less than 3 hours", false));
    // Dutch `niet` joins only when `dutch` is true and without a hyphen.
    assert!(!joins("niet", " ", "before 3pm", false));
    assert!(joins("niet", " ", "voor kerstmis", true));
    assert!(!joins("niet", "-", "voor kerstmis", true));
    // A separator reads as a space: before a hyphen it makes the hyphen
    // loose, on its own it joins like a space.
    assert!(!joins("no\u{2060}", "-", "less than 3 hours", false));
    assert!(!joins("not\u{2060}", "-", "less than 3 hours", false));
    assert!(!joins("no\u{feff}", "-", "less than 3 hours", false));
    assert!(joins("no\u{2060}", " ", "less than 3 hours", false));
    assert!(joins("no", "\u{2060}", "less than 3 hours", false));
}
