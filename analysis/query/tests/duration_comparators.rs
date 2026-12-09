//! Comparison cues before durations (`more than 4 days`, `at most 3 days`,
//! `no more than 4 days`, `más de 4 días`) carry into temporal filters.

use turbo_analysis_layers::{DAY_SECONDS, Relation, TimeKind};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const DAY_MS: i64 = DAY_SECONDS * 1_000;
const HOUR_MS: i64 = 3_600 * 1_000;

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn duration_row(query: &str) -> (String, QueryComparisonOp, Option<i64>, Relation, bool) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(t.kind, TimeKind::Duration, "{query}: {t:?}");
    (filter.surface.clone(), filter.comparison, t.duration_ms, t.modifier.relation, t.start_inclusive)
}

#[test]
fn english_and_spanish_duration_comparators_are_preserved() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{Less, More, None as RelNone};
    for (query, want_op, want_ms, want_rel) in [
        ("more than 4 days", Gt, 4 * DAY_MS, More),
        ("more than two hours", Gt, 2 * HOUR_MS, More),
        ("less than 3 days", Lt, 3 * DAY_MS, Less),
        ("at most 3 days", Lte, 3 * DAY_MS, RelNone),
        ("at least 2 weeks", Gte, 14 * DAY_MS, RelNone),
        ("over 2 weeks", Gt, 14 * DAY_MS, RelNone),
        ("under 2 weeks", Lt, 14 * DAY_MS, RelNone),
        ("fewer than 3 hours", Lt, 3 * HOUR_MS, RelNone),
        ("longer than 2 hours", Gt, 2 * HOUR_MS, More),
        ("shorter than 30 minutes", Lt, HOUR_MS / 2, Less),
        ("no more than 4 days", Lte, 4 * DAY_MS, RelNone),
        ("not more than 4 days", Lte, 4 * DAY_MS, RelNone),
        ("no less than 3 days", Gte, 3 * DAY_MS, RelNone),
        ("no fewer than 3 hours", Gte, 3 * HOUR_MS, RelNone),
        ("not over 2 weeks", Lte, 14 * DAY_MS, RelNone),
        ("not under 2 weeks", Gte, 14 * DAY_MS, RelNone),
        ("no longer than 2 hours", Lte, 2 * HOUR_MS, RelNone),
        ("not shorter than 30 minutes", Gte, HOUR_MS / 2, RelNone),
        ("más de 4 días", Gt, 4 * DAY_MS, More),
        ("menos de 3 horas", Lt, 3 * HOUR_MS, Less),
        ("no más de 4 días", Lte, 4 * DAY_MS, RelNone),
        ("no menos de 3 horas", Gte, 3 * HOUR_MS, RelNone),
    ] {
        let row = duration_row(query);
        // Only a strict `more than` bound leaves its own duration out.
        let want = (query.to_owned(), want_op, Some(want_ms), want_rel, want_op != Gt);
        assert_eq!(row, want, "{query}");
    }
}

#[test]
fn non_adjacent_negation_leaves_duration_comparator_unchanged() {
    let plan = analyzer().analyze("no meetings more than 4 days").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(
        (filter.surface.as_str(), filter.comparison, t.duration_ms),
        ("more than 4 days", QueryComparisonOp::Gt, Some(4 * DAY_MS))
    );
}

#[test]
fn a_duration_comparison_keeps_an_inner_value_span() {
    for (query, value) in [
        ("more than 4 days", "4 days"),
        ("over two years", "two years"),
        ("no más de 4 días", "4 días"),
        ("menos de 3 horas", "3 horas"),
    ] {
        let plan = analyzer().analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(&query[filter.span.range()], query);
        assert_eq!(&query[filter.value_span.range()], value, "{query}");
    }
}

#[test]
fn a_relative_date_keeps_its_duration_and_anchor() {
    let plan = analyzer().analyze("more than 4 days ago").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, "4 days ago");
    assert_eq!(t.kind, TimeKind::DateRange);
    assert_eq!(t.value_text, "2026-07-10");
    assert_eq!(t.start_epoch_seconds, Some(1_783_641_600));
}

/// A hyphen, WORD JOINER or BOM joins a negation to the duration cue.
#[test]
fn a_joined_negation_bounds_a_duration_as_the_spaced_one_does() {
    for spaced in [
        "not over 2 weeks",
        "not under 2 weeks",
        "no more than 4 days",
        "not more than 4 days",
        "no less than 3 days",
        "no fewer than 3 hours",
        "no longer than 2 hours",
        "not shorter than 30 minutes",
        "no más de 3 días",
        "no mas de 3 días",
        "no menos de 3 días",
    ] {
        let want = duration_row(spaced);
        for gap in ["-", "\u{2060}", "\u{feff}"] {
            let joined = spaced.replacen(' ', gap, 1);
            let (surface, op, ms, relation, inclusive) = duration_row(&joined);
            assert_eq!(surface, joined);
            assert_eq!((op, ms, relation, inclusive), (want.1, want.2, want.3, want.4), "{joined}");
        }
    }
}

#[test]
fn duration_inclusivity_agrees_with_the_comparison() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = analyzer();
    for (cue, op) in [
        ("at most", Lte),
        ("up to", Lte),
        ("maximum", Lte),
        ("no more than", Lte),
        ("not over", Lte),
        ("<=", Lte),
        ("under", Lt),
        ("less than", Lt),
        ("at least", Gte),
        ("over", Gt),
    ] {
        let query = format!("{cue} 2 days");
        let plan = analyzer.analyze(&query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(&query[filter.value_span.range()], "2 days", "{query}");
        assert_eq!((t.kind, t.duration_ms), (TimeKind::Duration, Some(2 * DAY_MS)), "{query}");
        assert_eq!((filter.comparison, t.start_inclusive, t.end_inclusive), (op, op != Gt, op == Lte), "{query}");
    }
}

#[test]
fn spanish_duration_bounds_keep_their_operator_and_value_span() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let analyzer = OnePassQueryAnalyzer::builder().with_default_language("es").build().unwrap();
    for (word, joined, separate) in [("más", Lte, Gt), ("mas", Lte, Gt), ("menos", Gte, Lt)] {
        for gap in ["-", "\u{2060}", "\u{feff}", ", "] {
            let query = format!("café no{gap}{word} de 3 días");
            let plan = analyzer.analyze(&query).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
            let (prefix, op) = if gap == ", " { ("café no, ", separate) } else { ("café ", joined) };
            assert_eq!(f.comparison, op, "{query:?}");
            assert_eq!(&query[f.span.range()], &query[prefix.len()..], "{query:?}");
            assert_eq!(&query[f.value_span.range()], "3 días", "{query:?}");
            assert_eq!(t.duration_ms, Some(3 * DAY_MS), "{query:?}");
            assert_eq!((t.start_inclusive, t.end_inclusive), (op != Gt, op == Lte), "{query:?}");
        }
    }
}
