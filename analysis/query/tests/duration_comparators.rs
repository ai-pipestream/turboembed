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
        ("más de 3 hs", Gt, 3 * HOUR_MS, More),
        ("mas de 3 hs", Gt, 3 * HOUR_MS, More),
        ("menos de 3 hs", Lt, 3 * HOUR_MS, Less),
        ("no más de 4 días", Lte, 4 * DAY_MS, RelNone),
        ("no menos de 3 horas", Gte, 3 * HOUR_MS, RelNone),
    ] {
        let row = duration_row(query);
        // Only a strict `more than` bound leaves its own duration out.
        let want = (query.to_owned(), want_op, Some(want_ms), want_rel, want_op != Gt);
        assert_eq!(row, want, "{query}");
    }
}

/// `a maximum of` and `a minimum of` head a duration as `max` and
/// `minimum` do, with or without the article and in Spanish.
#[test]
fn a_maximum_of_and_a_minimum_of_bound_a_duration() {
    use QueryComparisonOp::{Gte, Lte};
    for (query, want_op, want_ms) in [
        ("a maximum of 3 days", Lte, 3 * DAY_MS),
        ("a maximum of 2 hours", Lte, 2 * HOUR_MS),
        ("a minimum of 3 days", Gte, 3 * DAY_MS),
        ("maximum of 3 days", Lte, 3 * DAY_MS),
        ("minimum of 2 hours", Gte, 2 * HOUR_MS),
        ("a max of 3 days", Lte, 3 * DAY_MS),
        ("A Maximum Of 3 Days", Lte, 3 * DAY_MS),
        ("un máximo de 3 días", Lte, 3 * DAY_MS),
        ("un mínimo de 3 horas", Gte, 3 * HOUR_MS),
        ("máximo de 3 días", Lte, 3 * DAY_MS),
        ("minimo de 3 dias", Gte, 3 * DAY_MS),
    ] {
        let want = (query.to_owned(), want_op, Some(want_ms), Relation::None, true);
        assert_eq!(duration_row(query), want, "{query}");
    }
}

#[test]
fn minute_units_do_not_bound_the_following_duration() {
    let analyzer = analyzer();
    for query in ["5 min of 3 hours", "15 min of 2 hours", "10 min of 3 days"] {
        let (minutes, duration) = query.split_once(" of ").unwrap();
        let plan = analyzer.analyze(query).unwrap();
        let [first, second] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert!(first.span.end <= second.span.start, "{query}: {:?}", plan.filters);
        for (filter, expected) in [(first, minutes), (second, duration)] {
            assert_eq!(&query[filter.span.range()], expected, "{query}");
            assert_eq!(&query[filter.value_span.range()], expected, "{query}");
            assert_eq!(filter.comparison, QueryComparisonOp::Eq, "{query}");
        }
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
fn comparisons_on_relative_dates_reverse_for_past_shifts() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let analyzer = analyzer();
    let july_10 = 1_783_641_600;
    let july_11 = july_10 + DAY_SECONDS;
    let july_12 = july_10 + 2 * DAY_SECONDS;
    let july_14 = july_10 + 4 * DAY_SECONDS;
    let july_15 = july_10 + 5 * DAY_SECONDS;
    let july_18 = july_10 + 8 * DAY_SECONDS;
    let mut failures = Vec::new();
    for (phrase, value, op, start, end) in [
        ("more than 4 days ago", "4 days", Lt, None, Some(july_10)),
        ("less than 3 days ago", "3 days", Range, Some(july_12), Some(july_15)),
        ("not more than 3 days ago", "3 days", Gte, Some(july_11), None),
        ("less than 4 days later", "4 days", Range, Some(july_14), Some(july_18)),
        ("in more than 3 days", "3 days", Gte, Some(july_18), None),
        ("hace más de 4 días", "4 días", Lt, None, Some(july_10)),
        ("hace menos de 3 días", "3 días", Range, Some(july_12), Some(july_15)),
        ("más de 3 días despue\u{0301}s", "3 días", Gte, Some(july_10 + 8 * DAY_SECONDS), None),
        ("in less than four days", "four days", Range, Some(july_14), Some(july_18)),
        ("MORE THAN 3 DAYS LATER", "3 DAYS", Gte, Some(july_18), None),
    ] {
        let query = format!("café: {phrase}!");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let got = (
            &query[f.span.range()],
            &query[f.value_span.range()],
            f.comparison,
            t.start_epoch_seconds,
            t.end_epoch_seconds,
        );
        if got != (phrase, value, op, start, end) {
            failures.push(format!("{phrase}: {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn duration_suffixes_include_the_threshold() {
    use QueryComparisonOp::{Gte, Lte};
    let analyzer = analyzer();
    let mut failures = Vec::new();
    for (phrase, value, op, ms) in [
        ("3 days or more", "3 days", Gte, 3 * DAY_MS),
        ("4 days or less", "4 days", Lte, 4 * DAY_MS),
        ("3 horas o menos", "3 horas", Lte, 3 * HOUR_MS),
        ("dos horas O MÁS", "dos horas", Gte, 2 * HOUR_MS),
    ] {
        let query = format!("café: {phrase}!");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        let got = (
            &query[f.span.range()],
            &query[f.value_span.range()],
            f.comparison,
            t.duration_ms,
            t.start_inclusive,
            t.end_inclusive,
        );
        if got != (phrase, value, op, Some(ms), true, op == Lte) {
            failures.push(format!("{phrase}: {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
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
        ("a maximum of", Lte),
        ("a minimum of", Gte),
        ("un máximo de", Lte),
        ("un mínimo de", Gte),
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

#[test]
fn duration_suffixes_do_not_cross_boundaries_or_steal_a_comparison() {
    use QueryComparisonOp::{Eq, Gt, Lte};
    let analyzer = analyzer();
    for tail in [", or more", " or\nless", "\nor more", " o more", " or menos", " or http://example.org more"] {
        let query = format!("3 days{tail}");
        let plan = analyzer.analyze(&query).unwrap();
        let f = &plan.filters[0];
        assert_eq!((f.surface.as_str(), f.comparison), ("3 days", Eq), "{query}");
    }
    let plan = analyzer.analyze("3 days or more than 5 days").unwrap();
    let filters = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect::<Vec<_>>();
    assert_eq!(filters, [("3 days", Eq), ("more than 5 days", Gt)]);
    let (surface, op, ..) = duration_row("3 days\tor\u{2003}less");
    assert_eq!((surface.as_str(), op), ("3 days\tor\u{2003}less", Lte));
}

#[test]
fn shifted_clock_bounds_are_strict_at_the_instant() {
    use QueryComparisonOp::{Gt, Lt, Range};
    let july_14 = 1_783_641_600 + 4 * DAY_SECONDS;
    let analyzer = analyzer();
    for (phrase, op, start, end) in [
        ("less than 2 hours ago", Range, Some(july_14 - 7200), Some(july_14)),
        ("in more than 2 hours", Gt, Some(july_14 + 7200), None),
        ("more than 2 hours ago", Lt, None, Some(july_14 - 7200)),
        ("less than 2 hours later", Range, Some(july_14), Some(july_14 + 7200)),
    ] {
        let plan = analyzer.analyze(phrase).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{phrase}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{phrase}: {f:?}") };
        assert_eq!(f.surface, phrase);
        assert_eq!(&phrase[f.value_span.range()], "2 hours");
        assert_eq!((f.comparison, t.start_epoch_seconds, t.end_epoch_seconds), (op, start, end), "{phrase}");
        assert_eq!(t.origin, turbo_analysis_layers::Origin::Relative);
    }
}

#[test]
fn comparisons_do_not_join_a_different_line_or_skip_an_address() {
    let analyzer = analyzer();
    for text in [
        "more\nthan 3 days ago",
        "less than\r\n3 days later",
        "más\u{2028}de 3 días",
        "more than http://example.org 3 days ago",
    ] {
        let plan = analyzer.analyze(text).unwrap();
        let f = plan.filters.iter().find(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))).unwrap();
        assert!(f.surface.starts_with("3 "), "{text:?}: {f:?}");
        assert!(matches!(f.comparison, QueryComparisonOp::Eq | QueryComparisonOp::Range), "{text:?}: {f:?}");
    }
}
