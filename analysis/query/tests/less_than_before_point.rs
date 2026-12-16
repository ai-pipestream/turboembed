//! `less than N <unit> before <point>`, Spanish `menos de N <unidad>
//! antes de <punto>` and Dutch `minder dan N <eenheid> voor <punt>` are
//! the days strictly between the day the move lands on and the point, the
//! mirror of `less than 3 days after christmas` (the B1/S2 rule of #3964):
//! `less than 3 days before christmas` is December 23 and 24, where `more
//! than 3 days before christmas` is before December 22. English and
//! Spanish read the same in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter of `query` as its surface, comparison and bounds,
/// with the free text left over.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one filter over the whole query with the comparison and
/// bounds given, in every profile named.
fn check(languages: &[&str], want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for &language in languages {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let row = (query.to_owned(), op, start.map(local), end.map(local));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn less_than_a_move_before_a_point_is_the_span_up_to_it() {
    use QueryComparisonOp::Range;
    check(
        &["en", "es"],
        &[
            ("less than 3 days before christmas", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
            ("Less Than 3 Days Before Christmas", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
            ("less than 3 days before tomorrow", Range, Some("2026-07-13T00:00"), Some("2026-07-15T00:00")),
            ("less than 2 weeks before august 1", Range, Some("2026-07-19T00:00"), Some("2026-08-01T00:00")),
            ("menos de 3 días antes de navidad", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
            ("MENOS DE 3 DÍAS ANTES DE NAVIDAD", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
            ("menos de 3 dias antes de hoy", Range, Some("2026-07-12T00:00"), Some("2026-07-14T00:00")),
            ("menos de 2 semanas antes del 1 de agosto", Range, Some("2026-07-19T00:00"), Some("2026-08-01T00:00")),
        ],
    );
}

#[test]
fn dutch_less_than_a_move_before_a_point_is_the_span_up_to_it() {
    use QueryComparisonOp::Range;
    check(
        &["nl"],
        &[
            ("minder dan 3 dagen voor 25 december", Range, Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
            ("minder dan 3 dagen voor vandaag", Range, Some("2026-07-12T00:00"), Some("2026-07-14T00:00")),
        ],
    );
}

/// The forms beside it: `less than ... after` is the days strictly between
/// the point and the moved day, and `more than ... before` is before the
/// day the move lands on, which neither strict head takes in.
#[test]
fn the_neighbouring_forms_keep_their_readings() {
    use QueryComparisonOp::{Lt, Range};
    check(
        &["en", "es"],
        &[
            ("less than 3 days after christmas", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
            ("more than 3 days before christmas", Lt, None, Some("2026-12-22T00:00")),
            ("menos de 3 días después de navidad", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
            ("más de 3 días antes de navidad", Lt, None, Some("2026-12-22T00:00")),
        ],
    );
    check(
        &["nl"],
        &[
            ("minder dan 3 dagen na 25 december", Range, Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
            ("meer dan 3 dagen voor 25 december", Lt, None, Some("2026-12-22T00:00")),
        ],
    );
}

/// A day with no year moves from its next occurrence, as `more than`
/// before it does, so the two meet at the moved day, which neither takes
/// in.
#[test]
fn a_day_with_no_year_moves_from_its_next_occurrence() {
    use QueryComparisonOp::{Lt, Range};
    check(
        &["en", "es"],
        &[
            ("less than 3 days before march 31", Range, Some("2027-03-29T00:00"), Some("2027-03-31T00:00")),
            ("more than 3 days before march 31", Lt, None, Some("2027-03-28T00:00")),
        ],
    );
}

/// A length with a clock part makes no day window: the comparison stays
/// on the duration and the point keeps its own bound.
#[test]
fn a_clock_length_leaves_the_point_its_own_bound() {
    use QueryComparisonOp::Lt;
    for (language, query, duration, bound) in [
        ("en", "less than 3 days and 2 hours before christmas", "less than 3 days and 2 hours", "before christmas"),
        ("es", "less than 3 days and 2 hours before christmas", "less than 3 days and 2 hours", "before christmas"),
        ("es", "menos de 3 días y 2 horas antes de navidad", "menos de 3 días y 2 horas", "antes de navidad"),
    ] {
        let want =
            vec![(duration.to_owned(), Lt, None, None), (bound.to_owned(), Lt, None, Some(local("2026-12-25T00:00")))];
        assert_eq!(rows(&analyzer(language), query), (want, String::new()), "{language} {query:?}");
    }
}

/// No two filters of these share a word, whatever the separator or the
/// unit.
#[test]
fn no_two_filters_share_a_word() {
    for (language, query) in [
        ("en", "less than 3 days before christmas"),
        ("en", "less than 3 days, before christmas"),
        ("en", "less than 3 days\nbefore christmas"),
        ("en", "less than 3 hours before today"),
        ("es", "menos de 3 días antes de navidad"),
        ("es", "menos de 3 días, antes de navidad"),
        ("es", "menos de 3 días\nantes de navidad"),
        ("es", "menos de 3 horas antes de hoy"),
        ("nl", "minder dan 3 dagen voor 25 december"),
    ] {
        let plan = analyzer(language).analyze(query).unwrap();
        assert!(!plan.filters.is_empty(), "{language} {query:?}");
        for (i, a) in plan.filters.iter().enumerate() {
            for b in &plan.filters[i + 1..] {
                let (a, b) = (a.span.range(), b.span.range());
                assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
            }
        }
    }
}
