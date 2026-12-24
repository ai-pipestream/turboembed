//! A fractional length of days or weeks under `less than` or `more than`
//! moved from a day is that many hours: `less than 1.5 days after today`
//! reads as `less than 36 hours after today` does, the span from the
//! start of today. `menos de 1,5 días después de hoy` reads the same way.
//! Both default profiles read each query as one filter over the whole
//! query.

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

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each query is one filter over the whole query, with the comparison
/// and bounds given, in both profiles.
fn check(want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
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
fn less_than_a_fraction_of_days_after_a_day_is_the_span_from_its_start() {
    use QueryComparisonOp::Range;
    check(&[
        ("less than 1.5 days after today", Range, Some("2026-07-14T00:00"), Some("2026-07-15T12:00")),
        ("less than 0.5 days after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T12:00")),
        ("less than half a day after today", Range, Some("2026-07-14T00:00"), Some("2026-07-14T12:00")),
        ("less than 1.25 days after tomorrow", Range, Some("2026-07-15T00:00"), Some("2026-07-16T06:00")),
        ("less than 1.5 days after christmas", Range, Some("2026-12-25T00:00"), Some("2026-12-26T12:00")),
        ("less than 2.5 weeks after today", Range, Some("2026-07-14T00:00"), Some("2026-07-31T12:00")),
        ("less than 1 week and 1.5 days after today", Range, Some("2026-07-14T00:00"), Some("2026-07-22T12:00")),
        ("menos de 1,5 días después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-15T12:00")),
        ("menos de 2,5 semanas después de hoy", Range, Some("2026-07-14T00:00"), Some("2026-07-31T12:00")),
    ]);
}

#[test]
fn more_than_a_fraction_of_days_moves_by_that_many_hours() {
    use QueryComparisonOp::{Gt, Lt};
    check(&[
        ("more than 1.5 days after today", Gt, Some("2026-07-15T12:00"), None),
        ("more than 1.5 days before today", Lt, None, Some("2026-07-12T12:00")),
        ("more than 2.5 weeks after today", Gt, Some("2026-07-31T12:00"), None),
        ("más de 1,5 días después de hoy", Gt, Some("2026-07-15T12:00"), None),
        ("más de 1,5 días antes de hoy", Lt, None, Some("2026-07-12T12:00")),
    ]);
}

#[test]
fn long_fractional_shifts_keep_every_second() {
    use QueryComparisonOp::{Gte, Range};
    check(&[
        ("less than 25.01 days after today", Range, Some("2026-07-14T00:00"), Some("2026-08-08T00:14:24")),
        ("less than 30.01 days after today", Range, Some("2026-07-14T00:00"), Some("2026-08-13T00:14:24")),
        ("less than 2000.1 days after today", Range, Some("2026-07-14T00:00"), Some("2032-01-04T02:24:00")),
        ("less than 213.3 weeks after today", Range, Some("2026-07-14T00:00"), Some("2030-08-15T02:24:00")),
        ("no less than 1.5 days after today", Gte, Some("2026-07-15T12:00"), None),
        ("no menos de 1,5 días después de hoy", Gte, Some("2026-07-15T12:00"), None),
    ]);
}

/// An invisible separator between `no`/`not` and `less`/`menos` acts as
/// a space and keeps the lower bound instead of inverting to a range.
#[test]
fn joined_negation_keeps_the_fractional_lower_bound() {
    use QueryComparisonOp::Gte;
    let mut rows_to_check = Vec::new();
    for base in [
        "no less than 1.5 days after today",
        "not less than 1.5 days after today",
        "no menos de 1,5 días después de hoy",
    ] {
        for sep in ["\u{2060}", "\u{feff}"] {
            rows_to_check.push(base.replacen(' ', sep, 1));
        }
    }
    let want: Vec<_> = rows_to_check.iter().map(|q| (q.as_str(), Gte, Some("2026-07-15T12:00"), None)).collect();
    check(&want);
}

/// `less than` a moved-day length that does not come to whole seconds is
/// a window with no end inside a second, so it is refused instead of
/// silently truncating the subsecond part.
#[test]
fn subsecond_moved_day_lengths_are_refused() {
    for (language, queries) in [
        (
            "en",
            &[
                "less than 0.5 seconds after today",
                "less than 1.5 seconds after today",
                "less than 1 day and 1.5 seconds after today",
                "less than 90.5 seconds after today",
                "less than 1.001 minutes after today",
                "less than 0.001 hours after today",
            ][..],
        ),
        ("es", &["menos de 1,5 segundos después de hoy"][..]),
        ("nl", &["minder dan 1,5 seconden na vandaag"][..]),
    ] {
        let analyzer = analyzer(language);
        for &query in queries {
            let (filters, _) = rows(&analyzer, query);
            assert!(
                !filters.iter().any(|(surface, _, _, _)| surface == query),
                "{language} {query:?} should not resolve whole query: {filters:?}",
            );
        }
    }
}

/// `no less than` a moved-day length that does not come to whole seconds
/// bounds the second the moved instant lands in from below, as the same
/// bound on a whole length does: 1.5 seconds after today is in 00:00:01.
#[test]
fn no_less_than_a_subsecond_moved_day_length_bounds_its_second() {
    use QueryComparisonOp::Gte;
    let mut failures = Vec::new();
    for (language, query) in [
        ("en", "no less than 1.5 seconds after today"),
        ("en", "not less than 1.5 seconds after today"),
        ("es", "no menos de 1,5 segundos después de hoy"),
        ("nl", "niet minder dan 1,5 seconden na vandaag"),
    ] {
        let row = (query.to_owned(), Gte, Some(local("2026-07-14T00:00:01")), None);
        let got = rows(&analyzer(language), query);
        if got != (vec![row.clone()], String::new()) {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `more than` a length with a fraction of a second after a day is the
/// open bound after the second the moved instant is in: 1.5 seconds
/// after today is in 00:00:01, so the bound holds from 00:00:02 on, as
/// `more than 1 second after today` does. `before` bounds 23:59:58.
#[test]
fn more_than_a_subsecond_moved_day_length_bounds_its_second() {
    use QueryComparisonOp::{Gt, Lt};
    let after = Some(local("2026-07-14T00:00:01"));
    let before = Some(local("2026-07-13T23:59:58"));
    let mut failures = Vec::new();
    for (language, query, op, start, end) in [
        ("en", "more than 1.5 seconds after today", Gt, after, None),
        ("en", "more than 1 second after today", Gt, after, None),
        ("en", "more than 1.5 seconds before today", Lt, None, before),
        ("es", "más de 1,5 segundos después de hoy", Gt, after, None),
        ("es", "más de 1 segundo después de hoy", Gt, after, None),
        ("es", "más de 1,5 segundos antes de hoy", Lt, None, before),
        ("nl", "meer dan 1,5 seconde na vandaag", Gt, after, None),
        ("nl", "meer dan 1,5 seconde voor vandaag", Lt, None, before),
    ] {
        let want = (vec![(query.to_owned(), op, start, end)], String::new());
        let got = rows(&analyzer(language), query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
