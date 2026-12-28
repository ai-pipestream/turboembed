//! A length from a clock start (`for ... from today at 9`) goes
//! through the same exact-move refusal as a moved point: a fraction of
//! a day beside a part with no fixed length (`1 month and 1.5 days`)
//! reads nothing instead of a calendar-mixed range, as `1 month and 1.5
//! days from today` reads nothing. A window of a fraction of a second has
//! no end inside a second, so none is built: from `now` its words stay
//! free text, and from a day at a clock the length and the start read
//! apart, as they do from a day. Lengths that do move exactly (a fraction
//! of a day alone, whole months with whole days or hours) still read.
//! Reference date 2026-07-14.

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

/// No temporal filter of `query` reads `length`, in any profile.
fn check_refused(want: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for &(query, length) in want {
            let plan = analyzer.analyze(query).unwrap();
            let read: Vec<_> = plan
                .filters
                .iter()
                .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)) && f.surface.contains(length))
                .collect();
            if !read.is_empty() {
                failures.push(format!("{language} {query:?}: {length:?} read as {:?}", rows(&analyzer, query)));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn fractional_lengths_from_a_clock_read_nothing() {
    check_refused(&[
        // The issue row: it once resolved a month and 36 hours.
        ("for 1 month and 1.5 days from today at 9", "1 month and 1.5 days"),
        // The same mixtures from every clock start the path serves.
        ("for 2 months and half a day from today at 9", "2 months and half a day"),
        ("for 1 year and 0.5 days from today at 9", "1 year and 0.5 days"),
        ("for 1 month and 1.5 days from tomorrow at 9", "1 month and 1.5 days"),
        ("for 1 month and 1.5 days from now", "1 month and 1.5 days"),
        ("for 1 month and 1.5 days from 5pm", "1 month and 1.5 days"),
        ("for 0.5 seconds from now", "0.5 seconds"),
        ("for 0.5 months from today at 9", "0.5 months"),
        // The moved point these lengths are refused as, pinned beside them.
        ("1 month and 1.5 days from today", "1 month and 1.5 days"),
    ]);
}

/// A window of a fraction of a second from a day at a clock builds no
/// span, so the length reads as a duration and the start as a bound, as
/// `for 1.5 seconds from tomorrow` reads; no point is moved by the length.
#[test]
fn a_fraction_of_a_second_from_a_clock_start_reads_apart() {
    use QueryComparisonOp::{Eq, Gte};
    let nine = Some(local("2026-07-14T09:00"));
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, length) in
            [("for 0.5 seconds from today at 9", "0.5 seconds"), ("for 1.5 seconds from today at 9", "1.5 seconds")]
        {
            let want = vec![(length.to_owned(), Eq, None, None), ("from today at 9".to_owned(), Gte, nine, None)];
            assert_eq!(rows(&analyzer, query).0, want, "{language} {query:?}");
        }
    }
}

#[test]
fn exact_lengths_from_a_clock_still_read() {
    use QueryComparisonOp::Range;
    let en = analyzer("en");
    for (query, start, end) in [
        ("for 2 seconds from today at 9", "2026-07-14T09:00:00", "2026-07-14T09:00:02"),
        ("for 1.5 minutes from today at 9", "2026-07-14T09:00:00", "2026-07-14T09:01:30"),
        ("for 1.01 minutes and 1.4 seconds from today at 9", "2026-07-14T09:00:00", "2026-07-14T09:01:02"),
        ("for 1.5 hours from today at 9", "2026-07-14T09:00:00", "2026-07-14T10:30:00"),
        ("for 0.5 days from today at 9", "2026-07-14T09:00:00", "2026-07-14T21:00:00"),
        ("for 1.5 days from today at 9", "2026-07-14T09:00:00", "2026-07-15T21:00:00"),
        ("for 1 week and 1.5 days from today at 9", "2026-07-14T09:00:00", "2026-07-22T21:00:00"),
        ("for 1 day from today at 9", "2026-07-14T09:00:00", "2026-07-15T09:00:00"),
        ("for 1 month from today at 9", "2026-07-14T09:00:00", "2026-08-14T09:00:00"),
        ("for 1 month and 2 days from today at 9", "2026-07-14T09:00:00", "2026-08-16T09:00:00"),
        ("for 1 month and 36 hours from today at 9", "2026-07-14T09:00:00", "2026-08-15T21:00:00"),
        ("for 2 seconds from now", "2026-07-14T00:00:00", "2026-07-14T00:00:02"),
        ("for 1.5 days from 5pm", "2026-07-14T17:00:00", "2026-07-16T05:00:00"),
    ] {
        let want = (query.to_owned(), Range, Some(local(start)), Some(local(end)));
        assert_eq!(rows(&en, query), (vec![want], String::new()), "{query}");
    }
}
