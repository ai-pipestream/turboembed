//! A fraction of a day or a week that moves a day or opens a window of
//! days is that many hours (`Duration::exact`), counted from the day's
//! 00:00: `1.5 days after today` and `in 1.5 days` are 12:00 tomorrow,
//! as `in 36 hours` is from a reference at midnight, and `1.5 days ago`
//! is 12:00 two days back. A window of days keeps the first day its
//! whole-day form opens on and ends the exact length later: `next 1.5
//! days` runs from tomorrow's 00:00 to the day after at 12:00, as `next
//! 2 days` runs from tomorrow; `within 1.5 days` and `last 1.5 days`
//! run from and to today's 00:00, as `within 2 days` and `last 2 days`
//! do. Spanish reads the same way, and both default profiles read each
//! query as one filter over the whole query.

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
fn a_fraction_of_days_moves_a_day_by_that_many_hours() {
    use QueryComparisonOp::Range;
    check(&[
        ("1.5 days after today", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("1.5 days after tomorrow", Range, Some("2026-07-16T12:00"), Some("2026-07-16T13:00")),
        ("1.5 days from today", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("1.5 days before christmas", Range, Some("2026-12-23T12:00"), Some("2026-12-23T13:00")),
        ("2.5 weeks after today", Range, Some("2026-07-31T12:00"), Some("2026-07-31T13:00")),
        ("1,5 días después de hoy", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("1,5 días antes de navidad", Range, Some("2026-12-23T12:00"), Some("2026-12-23T13:00")),
    ]);
}

#[test]
fn a_fraction_of_days_from_now_is_that_many_hours() {
    use QueryComparisonOp::Range;
    check(&[
        ("in 1.5 days", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("in 2.5 weeks", Range, Some("2026-07-31T12:00"), Some("2026-07-31T13:00")),
        ("1.5 days from now", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("1.5 days later", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("1.5 days ago", Range, Some("2026-07-12T12:00"), Some("2026-07-12T13:00")),
        ("en 1,5 días", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("hace 1,5 días", Range, Some("2026-07-12T12:00"), Some("2026-07-12T13:00")),
    ]);
}

#[test]
fn a_window_of_a_fraction_of_days_ends_that_many_hours_on() {
    use QueryComparisonOp::Range;
    check(&[
        ("next 1.5 days", Range, Some("2026-07-15T00:00"), Some("2026-07-16T12:00")),
        ("next 2.5 weeks", Range, Some("2026-07-15T00:00"), Some("2026-08-01T12:00")),
        ("within 1.5 days", Range, Some("2026-07-14T00:00"), Some("2026-07-15T12:00")),
        ("last 1.5 days", Range, Some("2026-07-12T12:00"), Some("2026-07-14T00:00")),
        ("past 1.5 days", Range, Some("2026-07-12T12:00"), Some("2026-07-14T00:00")),
        ("próximos 1,5 días", Range, Some("2026-07-15T00:00"), Some("2026-07-16T12:00")),
        ("dentro de 1,5 días", Range, Some("2026-07-14T00:00"), Some("2026-07-15T12:00")),
        ("últimos 1,5 días", Range, Some("2026-07-12T12:00"), Some("2026-07-14T00:00")),
    ]);
}

/// The whole-day forms next to them keep their readings.
#[test]
fn whole_days_keep_their_readings() {
    use QueryComparisonOp::Range;
    check(&[
        ("2 days after today", Range, Some("2026-07-16T00:00"), Some("2026-07-17T00:00")),
        ("in 2 days", Range, Some("2026-07-16T00:00"), Some("2026-07-17T00:00")),
        ("2 days ago", Range, Some("2026-07-12T00:00"), Some("2026-07-13T00:00")),
        ("in 36 hours", Range, Some("2026-07-15T12:00"), Some("2026-07-15T13:00")),
        ("next 2 days", Range, Some("2026-07-15T00:00"), Some("2026-07-17T00:00")),
        ("next 36 hours", Range, Some("2026-07-14T00:00"), Some("2026-07-15T12:00")),
        ("within 2 days", Range, Some("2026-07-14T00:00"), Some("2026-07-16T00:00")),
        ("last 2 days", Range, Some("2026-07-12T00:00"), Some("2026-07-14T00:00")),
    ]);
}

/// The Dutch profile moves a day and opens a window by a fraction of a
/// day the same way.
#[test]
fn dutch_reads_a_fraction_of_days_as_hours() {
    use QueryComparisonOp::Range;
    let want = [
        ("1,5 dag na vandaag", "2026-07-15T12:00", "2026-07-15T13:00"),
        ("over 1,5 dag", "2026-07-15T12:00", "2026-07-15T13:00"),
        ("1,5 dag geleden", "2026-07-12T12:00", "2026-07-12T13:00"),
        ("komende 1,5 dag", "2026-07-15T00:00", "2026-07-16T12:00"),
        ("binnen 1,5 dag", "2026-07-14T00:00", "2026-07-15T12:00"),
    ];
    let analyzer = analyzer("nl");
    let mut failures = Vec::new();
    for (query, start, end) in want {
        let row = (query.to_owned(), Range, Some(local(start)), Some(local(end)));
        let got = rows(&analyzer, query);
        if got != (vec![row.clone()], String::new()) {
            failures.push(format!("nl {query:?}:\n   got {got:?}\n  want [{row:?}]"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A fraction whose exact length is whole seconds moves by those
/// seconds however long it is: 30.01 days is 720 hours and 864 seconds,
/// past the count of thousandths of a second an `i32` holds.
#[test]
fn a_long_fraction_of_days_moves_by_its_exact_length() {
    use QueryComparisonOp::Range;
    check(&[
        ("in 30.01 days", Range, Some("2026-08-13T00:14:24"), Some("2026-08-13T00:14:25")),
        ("30.01 days after today", Range, Some("2026-08-13T00:14:24"), Some("2026-08-13T00:14:25")),
        ("30.01 days ago", Range, Some("2026-06-13T23:45:36"), Some("2026-06-13T23:45:37")),
        ("next 30.01 days", Range, Some("2026-07-15T00:00"), Some("2026-08-14T00:14:24")),
        ("within 30.01 days", Range, Some("2026-07-14T00:00"), Some("2026-08-13T00:14:24")),
    ]);
}

/// A weekday next to a fraction of days is its own filter, as it is next
/// to `36 hours` and in Spanish: the weekday is picked in the week of a
/// day moved by whole days, and a fraction moves by hours. A whole-day
/// move keeps the weekday in its week.
#[test]
fn a_weekday_is_not_folded_into_a_fraction_of_days() {
    use QueryComparisonOp::Range;
    type Filter<'a> = (&'a str, (QueryComparisonOp, &'a str, &'a str));
    let sunday = (Range, "2026-07-19T00:00", "2026-07-20T00:00");
    let noon = (Range, "2026-07-15T12:00", "2026-07-15T13:00");
    let want: [(&str, &[Filter]); 4] = [
        ("Sunday 1.5 days after today", &[("Sunday", sunday), ("1.5 days after today", noon)]),
        ("1.5 days after today on Sunday", &[("1.5 days after today", noon), ("on Sunday", sunday)]),
        ("domingo 1,5 días después de hoy", &[("domingo", sunday), ("1,5 días después de hoy", noon)]),
        (
            "Sunday 2 days after today",
            &[("Sunday 2 days after today", (Range, "2026-07-12T00:00", "2026-07-13T00:00"))],
        ),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, filters) in &want {
            let want: Vec<Row> = filters
                .iter()
                .map(|&(surface, (op, start, end))| (surface.to_owned(), op, Some(local(start)), Some(local(end))))
                .collect();
            let got = rows(&analyzer, query);
            if got != (want.clone(), String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A mixed day-and-clock window keeps the reference instant, matching
/// its whole-day-and-hours spelling, while a pure day fraction stays
/// anchored on midnight.
#[test]
fn a_mixed_day_and_clock_window_keeps_the_reference_instant() {
    use QueryComparisonOp::Range;
    let reference = DateTime::parse("2026-07-14T09:30").unwrap();
    let mut failures = Vec::new();
    for (language, cases) in [
        (
            "en",
            &[
                ("next 1 day and 15 hours", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("next 1.5 days and 3 hours", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("within 1 day and 15 hours", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("within 1.5 days and 3 hours", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("last 1 day and 15 hours", "2026-07-12T18:30", "2026-07-14T09:30"),
                ("last 1.5 days and 3 hours", "2026-07-12T18:30", "2026-07-14T09:30"),
                ("next 1.5 days", "2026-07-15T00:00", "2026-07-16T12:00"),
                ("within 1.5 days", "2026-07-14T00:00", "2026-07-15T12:00"),
                ("last 1.5 days", "2026-07-12T12:00", "2026-07-14T00:00"),
            ][..],
        ),
        (
            "es",
            &[
                ("próximos 1 día y 15 horas", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("próximos 1,5 días y 3 horas", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("dentro de 1 día y 15 horas", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("dentro de 1,5 días y 3 horas", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("últimos 1 día y 15 horas", "2026-07-12T18:30", "2026-07-14T09:30"),
                ("últimos 1,5 días y 3 horas", "2026-07-12T18:30", "2026-07-14T09:30"),
            ][..],
        ),
        (
            "nl",
            &[
                ("komende 1 dag en 15 uur", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("komende 1,5 dag en 3 uur", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("binnen 1 dag en 15 uur", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("binnen 1,5 dag en 3 uur", "2026-07-14T09:30", "2026-07-16T00:30"),
                ("laatste 1 dag en 15 uur", "2026-07-12T18:30", "2026-07-14T09:30"),
                ("laatste 1,5 dag en 3 uur", "2026-07-12T18:30", "2026-07-14T09:30"),
            ][..],
        ),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_datetime(reference)
            .build()
            .unwrap();
        for &(query, start, end) in cases {
            let row = (query.to_owned(), Range, Some(local(start)), Some(local(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
