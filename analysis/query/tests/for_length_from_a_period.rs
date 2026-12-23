//! `2 weeks starting next month` and `2 hours starting 2027`: a length
//! from a week, weekend, month, quarter or year starts on that period's
//! first day, at 00:00 for a length in hours, minutes or seconds. A
//! length never starts on a season or fiscal year, so the length and
//! the start read as their words do on their own.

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

/// Each query is one range filter over the whole query with the bounds
/// given, in both profiles.
fn check(want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, start, end) in want {
            let row = (query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_day_length_from_a_period_starts_on_its_first_day() {
    check(&[
        ("2 weeks starting next month", "2026-08-01T00:00", "2026-08-15T00:00"),
        ("3 days starting next month", "2026-08-01T00:00", "2026-08-04T00:00"),
        ("2 Weeks Starting Next Month", "2026-08-01T00:00", "2026-08-15T00:00"),
        ("2 weeks beginning next month", "2026-08-01T00:00", "2026-08-15T00:00"),
        ("for 3 days from next month", "2026-08-01T00:00", "2026-08-04T00:00"),
        ("2 weeks starting this month", "2026-07-01T00:00", "2026-07-15T00:00"),
        ("2 weeks starting august", "2026-08-01T00:00", "2026-08-15T00:00"),
        ("2 weeks starting march", "2026-03-01T00:00", "2026-03-15T00:00"),
        ("2 weeks starting august 2027", "2027-08-01T00:00", "2027-08-15T00:00"),
        ("2 weeks starting this week", "2026-07-13T00:00", "2026-07-27T00:00"),
        ("2 weeks starting next week", "2026-07-20T00:00", "2026-08-03T00:00"),
        ("2 weeks starting week 31", "2026-07-27T00:00", "2026-08-10T00:00"),
        ("2 weeks starting the last week of july", "2026-07-27T00:00", "2026-08-10T00:00"),
        ("2 weeks starting next fortnight", "2026-07-27T00:00", "2026-08-10T00:00"),
        ("3 days starting this weekend", "2026-07-18T00:00", "2026-07-21T00:00"),
        ("3 days starting next weekend", "2026-07-25T00:00", "2026-07-28T00:00"),
        ("2 weeks starting next quarter", "2026-10-01T00:00", "2026-10-15T00:00"),
        ("2 weeks starting Q4 2026", "2026-10-01T00:00", "2026-10-15T00:00"),
        ("2 weeks starting Q1", "2027-01-01T00:00", "2027-01-15T00:00"),
        ("2 weeks starting the first quarter of next year", "2027-01-01T00:00", "2027-01-15T00:00"),
        ("2 weeks starting 2019 H2", "2019-07-01T00:00", "2019-07-15T00:00"),
        ("2 weeks starting 2027", "2027-01-01T00:00", "2027-01-15T00:00"),
        ("2 weeks starting next year", "2027-01-01T00:00", "2027-01-15T00:00"),
        ("2 weeks starting the 90s", "1990-01-01T00:00", "1990-01-15T00:00"),
    ]);
}

#[test]
fn a_clock_length_from_a_period_starts_at_its_first_midnight() {
    check(&[
        ("2 hours starting next week", "2026-07-20T00:00", "2026-07-20T02:00"),
        ("2 hours starting next month", "2026-08-01T00:00", "2026-08-01T02:00"),
        ("36 hours starting next month", "2026-08-01T00:00", "2026-08-02T12:00"),
        ("2 hours starting next quarter", "2026-10-01T00:00", "2026-10-01T02:00"),
        ("2 hours starting 2027", "2027-01-01T00:00", "2027-01-01T02:00"),
        ("30 minutes starting 2027", "2027-01-01T00:00", "2027-01-01T00:30"),
        ("2 hours beginning next weekend", "2026-07-25T00:00", "2026-07-25T02:00"),
        ("2 hours starting the 90s", "1990-01-01T00:00", "1990-01-01T02:00"),
    ]);
}

/// A month with no year reads as its first day written out does. A day
/// length counts in the reference's year, and a clock length takes the
/// next such day: `30 minutes starting march` was 2026-03-01 while `30
/// minutes starting march 1` was 2027-03-01.
#[test]
fn a_length_from_a_month_with_no_year_reads_as_its_first_day_written_out() {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (month, start, end) in [
            ("30 minutes starting march", "2027-03-01T00:00", "2027-03-01T00:30"),
            ("2 hours starting march", "2027-03-01T00:00", "2027-03-01T02:00"),
            ("1 day and 2 hours starting march", "2027-03-01T00:00", "2027-03-02T02:00"),
            ("2 hours starting july", "2027-07-01T00:00", "2027-07-01T02:00"),
            ("2 hours starting september", "2026-09-01T00:00", "2026-09-01T02:00"),
            ("2 weeks starting march", "2026-03-01T00:00", "2026-03-15T00:00"),
            ("3 days starting september", "2026-09-01T00:00", "2026-09-04T00:00"),
        ] {
            let day = format!("{month} 1");
            let bounds = (QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
            for query in [month, day.as_str()] {
                let want = (vec![(query.to_owned(), bounds.0, bounds.1, bounds.2)], String::new());
                let got = rows(&analyzer, query);
                if got != want {
                    failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A season or fiscal year start refuses the rule: the filters and the
/// free text are those of the length and of the rest, each analyzed on
/// its own. The length keeps its own filter. A season with a year is a
/// bound of its own beside it (`starting summer 2027`, see
/// season_year_bounds.rs); a fiscal year has no dates, so the query leaves
/// `starting FY2027` in free text.
#[test]
fn a_start_with_no_dates_reads_as_its_words() {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (length, rest) in
            [("2 hours", "starting next summer"), ("2 weeks", "starting summer 2027"), ("2 weeks", "starting FY2027")]
        {
            let query = format!("{length} {rest}");
            let (mut want, _) = rows(&analyzer, length);
            let (rest_rows, rest_free) = rows(&analyzer, rest);
            let length_reads = want.len() == 1;
            want.extend(rest_rows);
            let got = rows(&analyzer, &query);
            if got != (want.clone(), rest_free.clone()) || !length_reads {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {:?}", (want, rest_free)));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "2 weeks starting next month",
            "2 weeks\nstarting next month",
            "2 weeks, starting next month",
            "2 weeks starting next month.",
            "for 2 hours starting next month",
            "2 hours starting next month at 9",
            "2 weeks starting next summer",
            "2 weeks starting the year to date",
            "2 semanas a partir del mes que viene",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}

/// A part of the day after a length from a period stays apart from the
/// span, which starts on the period's first day as it does with no part:
/// only a day point takes the part as its start (`2 hours starting
/// tomorrow morning`). A head before the length binds as it does with no
/// part either.
#[test]
fn a_part_after_a_period_stays_apart_from_its_span() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let span = |surface: &str, op, start: &str, end: Option<&str>| {
        (surface.to_owned(), op, Some(local(start)), end.map(local))
    };
    let morning = |surface: &str| span(surface, Range, "1970-01-01T08:00", Some("1970-01-01T12:00"));
    let length = |surface: &str| (surface.to_owned(), Lt, None, None);
    let want: [(&str, Vec<Row>); 9] = [
        (
            "2 weeks starting next month morning",
            vec![
                span("2 weeks starting next month", Range, "2026-08-01T00:00", Some("2026-08-15T00:00")),
                morning("morning"),
            ],
        ),
        (
            "2 weeks starting next month in the morning",
            vec![
                span("2 weeks starting next month", Range, "2026-08-01T00:00", Some("2026-08-15T00:00")),
                morning("in the morning"),
            ],
        ),
        (
            "less than 2 weeks starting next month",
            vec![span("less than 2 weeks starting next month", Range, "2026-08-01T00:00", Some("2026-08-15T00:00"))],
        ),
        (
            "less than 2 weeks starting next month morning",
            vec![
                span("less than 2 weeks starting next month", Range, "2026-08-01T00:00", Some("2026-08-15T00:00")),
                morning("morning"),
            ],
        ),
        (
            "more than 2 weeks starting next month morning",
            vec![span("more than 2 weeks starting next month", Gte, "2026-08-15T00:00", None), morning("morning")],
        ),
        (
            "3 hours starting next month morning",
            vec![
                span("3 hours starting next month", Range, "2026-08-01T00:00", Some("2026-08-01T03:00")),
                morning("morning"),
            ],
        ),
        (
            "less than 3 hours starting next month morning",
            vec![
                length("less than 3 hours"),
                span("starting next month", Gte, "2026-08-01T00:00", None),
                morning("morning"),
            ],
        ),
        (
            "2 hours starting next week morning",
            vec![
                span("2 hours starting next week", Range, "2026-07-20T00:00", Some("2026-07-20T02:00")),
                morning("morning"),
            ],
        ),
        (
            "less than 2 hours starting next week morning",
            vec![
                length("less than 2 hours"),
                span("starting next week", Gte, "2026-07-20T00:00", None),
                morning("morning"),
            ],
        ),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, rows_wanted) in &want {
            let got = rows(&analyzer, query);
            if got != (rows_wanted.clone(), String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {rows_wanted:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
