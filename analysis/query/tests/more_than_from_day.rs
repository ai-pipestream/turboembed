//! `more than` and `less than` before a day moved forward with `from`
//! read as they do with `after`: `more than 3 days from today` is after
//! the day it lands on, as `more than 3 days after today` is, and `less
//! than 3 days from today` is the days between. The head stays inside
//! the filter in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>, String);

/// A query, its value span, its comparison, its bounds as local times,
/// and the free text left over.
type Want<'a> = (&'a str, &'a str, QueryComparisonOp, Option<&'a str>, Option<&'a str>, &'a str);

/// The one temporal filter of `query` and the free text left over.
fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query}: {filter:?}") };
    (
        filter.surface.clone(),
        query[filter.value_span.range()].to_owned(),
        filter.comparison,
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        plan.free_text,
    )
}

/// Each query, its value span, and the bound it reads, in both profiles.
fn check(rows: &[Want<'_>]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for &(query, value, op, start, end, free) in rows {
            let want = (query.to_owned(), value.to_owned(), op, start.map(local), end.map(local), free.to_owned());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn more_than_a_move_from_a_day_is_after_the_day_it_lands_on() {
    use QueryComparisonOp::Gte;
    // The reference is Tuesday 2026-07-14: three days on is 2026-07-17,
    // so more than three days on starts 2026-07-18.
    check(&[
        ("more than 3 days from today", "more than 3 days from today", Gte, Some("2026-07-18T00:00"), None, ""),
        ("MORE THAN 3 DAYS FROM TODAY", "MORE THAN 3 DAYS FROM TODAY", Gte, Some("2026-07-18T00:00"), None, ""),
        ("more than three days from today", "more than three days from today", Gte, Some("2026-07-18T00:00"), None, ""),
        ("more than 2 weeks from tomorrow", "more than 2 weeks from tomorrow", Gte, Some("2026-07-30T00:00"), None, ""),
        ("more than 2 months from today", "more than 2 months from today", Gte, Some("2026-09-15T00:00"), None, ""),
        ("more than 3 days from monday", "more than 3 days from monday", Gte, Some("2026-07-24T00:00"), None, ""),
    ]);
}

/// Words before the head stay free text, and the head stays in the filter.
#[test]
fn words_before_the_head_stay_free_text() {
    for language in ["en", "es"] {
        let query = "documents more than 3 days from today";
        let want = (
            "more than 3 days from today".to_owned(),
            "more than 3 days from today".to_owned(),
            QueryComparisonOp::Gte,
            Some(local("2026-07-18T00:00")),
            None,
            "documents".to_owned(),
        );
        assert_eq!(row(language, query), want, "{language} {query:?}");
    }
}

#[test]
fn less_than_a_move_from_a_day_is_the_days_between() {
    use QueryComparisonOp::Range;
    check(&[
        (
            "less than 3 days from today",
            "less than 3 days from today",
            Range,
            Some("2026-07-15T00:00"),
            Some("2026-07-17T00:00"),
            "",
        ),
        (
            "less than 2 weeks from tomorrow",
            "less than 2 weeks from tomorrow",
            Range,
            Some("2026-07-16T00:00"),
            Some("2026-07-29T00:00"),
            "",
        ),
        (
            "less than 3 days from christmas",
            "less than 3 days from christmas",
            Range,
            Some("2026-12-26T00:00"),
            Some("2026-12-28T00:00"),
            "",
        ),
    ]);
}

/// Negated `less than` before a day moved with `from` keeps the negation
/// and starts on the moved day, matching `after`.
#[test]
fn negated_less_than_from_a_day_keeps_the_negation() {
    use QueryComparisonOp::Gte;
    check(&[
        ("no less than 3 days from today", "no less than 3 days from today", Gte, Some("2026-07-17T00:00"), None, ""),
        ("not less than 3 days from today", "not less than 3 days from today", Gte, Some("2026-07-17T00:00"), None, ""),
        (
            "no less than 3 days from christmas",
            "no less than 3 days from christmas",
            Gte,
            Some("2026-12-28T00:00"),
            None,
            "",
        ),
        (
            "not less than 3 days from christmas",
            "not less than 3 days from christmas",
            Gte,
            Some("2026-12-28T00:00"),
            None,
            "",
        ),
        (
            "no less than 2 weeks from tomorrow",
            "no less than 2 weeks from tomorrow",
            Gte,
            Some("2026-07-29T00:00"),
            None,
            "",
        ),
        ("no less than 3 days from monday", "no less than 3 days from monday", Gte, Some("2026-07-23T00:00"), None, ""),
        (
            "no less than 3 days from 2026-07-20",
            "no less than 3 days from 2026-07-20",
            Gte,
            Some("2026-07-23T00:00"),
            None,
            "",
        ),
    ]);
}

/// Fractional calendar plus clock lengths shift a day cleanly without
/// dropping bounds.
#[test]
fn more_than_a_fractional_day_and_clock_move_from_a_day() {
    use QueryComparisonOp::Gt;
    check(&[
        (
            "more than 1.5 days and 2 hours from today",
            "more than 1.5 days and 2 hours from today",
            Gt,
            Some("2026-07-15T14:00"),
            None,
            "",
        ),
        (
            "more than 2.5 days and 3 hours from today",
            "more than 2.5 days and 3 hours from today",
            Gt,
            Some("2026-07-16T15:00"),
            None,
            "",
        ),
        (
            "more than 3.5 days and 2 hours from 2026-07-20",
            "more than 3.5 days and 2 hours from 2026-07-20",
            Gt,
            Some("2026-07-23T14:00"),
            None,
            "",
        ),
    ]);
}

/// `from` and `after` read the same bound, and the readings this one
/// follows are unchanged.
#[test]
fn from_reads_as_after_does() {
    use QueryComparisonOp::{Gte, Lt};
    for language in ["en", "es"] {
        for (from, after) in [
            ("more than 3 days from today", "more than 3 days after today"),
            ("less than 3 days from today", "less than 3 days after today"),
            ("no less than 3 days from today", "no less than 3 days after today"),
            ("more than 2 weeks from tomorrow", "more than 2 weeks after tomorrow"),
            ("less than 3 hours from today", "less than 3 hours after today"),
            ("more than 3 days from today.", "more than 3 days after today."),
        ] {
            let (f, a) = (row(language, from), row(language, after));
            assert_eq!((f.2, f.3, f.4, &f.5), (a.2, a.3, a.4, &a.5), "{language} {from:?}");
        }
    }
    check(&[
        ("more than 3 days after today", "more than 3 days after today", Gte, Some("2026-07-18T00:00"), None, ""),
        ("more than 3 days from now", "3 days", Gte, Some("2026-07-18T00:00"), None, ""),
        ("more than 3 days ago", "3 days", Lt, None, Some("2026-07-11T00:00"), ""),
    ]);
}

/// A pure clock length after `less than ... from <day>` opens a window
/// from that day's midnight, matching `after`.
#[test]
fn less_than_a_clock_length_from_a_day_is_a_window_from_midnight() {
    use QueryComparisonOp::Range;
    check(&[
        (
            "less than 3 hours from today",
            "less than 3 hours from today",
            Range,
            Some("2026-07-14T00:00"),
            Some("2026-07-14T03:00"),
            "",
        ),
        (
            "less than 3 hours from monday",
            "less than 3 hours from monday",
            Range,
            Some("2026-07-20T00:00"),
            Some("2026-07-20T03:00"),
            "",
        ),
        (
            "less than 3 hours from 2026-07-20",
            "less than 3 hours from 2026-07-20",
            Range,
            Some("2026-07-20T00:00"),
            Some("2026-07-20T03:00"),
            "",
        ),
        (
            "less than 30 minutes from tomorrow",
            "less than 30 minutes from tomorrow",
            Range,
            Some("2026-07-15T00:00"),
            Some("2026-07-15T00:30"),
            "",
        ),
        (
            "less than 3 hours from july 20, 2026",
            "less than 3 hours from july 20, 2026",
            Range,
            Some("2026-07-20T00:00"),
            Some("2026-07-20T03:00"),
            "",
        ),
        (
            "less than 45 seconds from july 20, 2026",
            "less than 45 seconds from july 20, 2026",
            Range,
            Some("2026-07-20T00:00"),
            Some("2026-07-20T00:00:45"),
            "",
        ),
    ]);
}

/// A mixed calendar and clock length stays separate from whole-day
/// windows and keeps both filters.
#[test]
fn less_than_a_mixed_length_from_a_day_keeps_both_filters() {
    use QueryComparisonOp::{Gte, Lt};
    for language in ["en", "es"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let query = "less than 1 day and 2 hours from july 20, 2026";
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{language} {query}: {f:?}") };
                (f.surface.as_str(), f.comparison, t.value_text.as_str(), t.start_epoch_seconds)
            })
            .collect();
        let want = [
            ("less than 1 day and 2 hours", Lt, "P1DT2H", None),
            ("from july 20, 2026", Gte, "2026-07-20", Some(local("2026-07-20T00:00"))),
        ];
        assert_eq!(got, want, "{language} {query:?}");
        assert_eq!(plan.free_text, "", "{language} {query:?}");
    }
}
