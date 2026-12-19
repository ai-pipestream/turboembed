//! A comparison takes a digit length and a half as its length, as it
//! takes `one and a half` or `1.5`: `less than 1 and a half days after
//! today` is the span from today to 12:00 tomorrow, not `1 and a half
//! days after today` with `less than` left over, and `more than 1 and a
//! half days after today` bounds the query after that instant.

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

/// Each query reads as one filter over the whole query with the
/// comparison and bounds given, and no free text, in `en` and `es`.
fn check_whole(want: &[(&str, QueryComparisonOp, Option<&str>, Option<&str>)]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let got = rows(&analyzer, query);
            let row = (query.to_string(), op, start.map(local), end.map(local));
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {row:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn less_than_a_digit_and_a_half_days_after_a_day_is_the_span_to_it() {
    use QueryComparisonOp::Range;
    let (today, noon) = (Some("2026-07-14T00:00"), Some("2026-07-15T12:00"));
    check_whole(&[
        ("less than 1 and a half days after today", Range, today, noon),
        ("LESS THAN 1 AND A HALF DAYS AFTER TODAY", Range, today, noon),
        ("less than 1 and half days after today", Range, today, noon),
        ("less than one and a half days after today", Range, today, noon),
        ("less than 1.5 days after today", Range, today, noon),
        ("less than 2 and a half weeks after today", Range, today, Some("2026-07-31T12:00")),
        ("less than 3 and a half hours after today", Range, today, Some("2026-07-14T03:30")),
    ]);
}

#[test]
fn more_than_a_digit_and_a_half_days_bounds_the_query_past_it() {
    use QueryComparisonOp::{Gt, Lt};
    check_whole(&[
        ("more than 1 and a half days after today", Gt, Some("2026-07-15T12:00"), None),
        ("more than 1.5 days after today", Gt, Some("2026-07-15T12:00"), None),
        ("more than 1 and a half weeks after today", Gt, Some("2026-07-24T12:00"), None),
        ("more than 1 and a half days before today", Lt, None, Some("2026-07-12T12:00")),
        ("more than 2 and a half weeks before today", Lt, None, Some("2026-06-26T12:00")),
    ]);
}

/// A half on the next line reads as it does after `one`: the span from
/// today to 12:00 tomorrow.
#[test]
fn a_digit_and_a_half_across_a_line_break_reads_as_one_and_a_half() {
    let (today, noon) = (Some("2026-07-14T00:00"), Some("2026-07-15T12:00"));
    check_whole(&[("less than 1 and a\nhalf days after today", QueryComparisonOp::Range, today, noon)]);
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let query = "less than 1 and a\nhalf days after today";
        let twin = rows(&analyzer, "less than one and a\nhalf days after today");
        let bounds = |r: &(Vec<Row>, String)| r.0.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
        let got = rows(&analyzer, query);
        assert_eq!(bounds(&got), bounds(&twin), "{language} {query:?}: {got:?}");
        assert_eq!(got.0.len(), 1, "{language} {query:?}: {got:?}");
        assert_eq!(got.0[0].0, query, "{language}: {got:?}");
    }
}

/// A month and a half has no exact length, so the comparison is refused
/// as a whole phrase, as `less than 1.5 months after today` is.
#[test]
fn less_than_a_digit_and_a_half_months_is_refused() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in ["less than 1 and a half months after today", "more than 2 and a half years after today"] {
            let (got, free) = rows(&analyzer, query);
            assert!(got.is_empty() && free.contains("today"), "{language} {query:?}: {got:?}, free {free:?}");
        }
    }
}
