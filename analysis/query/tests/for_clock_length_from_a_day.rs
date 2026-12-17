//! `for N <hours, minutes or seconds> starting <day>` and `for N hours
//! from <day>` run from the start of that day, as `less than 3 hours
//! after today` does. Both default profiles read them as one range over
//! the whole query.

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
fn a_clock_length_from_a_day_runs_from_its_start() {
    check(&[
        ("for 3 hours from today", "2026-07-14T00:00", "2026-07-14T03:00"),
        ("2 hours starting tomorrow", "2026-07-15T00:00", "2026-07-15T02:00"),
        ("2 Hours Starting Tomorrow", "2026-07-15T00:00", "2026-07-15T02:00"),
        ("for 2 hours, from tomorrow", "2026-07-15T00:00", "2026-07-15T02:00"),
        ("30 minutes starting tomorrow", "2026-07-15T00:00", "2026-07-15T00:30"),
        ("36 hours starting tomorrow", "2026-07-15T00:00", "2026-07-16T12:00"),
        ("2 hours starting today", "2026-07-14T00:00", "2026-07-14T02:00"),
        ("2 hours starting monday", "2026-07-20T00:00", "2026-07-20T02:00"),
        ("2 hours starting july 20", "2026-07-20T00:00", "2026-07-20T02:00"),
        ("2 hours beginning tomorrow", "2026-07-15T00:00", "2026-07-15T02:00"),
    ]);
}

/// A `for` before `starting` is not part of the rule, as with `for 3
/// days starting tomorrow`: the English profile drops it as a filler word
/// and the Spanish profile keeps it as free text.
#[test]
fn a_leading_for_reads_as_it_does_before_a_day_length() {
    let mut failures = Vec::new();
    for (query, start, end, es_free) in [
        ("for 2 hours starting tomorrow", "2026-07-15T00:00", "2026-07-15T02:00", "for"),
        ("For 2 Hours Starting Tomorrow", "2026-07-15T00:00", "2026-07-15T02:00", "For"),
        ("for 3 days starting tomorrow", "2026-07-15T00:00", "2026-07-18T00:00", "for"),
    ] {
        let row = (query[4..].to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
        for (language, free) in [("en", ""), ("es", es_free)] {
            let want = (vec![row.clone()], free.to_owned());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A length in days still covers whole days.
#[test]
fn a_day_length_from_a_day_stays_whole_days() {
    check(&[
        ("for 3 days from today", "2026-07-14T00:00", "2026-07-17T00:00"),
        ("2 weeks starting tomorrow", "2026-07-15T00:00", "2026-07-29T00:00"),
    ]);
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "for 2 hours starting tomorrow",
            "for 2 hours\nstarting tomorrow",
            "for 2 hours, starting tomorrow",
            "from tomorrow for 2 hours",
            "for 2 hours starting at 9 tomorrow",
            "durante 2 horas a partir de mañana",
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

/// An upper head or a sign before the length compares the length: `less
/// than 3 hours starting tomorrow` keeps its comparison on the length and
/// builds no span from the day's 00:00. `within` is no comparison and
/// keeps the span.
#[test]
fn a_compared_clock_length_keeps_its_comparison() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte, Range};
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, length, op) in [
            ("less than 3 hours starting tomorrow", "3 hours", Lt),
            ("no more than 3 hours starting tomorrow", "3 hours", Lte),
            ("under 3 hours starting tomorrow", "3 hours", Lt),
            ("at most 3 hours starting tomorrow", "3 hours", Lte),
            ("for less than 3 hours starting tomorrow", "3 hours", Lt),
            ("less than 3 hours beginning tomorrow", "3 hours", Lt),
            ("less than 3 hours beginning on monday", "3 hours", Lt),
            ("less than 30 minutes starting tomorrow", "30 minutes", Lt),
            ("not more than 3 hours beginning tomorrow", "3 hours", Lte),
            ("< 3 hours starting tomorrow", "3 hours", Lt),
            ("> 3 hours starting tomorrow", "3 hours", Gt),
            (">= 3 hours starting tomorrow", "3 hours", Gte),
            ("<= 30 minutes starting today", "30 minutes", Lte),
            ("\u{2264} 3 hours starting tomorrow", "3 hours", Lte),
            // The tail of a longer length is no span of its own.
            ("at most 2 hours and 30 minutes starting tomorrow", "2 hours and 30 minutes", Lte),
            ("less than 1 hour 30 minutes starting tomorrow", "1 hour 30 minutes", Lt),
            ("at most 2 hours, and 30 minutes starting tomorrow", "2 hours, and 30 minutes", Lte),
            ("at most 2h and 30 minutes starting tomorrow", "2h and 30 minutes", Lte),
            ("at most 2h 30 minutes starting tomorrow", "2h 30 minutes", Lte),
            ("less than 2h, 30 minutes starting tomorrow", "2h, 30 minutes", Lt),
            ("less than half an hour starting tomorrow", "half an hour", Lt),
            ("at most half an hour and 30 minutes starting tomorrow", "half an hour and 30 minutes", Lte),
            ("less than one half hour starting tomorrow", "one half hour", Lt),
            ("less than 2 and a half hours starting tomorrow", "2 and a half hours", Lt),
        ] {
            let (got, _) = rows(&analyzer, query);
            // The compared filter is the length alone, not the span's words.
            let kept = got.iter().any(|(surface, o, ..)| {
                *o == op && surface.contains(length) && !surface.contains("starting") && !surface.contains("beginning")
            });
            let span = got.iter().any(|(_, o, ..)| *o == Range);
            if !kept || span {
                failures.push(format!("{language} {query:?}: got {got:?}, want {op:?} on {length:?} and no span"));
            }
        }
        let (got, _) = rows(&analyzer, "within 3 hours starting tomorrow");
        let span = (
            "3 hours starting tomorrow".to_owned(),
            Range,
            Some(local("2026-07-15T00:00")),
            Some(local("2026-07-15T03:00")),
        );
        if got != vec![span] {
            failures.push(format!("{language} within: got {got:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A lower head before a clock length from a whole day is on or after
/// that day's 00:00 moved by the length, as before `<length> after
/// <day>`: one filter over the whole query and no free text.
#[test]
fn a_lower_head_before_a_clock_length_from_a_day_is_on_or_after_its_end() {
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, start) in [
            ("more than 3 hours starting tomorrow", "2026-07-15T03:00"),
            ("at least 3 hours starting tomorrow", "2026-07-15T03:00"),
            ("no less than 2 hours starting tomorrow", "2026-07-15T02:00"),
            ("not less than 3 hours starting tomorrow", "2026-07-15T03:00"),
            ("no fewer than 3 hours starting tomorrow", "2026-07-15T03:00"),
            ("over 3 hours starting tomorrow", "2026-07-15T03:00"),
            ("at least 2 hours starting today", "2026-07-14T02:00"),
            ("no less than 2 hours starting monday", "2026-07-20T02:00"),
            ("more than 30 minutes starting tomorrow", "2026-07-15T00:30"),
            ("at least 1 hour and 30 minutes beginning tomorrow", "2026-07-15T01:30"),
            ("at least 2 hours starting from tomorrow", "2026-07-15T02:00"),
            ("at least 2 hours starting july 20", "2026-07-20T02:00"),
        ] {
            let row = (query.to_owned(), QueryComparisonOp::Gte, Some(local(start)), None);
            let got = rows(&analyzer, query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A calendar period before a length is no length it continues, and a
/// length that is no whole number of seconds builds no span.
#[test]
fn a_period_before_a_length_keeps_the_span_and_a_sub_second_length_builds_none() {
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, span, start, end) in [
            (
                "this week, 2 hours starting tomorrow",
                "2 hours starting tomorrow",
                "2026-07-15T00:00",
                "2026-07-15T02:00",
            ),
            (
                "every day, 30 minutes starting tomorrow",
                "30 minutes starting tomorrow",
                "2026-07-15T00:00",
                "2026-07-15T00:30",
            ),
            (
                "last week and 2 hours starting tomorrow",
                "2 hours starting tomorrow",
                "2026-07-15T00:00",
                "2026-07-15T02:00",
            ),
            ("this week for 2 hours from today", "for 2 hours from today", "2026-07-14T00:00", "2026-07-14T02:00"),
        ] {
            let (got, _) = rows(&analyzer, query);
            let want = (span.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
            if !got.contains(&want) {
                failures.push(format!("{language} {query:?}: got {got:?}, want {want:?}"));
            }
        }
        for query in ["0.5 seconds starting tomorrow", "for 0.5 seconds from today"] {
            let (got, _) = rows(&analyzer, query);
            if got.iter().any(|(_, op, ..)| *op == QueryComparisonOp::Range) {
                failures.push(format!("{language} {query:?}: got {got:?}, want no range"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
