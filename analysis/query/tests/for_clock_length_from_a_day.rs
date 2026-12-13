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
