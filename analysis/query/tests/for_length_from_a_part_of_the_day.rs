//! `N <length> starting <part of a day>` runs from the start of that
//! part, at the hour the grammar gives the part when it stands alone:
//! `tomorrow morning` begins at 08:00 and `tonight` at 20:00. Both
//! default profiles read it as one range over the whole query.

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
fn a_clock_length_from_a_part_of_a_day_runs_from_the_start_of_the_part() {
    check(&[
        ("2 hours starting tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("2 Hours Starting Tomorrow Morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("2 hours beginning tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("for 2 hours from tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("30 minutes starting tomorrow morning", "2026-07-15T08:00", "2026-07-15T08:30"),
        ("2 hours starting this morning", "2026-07-14T08:00", "2026-07-14T10:00"),
        ("2 hours starting tomorrow afternoon", "2026-07-15T12:00", "2026-07-15T14:00"),
        ("2 hours starting this evening", "2026-07-14T16:00", "2026-07-14T18:00"),
        ("2 hours starting tomorrow evening", "2026-07-15T16:00", "2026-07-15T18:00"),
        ("2 hours starting tonight", "2026-07-14T20:00", "2026-07-14T22:00"),
        ("2 hours starting tomorrow night", "2026-07-15T20:00", "2026-07-15T22:00"),
        ("6 hours starting tomorrow night", "2026-07-15T20:00", "2026-07-16T02:00"),
        ("2 hours starting monday morning", "2026-07-20T08:00", "2026-07-20T10:00"),
        ("2 hours starting july 20 in the morning", "2026-07-20T08:00", "2026-07-20T10:00"),
    ]);
}

/// A length in days runs from the start of the part too.
#[test]
fn a_day_length_from_a_part_of_a_day_runs_from_the_start_of_the_part() {
    check(&[
        ("3 days starting tomorrow morning", "2026-07-15T08:00", "2026-07-18T08:00"),
        ("2 weeks starting tonight", "2026-07-14T20:00", "2026-07-28T20:00"),
    ]);
}

/// A `for` before `starting` is not part of the rule, as with `for 2
/// hours starting tomorrow`: the English profile drops it as a filler
/// word and the Spanish profile keeps it as free text.
#[test]
fn a_leading_for_reads_as_it_does_before_a_day() {
    let mut failures = Vec::new();
    for (query, start, end) in [
        ("for 2 hours starting tomorrow morning", "2026-07-15T08:00", "2026-07-15T10:00"),
        ("for 2 hours starting tonight", "2026-07-14T20:00", "2026-07-14T22:00"),
    ] {
        let row = (query[4..].to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)));
        for (language, free) in [("en", ""), ("es", "for")] {
            let want = (vec![row.clone()], free.to_owned());
            let got = rows(&analyzer(language), query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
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
            "for 2 hours starting tomorrow morning",
            "for 2 hours\nstarting tomorrow morning",
            "for 2 hours, starting tomorrow morning",
            "2 hours starting tomorrow at dawn",
            "2 hours starting next week morning",
            "2 hours starting the morning of july 20",
            "less than 3 hours after tomorrow morning",
            "2 horas a partir de mañana por la mañana",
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
