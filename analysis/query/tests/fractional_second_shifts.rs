//! Bounds are whole seconds, so a move by a length that comes to no
//! whole number of seconds (`1.5 seconds ago`, `in 2.5 seconds`) is
//! refused rather than truncated to the second before it: no time
//! filter reads the length. A fraction of a minute or an hour that comes
//! to whole seconds still reads exactly (`1.5 minutes ago` is 23:58:30).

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

/// No temporal filter of `query` reads `length`, in any of `languages`.
fn check_refused(languages: &[&str], want: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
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
fn a_fraction_of_a_second_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("1.5 seconds ago", "1.5 seconds"),
            ("0.5 seconds ago", "0.5 seconds"),
            ("in 2.5 seconds", "2.5 seconds"),
            ("2.5 seconds from now", "2.5 seconds"),
            ("1.5 seconds later", "1.5 seconds"),
            ("more than 1.5 seconds ago", "1.5 seconds"),
            ("less than 1.5 seconds ago", "1.5 seconds"),
            ("within 1.5 seconds", "1.5 seconds"),
            ("next 1.5 seconds", "1.5 seconds"),
            ("last 1.5 seconds", "1.5 seconds"),
            ("for 1.5 seconds from 5pm", "1.5 seconds"),
            ("in 1.001 minutes", "1.001 minutes"),
            ("hace 1,5 segundos", "1,5 segundos"),
            ("en 2,5 segundos", "2,5 segundos"),
        ],
    );
    check_refused(&["nl"], &[("1,5 seconde geleden", "1,5 seconde"), ("over 2,5 seconden", "2,5 seconden")]);
}

/// Each query is one filter over the whole query, in both profiles.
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
fn whole_seconds_still_read() {
    use QueryComparisonOp::Range;
    check(&[
        ("1.5 minutes ago", Range, Some("2026-07-13T23:58:30"), Some("2026-07-13T23:59:30")),
        ("in 2.5 minutes", Range, Some("2026-07-14T00:02:30"), Some("2026-07-14T00:03:30")),
        ("in 0.25 minutes", Range, Some("2026-07-14T00:00:15"), Some("2026-07-14T00:01:15")),
        ("in 2 seconds", Range, Some("2026-07-14T00:00:02"), Some("2026-07-14T00:00:03")),
        ("2 seconds ago", Range, Some("2026-07-13T23:59:58"), Some("2026-07-13T23:59:59")),
    ]);
}
