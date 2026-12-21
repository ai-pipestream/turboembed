//! The English present phrases the grammar reads as one point (`right
//! now`, `at the moment` and its family) reach the query grammar whole,
//! as Spanish `ahora mismo` does: a length starting at one of them is
//! one range from the reference instant, and the bare phrase is the
//! one-second range `now` is, with no stray free text either way.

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

/// Each query reads in both default profiles as the rows and free text
/// given, collecting every mismatch before failing.
fn check(want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        for language in ["en", "es"] {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), free.to_string());
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn range(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))
}

/// The three issue rows: a length starting `right now` or `at the
/// moment` is one range from the reference instant, and bare `right
/// now` is the instant `now` is.
#[test]
fn the_issue_rows_parse_whole_with_no_stray_free_text() {
    check(&[
        (
            "2 hours starting right now",
            vec![range("2 hours starting right now", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        ("right now", vec![range("right now", "2026-07-14T00:00:00", "2026-07-14T00:00:01")], ""),
        (
            "2 hours starting at the moment",
            vec![range("2 hours starting at the moment", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
    ]);
}

/// The whole `at the moment` family the grammar reads as the present,
/// bare and after `starting`, reads as `now` does.
#[test]
fn the_at_the_moment_family_reads_as_now_does() {
    let bare = |q: &'static str| (q, vec![range(q, "2026-07-14T00:00:00", "2026-07-14T00:00:01")], "");
    let start = |q: &'static str| (q, vec![range(q, "2026-07-14T00:00", "2026-07-14T02:00")], "");
    check(&[
        bare("at the moment"),
        bare("at the minute"),
        bare("at present"),
        bare("at the present time"),
        bare("at this time"),
        bare("Right Now"),
        bare("At The Moment"),
        start("2 hours starting at the minute"),
        start("2 hours starting at present"),
        start("2 hours starting at the present time"),
        start("2 hours starting at this time"),
        start("2 hours starting from right now"),
        (
            "30 minutes starting right now",
            vec![range("30 minutes starting right now", "2026-07-14T00:00", "2026-07-14T00:30")],
            "",
        ),
        (
            "3 days starting right now",
            vec![range("3 days starting right now", "2026-07-14T00:00", "2026-07-17T00:00")],
            "",
        ),
        (
            "3 days starting at the moment",
            vec![range("3 days starting at the moment", "2026-07-14T00:00", "2026-07-17T00:00")],
            "",
        ),
    ]);
}

/// A comparison head binds a length starting at a present phrase as it
/// binds one starting `now`.
#[test]
fn a_comparison_head_binds_a_length_starting_at_a_present_phrase() {
    use QueryComparisonOp::Gte;
    check(&[
        (
            "less than 2 hours starting right now",
            vec![range("less than 2 hours starting right now", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        (
            "less than 2 hours starting at the moment",
            vec![range("less than 2 hours starting at the moment", "2026-07-14T00:00", "2026-07-14T02:00")],
            "",
        ),
        (
            "more than 2 hours starting right now",
            vec![("more than 2 hours starting right now".to_owned(), Gte, Some(local("2026-07-14T02:00")), None)],
            "",
        ),
    ]);
}

/// The words of the phrases keep their ordinary readings outside them:
/// no filter is built and the words stay free text.
#[test]
fn the_phrase_words_alone_build_no_filter() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in ["right away", "the right moment", "moment", "a moment ago", "the present time", "this time"] {
            let (got, _) = rows(&analyzer, query);
            // `this time` may or may not read on its own; the pin is that
            // none of these reads as the present instant range.
            assert!(
                got.iter().all(|(_, _, start, end)| !(*start == Some(local("2026-07-14T00:00:00"))
                    && *end == Some(local("2026-07-14T00:00:01")))),
                "{language} {query:?}: {got:?}"
            );
        }
        for query in ["right away", "the right moment", "moment"] {
            let (got, _) = rows(&analyzer, query);
            assert_eq!(got, Vec::new(), "{language} {query:?}");
        }
    }
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "2 hours starting right now",
            "2 hours, starting at the moment",
            "2 hours\nstarting right now",
            "right now",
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
