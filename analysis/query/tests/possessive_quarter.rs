//! A possessive year heading a counted quarter reads as that quarter:
//! `next year's first quarter` is 2027-01-01..2027-04-01, with a straight
//! or a curly apostrophe. A possessive before anything else stays free
//! text.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Every temporal filter of `query`, and the free text left over.
fn temporal(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                assert_eq!(&query[f.span.range()], f.surface, "{query}");
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

fn span(from: &str, to: &str) -> (Option<i64>, Option<i64>) {
    (Some(local(from)), Some(local(to)))
}

#[test]
fn a_possessive_year_heads_its_quarter() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let q1 = span("2027-01-01T00:00", "2027-04-01T00:00");
    let q4_2025 = span("2025-10-01T00:00", "2026-01-01T00:00");
    let q2_2026 = span("2026-04-01T00:00", "2026-07-01T00:00");
    let row = |surface: &str, op, (start, end): (Option<i64>, Option<i64>)| (surface.to_string(), op, start, end);
    let mut misses = Vec::new();
    for lang in ["en", "es"] {
        let analyzer = analyzer(lang);
        for (query, want, free) in [
            ("next year's first quarter", vec![row("next year's first quarter", Range, q1)], ""),
            ("next year\u{2019}s first quarter", vec![row("next year\u{2019}s first quarter", Range, q1)], ""),
            ("NEXT YEAR'S FIRST QUARTER", vec![row("NEXT YEAR'S FIRST QUARTER", Range, q1)], ""),
            ("next year's 1st quarter", vec![row("next year's 1st quarter", Range, q1)], ""),
            ("last year's fourth quarter", vec![row("last year's fourth quarter", Range, q4_2025)], ""),
            ("last year's 4th quarter", vec![row("last year's 4th quarter", Range, q4_2025)], ""),
            ("this year's second quarter", vec![row("this year's second quarter", Range, q2_2026)], ""),
            ("2027's first quarter", vec![row("2027's first quarter", Range, q1)], ""),
            ("2027\u{2019}s first quarter", vec![row("2027\u{2019}s first quarter", Range, q1)], ""),
            ("next year's\nfirst quarter", vec![row("next year's\nfirst quarter", Range, q1)], ""),
            ("before next year's first quarter", vec![row("before next year's first quarter", Lt, (None, q1.0))], ""),
            (
                "since last year's first quarter",
                vec![row("since last year's first quarter", Gte, (Some(local("2025-01-01T00:00")), None))],
                "",
            ),
            ("next year's first quarter results", vec![row("next year's first quarter", Range, q1)], "results"),
            // The quarter can take a possessive of its own, which the
            // filter leaves out as the grammar does.
            ("next year's first quarter's results", vec![row("next year's first quarter", Range, q1)], "results"),
            (
                "next year\u{2019}s first quarter\u{2019}s results",
                vec![row("next year\u{2019}s first quarter", Range, q1)],
                "results",
            ),
            ("2027's first quarter's results", vec![row("2027's first quarter", Range, q1)], "results"),
            ("last year's 4th quarter's sales", vec![row("last year's 4th quarter", Range, q4_2025)], "sales"),
            (
                "next year's first quarter, last year's fourth quarter",
                vec![row("next year's first quarter", Range, q1), row("last year's fourth quarter", Range, q4_2025)],
                "",
            ),
            // `the year` names no year, as in `the first quarter of the year`.
            ("the year's first quarter", vec![row("the year's first quarter", Range, q1)], ""),
            ("the year's first quarter's results", vec![row("the year's first quarter", Range, q1)], "results"),
            (
                "the year\u{2019}s first quarter\u{2019}s results",
                vec![row("the year\u{2019}s first quarter", Range, q1)],
                "results",
            ),
            (
                "the year's third quarter's results",
                vec![row("the year's third quarter", Range, span("2026-07-01T00:00", "2026-10-01T00:00"))],
                "results",
            ),
            (
                "before the year's first quarter's results",
                vec![row("before the year's first quarter", Lt, (None, q1.0))],
                "results",
            ),
            ("the first quarter of the year", vec![row("the first quarter of the year", Range, q1)], ""),
            // No counted quarter follows, so the possessive is no time.
            ("year's first quarter's results", vec![], "year's first quarter's results"),
            ("today's news", vec![], "today's news"),
            ("next year's budget", vec![], "next year's budget"),
            ("next year's fifth quarter", vec![], "next year's fifth quarter"),
            ("company's first quarter", vec![], "company's first quarter"),
            ("next week's first quarter", vec![], "next week's first quarter"),
            ("next week's first quarter's results", vec![], "next week's first quarter's results"),
            ("next year's first quarters", vec![], "next year's first quarters"),
            // A blank line or a comma parts the possessive from the
            // quarter, and the possessive stays free text.
            ("next year's\n\nfirst quarter", vec![], "next year's first quarter"),
            ("next year's, first quarter", vec![], "next year's first quarter"),
        ] {
            let got = temporal(&analyzer, query);
            if got != (want.clone(), free.to_string()) {
                misses.push(format!("{lang} {query:?}: got {got:?}, want {want:?} free {free:?}"));
            }
        }
    }
    assert!(misses.is_empty(), "\n{}", misses.join("\n"));
}
