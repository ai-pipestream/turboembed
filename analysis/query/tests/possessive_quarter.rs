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

#[test]
fn an_invalid_ordinal_never_exposes_the_year() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for ordinal in ["0th", "5th", "6th", "21st", "1th", "2st", "3th", "4st", "11st"] {
            for query in [
                format!("the year's {ordinal} quarter"),
                format!("before the year's {ordinal} quarter"),
                format!("NEXT YEAR’S {ordinal} QUARTER’S RESULTS"),
                format!("last year's {ordinal} quarter's sales"),
                format!("this year's {ordinal} quarter's results"),
            ] {
                let (got, _) = temporal(&analyzer, &query);
                assert!(got.is_empty(), "{lang} {query}: {got:?}");
            }
        }
    }
}

#[test]
fn a_quarter_cannot_cross_a_paragraph() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for gap in ["\u{2029}", "\r\r", "\r\n\r\n", "\n\n", "\u{2028}\u{2028}"] {
            for query in [
                format!("next year's{gap}first quarter"),
                format!("next year's first{gap}quarter"),
                format!("the year's{gap}first quarter's results"),
            ] {
                let (got, _) = temporal(&analyzer, &query);
                assert!(got.is_empty(), "{lang} {query:?}: {got:?}");
            }
        }
        let q = "next year's\r\nfirst quarter";
        let (got, _) = temporal(&analyzer, q);
        assert_eq!(got.len(), 1, "{lang} {q:?}");
        assert_eq!(got[0].0, q);
    }
}

#[test]
fn an_indefinite_year_does_not_open_a_quarter_window() {
    let (filters, _) = temporal(&analyzer("en"), "a year's first quarter");
    assert!(filters.is_empty(), "{filters:?}");
}

#[test]
fn a_duration_before_a_quarter_keeps_its_filter() {
    let query = "2 weeks starting next year's first quarter";
    let (filters, _) = temporal(&analyzer("en"), query);
    let start = Some(local("2027-01-01T00:00"));
    if filters.len() == 1 {
        // A single reading must span exactly the two weeks.
        assert_eq!(filters, [(query.into(), QueryComparisonOp::Range, start, Some(local("2027-01-15T00:00")))]);
    } else {
        assert_eq!(
            filters,
            [
                ("2 weeks".into(), QueryComparisonOp::Eq, None, None),
                ("next year's first quarter".into(), QueryComparisonOp::Range, start, Some(local("2027-04-01T00:00"))),
            ]
        );
    }
}

#[test]
fn the_four_digit_ordinals_match_their_spelling() {
    let analyzer = analyzer("en");
    for (digit, word) in [("1st", "first"), ("2nd", "second"), ("3rd", "third"), ("4th", "fourth")] {
        let q = format!("next year’s {digit} quarter");
        let (got, _) = temporal(&analyzer, &q);
        let (expected, _) = temporal(&analyzer, &format!("next year’s {word} quarter"));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0], (q, QueryComparisonOp::Range, expected[0].2, expected[0].3));
    }
}

#[test]
fn all_starting_cues_keep_the_duration_and_quarter() {
    for lang in ["en", "es", "nl"] {
        let analyzer = analyzer(lang);
        for (lead, cue, quarter) in [
            ("", "starting on", "next year's first quarter"),
            ("", "starting from", "next year's first quarter"),
            ("", "starting from on", "next year's first quarter"),
            ("", "beginning", "next year's first quarter"),
            ("", "beginning on", "2027's 1st quarter"),
            ("for ", "from", "2027’s first quarter"),
        ] {
            let query = format!("{lead}2 weeks {cue} {quarter}");
            let plan = analyzer.analyze(&query).unwrap();
            let start = Some(local("2027-01-01T00:00"));
            if plan.filters.len() == 1 {
                assert_eq!(
                    temporal(&analyzer, &query).0,
                    [(query.clone(), QueryComparisonOp::Range, start, Some(local("2027-01-15T00:00")))],
                    "{lang} {query}"
                );
                continue;
            }
            let [length, date] = plan.filters.as_slice() else {
                panic!("{lang} {query}: {:?}", temporal(&analyzer, &query))
            };
            let StructuredFilterPayload::Temporal(t) = &length.payload else { panic!("{lang} {query}") };
            assert_eq!(
                (length.surface.as_str(), length.comparison, t.duration_ms),
                ("2 weeks", QueryComparisonOp::Eq, Some(1_209_600_000)),
                "{lang} {query}"
            );
            let StructuredFilterPayload::Temporal(t) = &date.payload else { panic!("{lang} {query}") };
            // The query planner attaches an immediately preceding
            // `on` or `from` to the surface. The value is the quarter.
            let (surface, op, end) = if cue.ends_with("from") {
                (format!("from {quarter}"), QueryComparisonOp::Gte, None)
            } else {
                let surface = if cue.ends_with(" on") { format!("on {quarter}") } else { quarter.to_owned() };
                (surface, QueryComparisonOp::Range, Some(local("2027-04-01T00:00")))
            };
            assert_eq!(&query[date.value_span.range()], quarter);
            assert_eq!(
                (date.surface.as_str(), date.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
                (surface.as_str(), op, start, end),
                "{lang} {query}"
            );
        }
    }
}

#[test]
fn unrelated_dates_do_not_hide_the_duration() {
    let analyzer = analyzer("en");
    for (query, expected) in [
        // A length that starts at a period is one range from the
        // period's first day, so the two weeks and the quarter read
        // together, beside the other date and not hidden by it.
        (
            "tomorrow, 2 weeks starting next year's first quarter",
            vec!["tomorrow", "2 weeks starting next year's first quarter"],
        ),
        (
            "2 weeks beginning next year's first quarter, yesterday",
            vec!["2 weeks beginning next year's first quarter", "yesterday"],
        ),
        (
            "2 weeks starting next year's first quarter, 2 weeks beginning last year's second quarter",
            vec!["2 weeks starting next year's first quarter", "2 weeks beginning last year's second quarter"],
        ),
        ("2 weeks starting Tuesday", vec!["2 weeks starting Tuesday"]),
    ] {
        let (filters, _) = temporal(&analyzer, query);
        assert_eq!(filters.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(), expected, "{query}");
    }
}
