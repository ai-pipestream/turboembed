//! A list of Spanish `N <unidad> a partir de <punto>` moves reads each
//! conjunct as its own day (#3969). The `a` of a cue (`a partir de`,
//! `posterior a`, `anterior al`) is not the `a` of a range such as `de
//! lunes a viernes`.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Each filter as (surface, comparison, start, end), after checking that no
/// two filter spans overlap.
fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

fn moved_day(surface: &str, date: &str, next: &str) -> (String, QueryComparisonOp, Option<i64>, Option<i64>) {
    (surface.to_owned(), QueryComparisonOp::Range, Some(day(date)), Some(day(next)))
}

#[test]
fn each_a_partir_move_in_a_list_is_its_own_day() {
    let three = || moved_day("3 días a partir de hoy", "2026-07-17", "2026-07-18");
    let nine = || moved_day("9 días a partir de hoy", "2026-07-23", "2026-07-24");
    let cases = [
        ("3 días a partir de hoy y 9 días a partir de hoy", vec![three(), nine()]),
        ("3 días a partir de hoy, 9 días a partir de hoy", vec![three(), nine()]),
        ("3 días a partir de hoy o 9 días a partir de hoy", vec![three(), nine()]),
        ("3 días a partir de hoy; 9 días a partir de hoy", vec![three(), nine()]),
        ("3 días a partir de hoy\n9 días a partir de hoy", vec![three(), nine()]),
        (
            "3 días A PARTIR DE hoy y 9 días A Partir De hoy",
            vec![
                moved_day("3 días A PARTIR DE hoy", "2026-07-17", "2026-07-18"),
                moved_day("9 días A Partir De hoy", "2026-07-23", "2026-07-24"),
            ],
        ),
        (
            "3 días a partir de mañana y 9 días a partir de mañana",
            vec![
                moved_day("3 días a partir de mañana", "2026-07-18", "2026-07-19"),
                moved_day("9 días a partir de mañana", "2026-07-24", "2026-07-25"),
            ],
        ),
        (
            "3 días a partir de hoy y 2 días a partir del lunes",
            vec![three(), moved_day("2 días a partir del lunes", "2026-07-22", "2026-07-23")],
        ),
        (
            "3 semanas a partir de hoy y 2 meses a partir de hoy",
            vec![
                moved_day("3 semanas a partir de hoy", "2026-08-04", "2026-08-05"),
                moved_day("2 meses a partir de hoy", "2026-09-14", "2026-09-15"),
            ],
        ),
        (
            "3 días a partir de hoy y 9 días después de hoy",
            vec![three(), moved_day("9 días después de hoy", "2026-07-23", "2026-07-24")],
        ),
        (
            "3 días después de hoy y 9 días a partir de hoy",
            vec![moved_day("3 días después de hoy", "2026-07-17", "2026-07-18"), nine()],
        ),
        (
            "posterior a hoy y 9 días a partir de hoy",
            vec![("posterior a hoy".to_owned(), QueryComparisonOp::Gte, Some(day("2026-07-15")), None), nine()],
        ),
        (
            "anterior al lunes, 9 días a partir de hoy",
            vec![("anterior al lunes".to_owned(), QueryComparisonOp::Lt, None, Some(day("2026-07-20"))), nine()],
        ),
        (
            "3 days from today and 2 days from monday",
            vec![
                moved_day("3 days from today", "2026-07-17", "2026-07-18"),
                moved_day("2 days from monday", "2026-07-22", "2026-07-23"),
            ],
        ),
    ];
    let mut wrong = Vec::new();
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, want) in &cases {
            let got = filters(&analyzer, query);
            if &got != want {
                wrong.push(format!("{language}: {query:?}\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_day_range_before_a_partir_still_splits_from_the_cue() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let got = filters(&analyzer, "del lunes al viernes a partir de las 3");
        let surfaces: Vec<&str> = got.iter().map(|f| f.0.as_str()).collect();
        assert_eq!(surfaces, ["del lunes al viernes", "a partir de las 3"], "{language}");
        assert_eq!((got[0].2, got[0].3), (Some(day("2026-07-13")), Some(day("2026-07-18"))), "{language}");
        assert_eq!(got[1].1, QueryComparisonOp::Gte, "{language}");
    }
}
