//! Spanish hour 24 in a query: the end of the day is 86400 seconds from
//! midnight, and the analysis succeeds with that bound.

use turbo_analysis_layers::{DAY_SECONDS, TimeKind};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, TimeKind, String, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            (f.surface.clone(), f.comparison, t.kind, t.value_text.clone(), t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

#[test]
fn an_undated_bound_at_24h_ends_the_day() {
    let analyzer = analyzer();
    let (lt, range) = (QueryComparisonOp::Lt, QueryComparisonOp::Range);
    for (query, surface, op, timex, start) in [
        ("abierto hasta las 24h", "hasta las 24h", lt, "T24", None),
        ("abierto hasta las 24 horas", "hasta las 24 horas", lt, "T24", None),
        ("abierto antes de las 24h", "antes de las 24h", lt, "T24", None),
        ("desde las 9h hasta las 24h", "desde las 9h hasta las 24h", range, "(T09,T24,PT15H)", Some(9 * 3600)),
        ("entre las 22h y las 24h", "entre las 22h y las 24h", range, "(T22,T24,PT2H)", Some(22 * 3600)),
        ("de 9 a 24 horas", "de 9 a 24", range, "(T09,T24,PT15H)", Some(9 * 3600)),
        ("de 22h a 24h", "de 22h a 24h", range, "(T22,T24,PT2H)", Some(22 * 3600)),
        ("vuelos de 9h a 24h", "de 9h a 24h", range, "(T09,T24,PT15H)", Some(9 * 3600)),
    ] {
        assert_eq!(
            rows(&analyzer, query),
            [(surface.to_string(), op, TimeKind::TimeRange, timex.to_string(), start, Some(DAY_SECONDS))],
            "{query}"
        );
    }
}

#[test]
fn a_day_beside_24h_keeps_its_filter() {
    let analyzer = analyzer();
    let at = |s: &str| Some(DateTime::parse(s).unwrap().local_seconds());
    let today = ("hoy".to_string(), QueryComparisonOp::Range, TimeKind::Date, "2026-07-14".to_string());
    let got = rows(&analyzer, "aviso hasta las 24 horas de hoy");
    assert_eq!(got.len(), 2, "{got:?}");
    assert_eq!(
        got[0],
        (
            "hasta las 24 horas".to_string(),
            QueryComparisonOp::Lt,
            TimeKind::TimeRange,
            "T24".to_string(),
            None,
            Some(DAY_SECONDS)
        )
    );
    assert_eq!(got[1], (today.0, today.1, today.2, today.3, at("2026-07-14T00:00"), at("2026-07-15T00:00")));
    assert_eq!(
        rows(&analyzer, "aviso hasta las 24h de hoy"),
        [(
            "hasta las 24h de hoy".to_string(),
            QueryComparisonOp::Lt,
            TimeKind::DateTimeRange,
            "2026-07-14T24".to_string(),
            None,
            at("2026-07-15T00:00"),
        )]
    );
    assert_eq!(
        rows(&analyzer, "cierre a las 24h del lunes"),
        [(
            "24h del lunes".to_string(),
            QueryComparisonOp::Range,
            TimeKind::DateTime,
            "XXXX-WXX-1T24".to_string(),
            at("2026-07-21T00:00"),
            at("2026-07-21T01:00"),
        )]
    );
}

/// With no date, a start at hour 24 is midnight, second 0 of the day, so
/// the filter stays inside the day; no hour-24 spelling fails the analysis.
#[test]
fn an_undated_start_at_24h_is_midnight() {
    let analyzer = analyzer();
    let (range, gte, gt) = (QueryComparisonOp::Range, QueryComparisonOp::Gte, QueryComparisonOp::Gt);
    for (query, surface, op, kind, start, end) in [
        ("a las 24 horas de la noche", "24 horas de la noche", range, TimeKind::Time, Some(0), Some(3600)),
        ("a las 24h de la noche", "24h de la noche", range, TimeKind::Time, Some(0), Some(3600)),
        ("desde las 24h", "desde las 24h", gte, TimeKind::TimeRange, Some(0), None),
        ("después de las 24h", "después de las 24h", gt, TimeKind::TimeRange, Some(0), None),
    ] {
        assert_eq!(rows(&analyzer, query), [(surface.to_string(), op, kind, "T24".to_string(), start, end)], "{query}");
    }
    // A glued-unit range that starts at hour 24 starts at second 0 as well.
    assert_eq!(
        rows(&analyzer, "de 24h a 2h"),
        [("de 24h a 2h".to_string(), range, TimeKind::TimeRange, "(T24,T02,PT2H)".to_string(), Some(0), Some(7200))]
    );
    for query in
        ["a las 24 horas de mañana", "a las 24h", "a las 24:00", "a las 24", "de 24h a 2h", "entre las 24h y las 2h"]
    {
        for (_, _, kind, _, start, end) in rows(&analyzer, query) {
            if kind.is_time_of_day() {
                assert!(start.is_none_or(|s| (0..DAY_SECONDS).contains(&s)), "{query}: {start:?}");
                assert!(end.is_none_or(|e| (0..=DAY_SECONDS).contains(&e)), "{query}: {end:?}");
            }
        }
    }
}
