//! Whole hours after `hasta` or `desde` that an event counts are a length,
//! not a clock: `hasta las 2 horas de la cirugía` (#3775), as `a las 6
//! horas de la cirugía` and `hasta las 2 h y media de la cirugía` already
//! are. A lone bound, and one before a day or a part of the day, stays a
//! clock.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// Surface, comparison, kind, length in milliseconds and end of each
/// temporal filter, with the free text, read on 2026-07-14.
type Row = (String, QueryComparisonOp, TimeKind, Option<i64>, Option<i64>);

fn plan(query: &str) -> (Vec<Row>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.kind, t.duration_ms, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

fn document(text: &str) -> Vec<(String, TimeKind, String)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mut rows = Vec::new();
    for (i, s) in times.spans.iter() {
        rows.push((text[s.range()].to_owned(), times.get(i).kind, times.get(i).timex.to_string()));
    }
    rows
}

const HOUR_MS: i64 = 3_600_000;

#[test]
fn hours_an_event_counts_are_a_length_under_the_bound() {
    for (query, surface, op, hours, rest) in [
        ("hasta las 2 horas de la cirugía", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "cirugía"),
        ("hasta las 2 h de la cirugía", "hasta las 2 h", QueryComparisonOp::Lt, 2, "cirugía"),
        ("desde las 2 horas de la cirugía", "desde las 2 horas", QueryComparisonOp::Gte, 2, "cirugía"),
        ("hasta las 2 horas de viaje", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "viaje"),
        ("dolor hasta las 6 horas de la cirugía", "hasta las 6 horas", QueryComparisonOp::Lt, 6, "dolor cirugía"),
    ] {
        let (rows, free) = plan(query);
        assert_eq!(rows, [(surface.to_owned(), op, TimeKind::Duration, Some(hours * HOUR_MS), None)], "{query}");
        assert_eq!(free, rest, "{query}");
        let unit = surface.rsplit(' ').next().unwrap();
        let length = format!("{hours} {unit}");
        assert_eq!(document(query), [(length, TimeKind::Duration, format!("PT{hours}H"))], "{query}");
    }
}

#[test]
fn a_lone_bound_or_one_before_a_day_stays_a_clock() {
    for (query, surface, end) in [
        ("hasta las 2 horas", "hasta las 2 horas", 2),
        ("hasta las 14 horas", "hasta las 14 horas", 14),
        ("hasta las 2 horas del lunes", "hasta las 2 horas", 2),
        ("abierto hasta las 20 horas de lunes a viernes", "hasta las 20 horas", 20),
    ] {
        let (rows, _) = plan(query);
        assert_eq!(
            rows[0],
            (surface.to_owned(), QueryComparisonOp::Lt, TimeKind::TimeRange, None, Some(end * 3600)),
            "{query}"
        );
        assert_eq!(document(query)[0].1, TimeKind::TimeRange, "{query}");
    }
    // The paired range still reads both bounds with their units.
    let range = "desde las 9 horas hasta las 14 horas";
    assert_eq!(document(range), [(range.to_owned(), TimeKind::TimeRange, "(T09,T14,PT5H)".to_owned())]);
}
