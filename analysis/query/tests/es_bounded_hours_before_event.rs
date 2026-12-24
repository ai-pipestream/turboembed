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
        .filter_map(|filter| {
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            // A place named after the hours (`de Madrid`) is a filter of its own.
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { return None };
            Some((filter.surface.clone(), filter.comparison, t.kind, t.duration_ms, t.end_epoch_seconds))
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
        ("hasta las 2 horas de una cirugía", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "cirugía"),
        ("hasta las 2 horas de la segunda cirugía", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "segunda cirugía"),
        ("hasta las 2 horas de la tercera cirugía", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "tercera cirugía"),
        ("hasta las 2 horas del segundo parto", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "segundo parto"),
        ("hasta las 2 horas de una segunda cirugía", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "segunda cirugía"),
        ("desde las 3 horas del parto", "desde las 3 horas", QueryComparisonOp::Gte, 3, "parto"),
        ("hasta las 2 horas de la operación", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "operación"),
        ("hasta las 2 horas de las operaciones", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "operaciones"),
        ("hasta las 2 horas de la intervención", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "intervención"),
        ("hasta las 2 horas de la ingesta", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "ingesta"),
        ("hasta las 2 horas del accidente", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "accidente"),
        ("hasta las 2 horas del nacimiento", "hasta las 2 horas", QueryComparisonOp::Lt, 2, "nacimiento"),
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
        // A bare `de` names a place or a kind of hours, with or without
        // a capital letter, and a weekday after `un` is a day.
        ("hasta las 8 horas de madrid", "hasta las 8 horas", 8),
        ("hasta las 8 horas de Madrid", "hasta las 8 horas", 8),
        ("hasta las 8 horas de barcelona", "hasta las 8 horas", 8),
        ("hasta las 2 horas de viaje", "hasta las 2 horas", 2),
        ("hasta las 8 horas de un lunes", "hasta las 8 horas", 8),
        ("hasta las 8 horas de un viernes", "hasta las 8 horas", 8),
        ("hasta las 8 horas del turno", "hasta las 8 horas", 8),
        ("hasta las 8 horas del puente", "hasta las 8 horas", 8),
        ("hasta las 8 horas del vencimiento", "hasta las 8 horas", 8),
        ("hasta las 8 horas del cierre", "hasta las 8 horas", 8),
        ("hasta las 8 horas de la capital", "hasta las 8 horas", 8),
        ("hasta las 9 horas de bogotá", "hasta las 9 horas", 9),
        ("hasta las 8 horas de sevilla", "hasta las 8 horas", 8),
        // Any word before the noun for the day.
        ("hasta las 10 horas del séptimo día", "hasta las 10 horas", 10),
        ("hasta las 10 horas del octavo día", "hasta las 10 horas", 10),
        ("hasta las 10 horas del décimo día", "hasta las 10 horas", 10),
        ("hasta las 10 horas de algunos días", "hasta las 10 horas", 10),
        ("hasta las 10 horas de tales días", "hasta las 10 horas", 10),
        ("hasta las 10 horas del primer lunes", "hasta las 10 horas", 10),
        // A holiday is a day too.
        ("hasta las 8 horas del feriado", "hasta las 8 horas", 8),
        ("hasta las 8 horas del festivo", "hasta las 8 horas", 8),
        ("hasta las 8 horas de la navidad", "hasta las 8 horas", 8),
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

#[test]
fn a_noun_for_the_day_a_name_or_an_afternoon_hour_keeps_the_clock() {
    for (query, op, hour) in [
        ("hasta las 20 horas de ese día", QueryComparisonOp::Lt, 20),
        ("hasta las 20 horas del mismo día", QueryComparisonOp::Lt, 20),
        ("hasta las 20 horas de cada día", QueryComparisonOp::Lt, 20),
        ("hasta las 8 horas del primer día", QueryComparisonOp::Lt, 8),
        ("hasta las 8 horas de ese día", QueryComparisonOp::Lt, 8),
        ("hasta las 8 horas del mismo día", QueryComparisonOp::Lt, 8),
        ("desde las 8 horas de aquel día", QueryComparisonOp::Gte, 8),
        ("hasta las 8 horas de dicha fecha", QueryComparisonOp::Lt, 8),
        ("hasta las 8 horas del tercer día", QueryComparisonOp::Lt, 8),
        ("desde las 8 horas de todos los días", QueryComparisonOp::Gte, 8),
        ("hasta las 12 horas del cuarto día", QueryComparisonOp::Lt, 12),
        ("hasta las 12 horas del quinto día", QueryComparisonOp::Lt, 12),
        ("desde las 8 horas de esos días", QueryComparisonOp::Gte, 8),
        ("desde las 8 horas de dichos días", QueryComparisonOp::Gte, 8),
        ("desde las 8 horas de cualquier día", QueryComparisonOp::Gte, 8),
        ("hasta las 10 horas de ambos días", QueryComparisonOp::Lt, 10),
        ("desde las 8 horas de la víspera", QueryComparisonOp::Gte, 8),
        ("desde las 8 horas de la jornada", QueryComparisonOp::Gte, 8),
        ("desde las 8 horas de la fecha", QueryComparisonOp::Gte, 8),
        ("desde las 8 horas del fin de semana", QueryComparisonOp::Gte, 8),
        ("hasta las 20 horas de Madrid", QueryComparisonOp::Lt, 20),
        ("desde las 8 horas de Madrid", QueryComparisonOp::Gte, 8),
        ("hasta las 20 horas de la cirugía", QueryComparisonOp::Lt, 20),
        ("hasta las 8 horas de los feriados", QueryComparisonOp::Lt, 8),
        ("hasta las 8 horas de los festivos", QueryComparisonOp::Lt, 8),
        ("desde las 8 horas de los feriados", QueryComparisonOp::Gte, 8),
        ("hasta las 8 horas de unos feriados", QueryComparisonOp::Lt, 8),
        ("hasta las 8 horas de estos festivos", QueryComparisonOp::Lt, 8),
    ] {
        let (rows, _) = plan(query);
        let (surface, _) = query.split_at(query.find(" de").unwrap());
        assert_eq!((rows[0].0.as_str(), rows[0].1, rows[0].2, rows[0].3), (surface, op, TimeKind::TimeRange, None));
        assert_eq!(document(query)[0].1, TimeKind::TimeRange, "{query}");
        let bound = if op == QueryComparisonOp::Lt { rows[0].4 } else { None };
        assert!(op != QueryComparisonOp::Lt || bound == Some(hour * 3600), "{query}: {rows:?}");
    }
}
