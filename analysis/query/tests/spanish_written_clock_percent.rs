//! A written clock keeps its range through a spelled percent tail, as the
//! document path does: the query tokens of `15:30` split at the colon, and
//! the minutes are no percent base. The bare-hour percent refusal from
//! #3872 stands, the personas twins agree, and the glued `%` form is
//! unchanged.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::{OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn document(text: &str) -> Vec<String> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, Some(reference));
    times.spans.iter().map(|(_, s)| text[s.range()].to_owned()).collect()
}

/// (surface, epoch start, epoch end) of one temporal filter.
type Row = (String, Option<i64>, Option<i64>);

/// The temporal filters and the free text.
fn temporal(text: &str) -> (Vec<Row>, String) {
    let plan = analyzer().analyze(text).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn a_written_clock_keeps_its_range_through_a_spelled_percent() {
    // Day-less clocks resolve to seconds of their day: 15:30 is 55 800
    // and 16:30 is 59 400; a bare clock covers its minute, the desde...
    // hasta range spans the half hour.
    let (three_thirty, four_thirty) = (55_800, 59_400);
    for (text, surfaces) in [
        ("entre las 2 y las 15:30 por ciento", &["15:30"][..]),
        ("entre las 2 y las 15:30 por cien", &["15:30"][..]),
        ("de las 15:30 a las 16:30 por ciento", &["15:30", "16:30"][..]),
        ("de las 15:30 a las 16:30 por cien", &["15:30", "16:30"][..]),
        ("desde las 15:30 hasta las 16:30 por ciento", &["desde las 15:30 hasta las 16:30"][..]),
        ("desde las 15:30 hasta las 16:30 por cien", &["desde las 15:30 hasta las 16:30"][..]),
        ("a las 15:30 por ciento", &["15:30"][..]),
        ("las 15:30 por ciento", &["15:30"][..]),
        // The glued percent, the personas twins, and no tail are unchanged.
        ("entre las 2 y las 15:30 %", &["15:30"][..]),
        ("entre las 2 y las 15:30 personas", &["15:30"][..]),
        ("de las 15:30 a las 16:30 personas", &["15:30", "16:30"][..]),
        ("entre las 2 y las 15:30", &["15:30"][..]),
        ("de las 15:30 a las 16:30", &["15:30", "16:30"][..]),
    ] {
        let (rows, _) = temporal(text);
        let got: Vec<_> = rows.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(got, surfaces, "{text}");
        // Every written clock keeps its exact instant.
        for (surface, start, end) in &rows {
            let (want_start, want_end) = if surface.contains("desde") {
                (three_thirty, four_thirty)
            } else if surface.contains("16:30") {
                (four_thirty, four_thirty + 60)
            } else {
                (three_thirty, three_thirty + 60)
            };
            assert_eq!((*start, *end), (Some(want_start), Some(want_end)), "{text}: {surface}");
        }
        // The document keeps the written clock in every row.
        assert!(document(text).iter().any(|s| s.contains("15:30")), "document {text}");
    }
}

#[test]
fn a_bare_hour_before_a_spelled_percent_still_refuses() {
    for (text, quantity) in [
        ("entre las 2 y las 3 por ciento", "3 por ciento"),
        ("entre las 2 y las 3 por cien", "3 por cien"),
        ("a las 3 por ciento", "3 por ciento"),
    ] {
        let plan = analyzer().analyze(text).unwrap();
        assert!(
            plan.filters.iter().all(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{text}: {:?}",
            plan.filters
        );
        assert!(plan.filters.iter().any(|f| f.surface == quantity), "{text}: {:?}", plan.filters);
        // The document refuses the bare hour too.
        assert!(document(text).is_empty(), "document {text}");
    }
}

#[test]
fn a_label_percent_after_digit_colon_keeps_its_quantity() {
    // A label's `1: 40` has a space after the colon; a written clock
    // never does, so these stay percents, as on the merge base.
    for (text, quantity) in [
        ("pregunta 1: 40 por ciento", "40 por ciento"),
        ("marcador 2: 50 por ciento", "50 por ciento"),
        ("el resultado fue 3: 25 por ciento", "25 por ciento"),
        ("capítulo 3: 30 por ciento", "30 por ciento"),
        ("3: 30 por ciento", "30 por ciento"),
        // Genuine percents beside other shapes stay untouched too.
        ("el 30 por ciento de los casos", "30 por ciento"),
        ("30 por ciento de los casos", "30 por ciento"),
        ("resultado: 30 por ciento de los casos", "30 por ciento"),
        ("cierre: 30 por ciento de los casos", "30 por ciento"),
    ] {
        let plan = analyzer().analyze(text).unwrap();
        assert!(
            plan.filters.iter().all(|f| !matches!(f.payload, StructuredFilterPayload::Temporal(_))),
            "{text}: {:?}",
            plan.filters
        );
        assert!(plan.filters.iter().any(|f| f.surface == quantity), "{text}: {:?}", plan.filters);
    }
}

#[test]
fn the_written_clock_rows_still_refuse_the_percent() {
    // The colon directly before the minutes still refuses: no
    // whitespace between the colon and the number is the clock's shape.
    for text in [
        "entre las 2 y las 15:30 por ciento",
        "de las 15:30 a las 16:30 por cien",
        "a las 15:30 por ciento",
        "15:30 por ciento",
    ] {
        let (rows, _) = temporal(text);
        assert!(!rows.is_empty(), "{text}: no temporal filter");
        assert!(plan_all_temporal(text), "{text}");
    }
}

fn plan_all_temporal(text: &str) -> bool {
    analyzer().analyze(text).unwrap().filters.iter().all(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
}
