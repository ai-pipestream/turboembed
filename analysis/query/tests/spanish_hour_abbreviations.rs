//! `a las 15 hrs` and `a las 15 hs` filter on the clock 15:00 in a
//! Spanish query, as `a las 15 horas` does, and `a las 15.30 hrs` on
//! 15:30. Each abbreviation gives the filters `horas` gives in the same
//! place, a count of hours included.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, TimeKind};

type Row = (String, TimeKind, QueryComparisonOp, Option<i64>, Option<i64>);

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap()
}

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), t.kind, f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text.clone())
}

const fn clock(hour: i64, minute: i64) -> i64 {
    hour * 3600 + minute * 60
}

#[test]
fn an_abbreviated_hour_word_filters_on_the_clock() {
    let analyzer = analyzer();
    for unit in ["horas", "hrs", "hs", "h", "HRS", "Hs"] {
        for (template, hour) in [
            ("a las 15 {u}", 15),
            ("reunión a las 15 {u}", 15),
            ("a las 9 {u}", 9),
            ("a la 1 {u}", 1),
            ("a las 0 {u}", 0),
            ("a las 15 {u}.", 15),
            ("a las 15 {u} en punto", 15),
            ("a las 10 {u} luego iremos", 10),
            ("a las 14 {u} de la tarde", 14),
        ] {
            let query = template.replace("{u}", unit);
            let (found, _) = rows(&analyzer, &query);
            assert_eq!(found.len(), 1, "{query}: {found:?}");
            let (_, kind, op, start, end) = &found[0];
            assert_eq!(
                (*kind, *op, *start, *end),
                (TimeKind::Time, QueryComparisonOp::Range, Some(clock(hour, 0)), Some(clock(hour + 1, 0))),
                "{query}"
            );
        }
    }
}

#[test]
fn a_dotted_clock_before_an_hour_word_is_no_decimal_length() {
    let analyzer = analyzer();
    for unit in ["horas", "hrs", "hs", "h"] {
        for (template, hour, minute) in [
            ("a las 15.30 {u}", 15, 30),
            ("reunión a las 15.30 {u}", 15, 30),
            ("a las 9.05 {u}", 9, 5),
            ("a las 0.30 {u}", 0, 30),
            ("a la 1.30 {u}", 1, 30),
            ("a las 15.30 {u} de la tarde", 15, 30),
        ] {
            let query = template.replace("{u}", unit);
            let (found, _) = rows(&analyzer, &query);
            assert_eq!(found.len(), 1, "{query}: {found:?}");
            let (_, kind, op, start, end) = &found[0];
            assert_eq!(
                (*kind, *op, *start, *end),
                (TimeKind::Time, QueryComparisonOp::Range, Some(clock(hour, minute)), Some(clock(hour, minute + 1))),
                "{query}"
            );
        }
    }
}

/// The filters and free text of `template` are the same for `hrs` and
/// `hs` as for `horas`, with the unit word itself set aside.
fn same_as_horas(analyzer: &OnePassQueryAnalyzer, template: &str) -> Vec<Row> {
    let plain = |unit: &str| {
        let (found, free) = rows(analyzer, &template.replace("{u}", unit));
        let found: Vec<Row> = found.into_iter().map(|(s, k, o, a, b)| (s.replace(unit, "{u}"), k, o, a, b)).collect();
        (found, free.replace(unit, "{u}"))
    };
    let horas = plain("horas");
    for unit in ["hrs", "hs"] {
        assert_eq!(plain(unit), horas, "{template} with {unit}");
    }
    horas.0
}

#[test]
fn the_clock_joins_a_day_and_a_range_as_horas_does() {
    let analyzer = analyzer();
    let day = |d: i64| 1_783_987_200 + (d - 14) * 86_400; // 2026-07-14 is the reference day.
    for (template, kind, start, end) in [
        ("hoy a las 15 {u}", TimeKind::DateTime, day(14) + clock(15, 0), day(14) + clock(16, 0)),
        ("mañana a las 9 {u}", TimeKind::DateTime, day(15) + clock(9, 0), day(15) + clock(10, 0)),
        ("el lunes a las 15 {u}", TimeKind::DateTime, day(20) + clock(15, 0), day(20) + clock(16, 0)),
        ("a las 15 {u} del lunes", TimeKind::DateTime, day(20) + clock(15, 0), day(20) + clock(16, 0)),
        ("a las 14 {u} del viernes", TimeKind::DateTime, day(17) + clock(14, 0), day(17) + clock(15, 0)),
        ("hoy a las 15.30 {u}", TimeKind::DateTime, day(14) + clock(15, 30), day(14) + clock(15, 31)),
        ("a las 15.30 {u} del viernes", TimeKind::DateTime, day(17) + clock(15, 30), day(17) + clock(15, 31)),
        ("desde las 9 {u} hasta las 15 {u}", TimeKind::TimeRange, clock(9, 0), clock(15, 0)),
        ("de las 9 {u} a las 15 {u}", TimeKind::TimeRange, clock(9, 0), clock(15, 0)),
        ("entre las 9 {u} y las 15 {u}", TimeKind::TimeRange, clock(9, 0), clock(15, 0)),
        ("a las 2 {u} y media", TimeKind::Time, clock(2, 30), clock(2, 31)),
    ] {
        let found = same_as_horas(&analyzer, template);
        assert_eq!(found.len(), 1, "{template}: {found:?}");
        assert_eq!((found[0].1, found[0].3, found[0].4), (kind, Some(start), Some(end)), "{template}");
    }
    let found = same_as_horas(&analyzer, "hasta las 2 {u} y media");
    assert_eq!((found[0].1, found[0].2, found[0].4), (TimeKind::TimeRange, QueryComparisonOp::Lt, Some(clock(2, 30))));
    for template in ["hasta las 15 {u}", "antes de las 15 {u}", "después de las 9 {u}", "> las 3 {u}", "<= las 3 {u}"]
    {
        let found = same_as_horas(&analyzer, template);
        assert_eq!(found.len(), 1, "{template}: {found:?}");
        assert_eq!(found[0].1, TimeKind::TimeRange, "{template}");
    }
}

#[test]
fn a_count_of_hours_stays_a_length() {
    let analyzer = analyzer();
    for template in [
        "15 {u}",
        "dura 15 {u}",
        "tras 15 {u}",
        "las 15 {u}",
        "para las 15 {u}",
        "durante las 15 {u}",
        "a las 24 {u}",
        "a las 25 {u}",
        "a las 15 {u} de la cirugía",
        "a las 2 {u} de nacer",
        "a las 6 {u} antes",
        ">= las 3 {u} de espera",
        "a las 2 {u} y media de la cirugía",
        "de las 8 a las 20 {u} diarias",
        "15.30 {u}",
        "dura 15.30 {u}",
        "para las 15.30 {u}",
        "a las 7.5 {u}",
        "a las 15.60 {u}",
        "a las 15,30 {u}",
        "a las 3.5 {u} de espera",
        "a las 15.30 {u} de viaje",
        "a las 15.30 {u} diarias",
    ] {
        let found = same_as_horas(&analyzer, template);
        assert_eq!(found.len(), 1, "{template}: {found:?}");
        assert_eq!(found[0].1, TimeKind::Duration, "{template}");
    }
    // A relative stretch keeps its window with every unit word.
    let found = same_as_horas(&analyzer, "dentro de 15 {u}");
    assert_eq!(found[0].1, TimeKind::DateTimeRange);
}
