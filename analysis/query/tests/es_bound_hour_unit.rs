//! The hour unit after a Spanish clock bound is part of the filter, not a
//! search word (#3801): `vuelos más tarde de las 20 h` leaves `vuelos`.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// Surface, comparison, start and end of each temporal filter, with the
/// free text, read on 2026-07-14.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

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
            assert_eq!(&plan.query[filter.value_span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

#[test]
fn the_unit_after_a_clock_bound_is_in_the_filter() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    for (query, surface, op, start, end, rest) in [
        ("vuelos más tarde de las 20 h", "más tarde de las 20 h", Gt, Some(72000), None, "vuelos"),
        ("vuelos más tarde de las 20 horas", "más tarde de las 20 horas", Gt, Some(72000), None, "vuelos"),
        ("antes de las 19 h", "antes de las 19 h", Lt, None, Some(68400), ""),
        ("desde las 8 h", "desde las 8 h", Gte, Some(28800), None, ""),
        ("hasta las 14 horas", "hasta las 14 horas", Lt, None, Some(50400), ""),
        ("tren hasta la 1 hora", "hasta la 1 hora", Lt, None, Some(3600), "tren"),
        // A clock with its minutes or seconds takes the unit in as well.
        ("antes de las 19:30 horas", "antes de las 19:30 horas", Lt, None, Some(70200), ""),
        ("antes de las 19:30 h", "antes de las 19:30 h", Lt, None, Some(70200), ""),
        ("antes de las 19:30:45 horas", "antes de las 19:30:45 horas", Lt, None, Some(70245), ""),
        ("vuelos desde las 8:15 horas", "desde las 8:15 horas", Gte, Some(29700), None, "vuelos"),
    ] {
        let (rows, free) = plan(query);
        assert_eq!(rows, [(surface.to_owned(), op, start, end)], "{query}");
        assert_eq!(free, rest, "{query}");
    }
}

#[test]
fn a_word_that_is_no_unit_of_the_hour_stays_a_search_word() {
    // Another word, and a unit on the next line.
    let (rows, free) = plan("más tarde de las 20 hoteles");
    assert_eq!(rows[0].0, "más tarde de las 20");
    assert_eq!(free, "hoteles");
    let (rows, free) = plan("vuelos después de las 20\nh");
    assert_eq!(rows[0].0, "después de las 20");
    assert_eq!(free, "vuelos h");
    // `y media` after a clock with its minutes joins nothing: the bound
    // ends at the minutes.
    for query in ["antes de las 19:30 horas y media", "desde las 19:30 horas y media"] {
        let (rows, free) = plan(query);
        assert_eq!(rows[0].0, query.trim_end_matches(" horas y media"), "{query}");
        assert_eq!(free, "horas media", "{query}");
    }
    assert_eq!(plan("antes de las 19 horas y media").0[0].0, "antes de las 19 horas y media");
    // A bound with no unit is unchanged.
    assert_eq!(plan("antes de las 19").0[0].0, "antes de las 19");
}
