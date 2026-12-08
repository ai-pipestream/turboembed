//! Spanish symbolic clock bounds vs quantities in `OnePassQueryAnalyzer`.

use turbo_analysis_layers::Relation;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Relation);
type Case = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>, Relation);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn on_2026_07_14() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

fn row(analyzer: &OnePassQueryAnalyzer, query: &str) -> Row {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query:?}");
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation)
}

fn check(cases: &[Case]) {
    let analyzer = on_2026_07_14();
    let misses: Vec<String> = cases
        .iter()
        .filter_map(|&(query, comparison, start, end, relation)| {
            let got = row(&analyzer, query);
            let want = (query.to_owned(), comparison, start, end, relation);
            (got != want).then(|| format!("{query}: got {got:?}, want {want:?}"))
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn spanish_quantity_comparison_after_a_weekday_preserves_the_day_filter() {
    let analyzer = on_2026_07_14();
    for query in [
        "ventas del lunes > el 3% del total",
        "ventas el lunes > el 5 por ciento",
        "avance del lunes > los 3 km",
        "cajas el lunes > las 3 en stock",
        "distancia el lunes > las 3 millas",
        "distancia el lunes > las 3,5 millas",
        "distancia el lunes > las tres millas",
        "ventas el lunes > las tres%",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let times: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { return None };
                Some((f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            })
            .collect();
        assert_eq!(
            times,
            [("lunes", QueryComparisonOp::Range, local("2026-07-20T00:00"), local("2026-07-21T00:00"))],
            "{query}"
        );
    }
}

#[test]
fn signed_bare_hour_before_an_hour_word_or_another_comparison() {
    let analyzer = on_2026_07_14();
    for query in ["citas el lunes > las 3 horas", "citas el lunes > las 3 y < las 5"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            plan.filters.iter().any(|f| f.surface == "lunes > las 3"
                && f.comparison == QueryComparisonOp::Gt
                && matches!(&f.payload, StructuredFilterPayload::Temporal(t)
                if t.start_epoch_seconds == local("2026-07-20T03:00") && t.end_epoch_seconds.is_none())),
            "{query}"
        );
    }
}

#[test]
fn signed_spanish_spelled_clock_qualifiers() {
    check(&[
        ("lunes > las tres y media", QueryComparisonOp::Gt, local("2026-07-20T03:30"), None, Relation::After),
        ("lunes > las tres de la tarde", QueryComparisonOp::Gt, local("2026-07-20T15:00"), None, Relation::After),
    ]);
}

#[test]
fn signed_spanish_hour_quantity_with_context() {
    let analyzer = on_2026_07_14();
    for (query, duration) in
        [("lunes > las tres horas de espera", "tres horas"), ("lunes > las 3 horas de espera", "3 horas")]
    {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(plan.filters.len(), 2, "{query}: {:?}", plan.filters);
        let day = &plan.filters[0];
        let amount = &plan.filters[1];
        assert_eq!((day.surface.as_str(), day.comparison), ("lunes", QueryComparisonOp::Range), "{query}");
        assert!(
            matches!(&day.payload, StructuredFilterPayload::Temporal(t)
            if t.start_epoch_seconds == local("2026-07-20T00:00")
                && t.end_epoch_seconds == local("2026-07-21T00:00")),
            "{query}"
        );
        assert_eq!(amount.surface, duration, "{query}");
        assert!(
            matches!(&amount.payload, StructuredFilterPayload::Temporal(t)
            if t.duration_ms == Some(10_800_000)
                && t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none()),
            "{query}"
        );
    }
}

#[test]
fn signed_spanish_bare_hours_keep_their_strictness() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    use Relation::{After, Before, Since, Until};
    check(&[
        ("lunes >= las 3", Gte, local("2026-07-20T03:00"), None, Since),
        ("lunes < las 3", Lt, None, local("2026-07-20T03:00"), Before),
        ("lunes <= la 1", Lte, None, local("2026-07-20T01:00"), Until),
        ("lunes > la una", Gt, local("2026-07-20T01:00"), None, After),
        ("lunes > las doce", Gt, local("2026-07-20T12:00"), None, After),
    ]);
}

#[test]
fn a_part_of_the_day_after_en_punto_joins_a_signed_clock() {
    use QueryComparisonOp::{Gt, Lte};
    use Relation::{After, Until};
    check(&[
        ("lunes > las 3 en punto de la tarde", Gt, local("2026-07-20T15:00"), None, After),
        ("lunes <= las 3 en punto de la tarde", Lte, None, local("2026-07-20T15:00"), Until),
    ]);
    let analyzer = on_2026_07_14();
    let plan = analyzer.analyze("café 🚆: citas el lunes > las 3 en punto de la tarde; quedan plazas").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.span.start, filter.span.end), (21, 55));
    assert_eq!(filter.surface, "lunes > las 3 en punto de la tarde");
    let plan = analyzer.analyze("entre las 3 en punto y las 5 en punto del lunes").unwrap();
    assert!(
        !plan.filters.iter().any(|f| matches!(&f.payload, StructuredFilterPayload::Temporal(t)
            if t.start_epoch_seconds == local("2026-07-20T05:00"))),
        "{:?}",
        plan.filters
    );
}

#[test]
fn a_spaced_meridiem_joins_a_signed_clock() {
    use QueryComparisonOp::{Gt, Lt, Lte};
    use Relation::{After, Until};
    check(&[
        ("lunes > las 3 p. m.", Gt, local("2026-07-20T15:00"), None, After),
        ("lunes <= las 9 p. m.", Lte, None, local("2026-07-20T21:00"), Until),
        ("lunes > las 3 y media p. m.", Gt, local("2026-07-20T15:30"), None, After),
    ]);
    let analyzer = on_2026_07_14();
    for (query, second, end) in [
        ("lunes > las 3 y < las 5 p. m.", "< las 5 p. m.", 61_200),
        ("lunes > las 3 y < las 5 a. m.", "< las 5 a. m.", 18_000),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.as_str(), f.comparison, t.end_epoch_seconds)),
                _ => None,
            })
            .collect();
        assert_eq!(got, [("lunes > las 3", Gt, None), (second, Lt, Some(end))], "{query}");
    }
}

#[test]
fn a_time_past_a_signed_window_is_not_read_from_the_cut_text() {
    let analyzer = on_2026_07_14();
    for query in ["lunes > las 3 medianoche del martes", "lunes > las 3 medianoche de mañana"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(!plan.filters.iter().any(|f| f.surface == "medianoche"), "{query}: {:?}", plan.filters);
    }
}

#[test]
fn a_second_signed_hour_is_read_with_the_word_after_it() {
    let analyzer = on_2026_07_14();
    let surfaces = |query: &str| {
        let plan = analyzer.analyze(query).unwrap();
        plan.filters
            .iter()
            .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
            .map(|f| (f.surface.clone(), f.comparison))
            .collect::<Vec<_>>()
    };
    let monday_after_three = ("lunes > las 3".to_owned(), QueryComparisonOp::Gt);
    for query in ["lunes > las 3 y < las 5 personas", "lunes > las 3 y < las cinco personas"] {
        assert_eq!(surfaces(query), std::slice::from_ref(&monday_after_three), "{query}");
    }
    assert_eq!(
        surfaces("lunes > las 3 y < las 5 en punto"),
        [monday_after_three, ("< las 5 en punto".to_owned(), QueryComparisonOp::Lt)]
    );
}
