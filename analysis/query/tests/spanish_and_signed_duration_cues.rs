//! Regression tests for #3510: comparison signs on durations, quantities and
//! money, Spanish duration cue phrases, and Spanish number-word durations.

use turbo_analysis_layers::{DAY_SECONDS, Relation, TimeKind};
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

const DAY_MS: i64 = DAY_SECONDS * 1_000;
const HOUR_MS: i64 = 3_600 * 1_000;

fn en_analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn es_analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn signed_duration_quantity_and_money_cues() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let en = en_analyzer();

    for (query, want_op, want_ms) in [
        ("<= 2 hours", Lte, 2 * HOUR_MS),
        ("<=2 hours", Lte, 2 * HOUR_MS),
        (">= 3 days", Gte, 3 * DAY_MS),
        (">=3 days", Gte, 3 * DAY_MS),
        ("< 1 hour", Lt, HOUR_MS),
        ("<1 hour", Lt, HOUR_MS),
        ("> 1 hour", Gt, HOUR_MS),
        ("> 2 hours", Gt, 2 * HOUR_MS),
    ] {
        let plan = en.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(
            (f.surface.as_str(), f.comparison, t.kind, t.duration_ms),
            (query, want_op, TimeKind::Duration, Some(want_ms)),
            "{query}"
        );
    }

    for (query, want_op) in [("> 5 km", Gt), (">= 5 km", Gte), ("< 5 km", Lt), ("<= 5 km", Lte), ("<=5 km", Lte)] {
        let plan = en.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert!(matches!(f.payload, StructuredFilterPayload::Quantity { .. }), "{query}: {f:?}");
        assert_eq!((f.surface.as_str(), f.comparison), (query, want_op), "{query}");
    }

    for (query, want_op) in
        [("< $50", Lt), ("<= $50", Lte), ("> $50", Gt), (">= $50", Gte), ("<=$50", Lte), ("<= €50", Lte)]
    {
        let plan = en.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert!(matches!(f.payload, StructuredFilterPayload::Money { .. }), "{query}: {f:?}");
        assert_eq!((f.surface.as_str(), f.comparison), (query, want_op), "{query}");
    }

    // Negative sign cases: markup tags and compound operators are not comparison signs.
    for query in ["<td>5 km</td>", "a->5 km"] {
        let plan = en.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert!(matches!(f.payload, StructuredFilterPayload::Quantity { .. }), "{query}: {f:?}");
        assert_eq!((f.surface.as_str(), f.comparison), ("5 km", QueryComparisonOp::Eq), "{query}");
    }

    // Plain duration and point-in-time queries remain unchanged.
    for (query, want_op) in [("2 hours", QueryComparisonOp::Eq), ("before 3pm", Lt), ("after 2016", Gte)] {
        let plan = en.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!((f.surface.as_str(), f.comparison), (query, want_op), "{query}");
    }
}

#[test]
fn spanish_duration_cues_and_number_words() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lte};
    let es = es_analyzer();

    for (query, want_op, want_ms) in [
        ("al menos 2 semanas", Gte, 14 * DAY_MS),
        ("por lo menos 2 horas", Gte, 2 * HOUR_MS),
        ("como mínimo 2 semanas", Gte, 14 * DAY_MS),
        ("como minimo 2 semanas", Gte, 14 * DAY_MS),
        ("como máximo 3 días", Lte, 3 * DAY_MS),
        ("como maximo 3 días", Lte, 3 * DAY_MS),
        ("dos horas", Eq, 2 * HOUR_MS),
        ("tres días", Eq, 3 * DAY_MS),
        ("más de dos horas", Gt, 2 * HOUR_MS),
        ("no más de 4 días", Lte, 4 * DAY_MS),
    ] {
        let plan = es.analyze(query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(
            (f.surface.as_str(), f.comparison, t.kind, t.duration_ms),
            (query, want_op, TimeKind::Duration, Some(want_ms)),
            "{query}"
        );
    }
}

/// A sign before a duration names the relation; a cue word leaves it unset.
#[test]
fn a_signed_duration_keeps_its_relation() {
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    for (query, want) in [
        ("< 3 hours", Relation::Less),
        ("<= 2 days", Relation::Until),
        ("> 1 week", Relation::More),
        (">= 30 minutes", Relation::Since),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(t.modifier.relation, want, "{query}");
    }
}

/// A spelled Spanish hour keeps the meridiem after it, as a digit hour does.
#[test]
fn a_spelled_hour_keeps_its_meridiem() {
    for analyzer in [en_analyzer(), es_analyzer()] {
        for (query, want) in [
            ("lunes a las tres p.m.", "XXXX-WXX-1T15"),
            ("lunes a las tres pm", "XXXX-WXX-1T15"),
            ("vuelos a Madrid el martes a las tres p.m.", "XXXX-WXX-2T15"),
            ("citas del 5 de mayo a las tres p. m.", "XXXX-05-05T15"),
            ("lunes a las tres p. m.", "XXXX-WXX-1T15"),
            ("vuelos a Madrid el martes a las tres p. m.", "XXXX-WXX-2T15"),
            ("lunes a las 3 p.m.", "XXXX-WXX-1T15"),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let times: Vec<_> = plan
                .filters
                .iter()
                .filter_map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => Some(t.value_text.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(times, [want], "{query}");
        }
    }
}

/// A spelled hour said with `horas` after `las` is a clock the grammar does
/// not read, so it gives no duration; spelled durations keep theirs.
#[test]
fn a_spelled_clock_hour_in_horas_is_no_duration() {
    let analyzer = es_analyzer();
    let durations = |query: &str| -> Vec<String> {
        let plan = analyzer.analyze(query).unwrap();
        plan.filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) if t.kind == TimeKind::Duration => Some(t.value_text.clone()),
                _ => None,
            })
            .collect()
    };
    for query in [
        "a las quince horas del lunes",
        "hasta las trece horas",
        "a las dos horas de la tarde",
        "cierra a las veinte horas",
        "antes de las nueve horas",
        "las quince horas",
        "el tren de las doce hrs",
        "a las quince horas.",
        "¿Qué pasó a las quince horas?",
        "(a las veinte horas)",
        "reunión a las quince horas, lunes",
    ] {
        assert!(durations(query).is_empty(), "{query}: {:?}", durations(query));
    }
    for (query, want) in [
        ("vuelos de quince horas", "PT15H"),
        ("durante las trece horas", "PT13H"),
        ("menos de tres horas", "PT3H"),
        ("vuelos de quince horas.", "PT15H"),
        ("durante las trece horas.", "PT13H"),
    ] {
        assert_eq!(durations(query), [want], "{query}");
    }
}

/// A negation before a sign leaves the value plain, as main reads it.
#[test]
fn a_negated_sign_is_no_bound() {
    let analyzer = en_analyzer();
    for query in ["not < $50", "not <$50", "not > 10 kg"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.iter().all(|f| f.comparison == QueryComparisonOp::Eq), "{query}: {:?}", plan.filters);
    }
}
