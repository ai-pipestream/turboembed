use turbo_analysis_layers::{Relation, TimeKind};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

#[test]
fn approximate_clocks_keep_the_cue_date_and_grain() {
    let analyzer = analyzer();
    let monday = DateTime::parse("2026-07-20T15:00").unwrap().local_seconds();
    let today = DateTime::parse("2026-07-14T00:00").unwrap().local_seconds();
    for (prefix, surface, kind, start, seconds, free) in [
        ("", "alrededor de las 3 de la tarde", TimeKind::Time, 15 * 3600, 3600, ""),
        ("reunión ", "CERCA de las 3 de la tarde", TimeKind::Time, 15 * 3600, 3600, "reunión"),
        ("el ", "lunes alrededor de las 3 de la tarde", TimeKind::DateTime, monday, 3600, ""),
        ("el ", "lunes cerca de las 3 de la tarde", TimeKind::DateTime, monday, 3600, ""),
        ("el ", "14 de julio alrededor de las 3", TimeKind::DateTime, today + 3 * 3600, 3600, ""),
        ("", "cerca de las tres", TimeKind::Time, 3 * 3600, 3600, ""),
        ("", "alrededor de las dos y media", TimeKind::Time, 9000, 60, ""),
        ("", "cerca de las 3:30", TimeKind::Time, 12600, 60, ""),
        ("", "mañana alrededor de las 10 de la mañana", TimeKind::DateTime, today + 34 * 3600, 3600, ""),
        ("", "alrededor de hoy", TimeKind::Date, today, 86400, ""),
        ("", "cerca de mañana", TimeKind::Date, today + 86400, 86400, ""),
    ] {
        let query = format!("{prefix}{surface}");
        let plan = analyzer.analyze(&query).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
        assert_eq!(f.surface, surface, "{query}");
        assert_eq!(&query[f.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.modifier.relation, Relation::Approx, "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(start + seconds)), "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}

#[test]
fn proximity_and_detached_cues_do_not_modify_times() {
    let analyzer = analyzer();
    for query in [
        "cerca de Madrid",
        "cerca de las 3 personas",
        "cerca de las dos y media personas",
        "cerca de las 3 y media personas",
        "cerca de las dos y treinta personas",
        "cerca de las tres y cuarto personas",
        "cerca de las tres menos cuarto personas",
        "alrededor de las tres personas",
        "alrededor de la mesa",
        "cerca\nde hoy",
        "alrededor de\nlas 3 de la tarde",
        "cerca, de mañana",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        for f in plan.filters {
            if let StructuredFilterPayload::Temporal(t) = f.payload {
                assert_ne!(t.modifier.relation, Relation::Approx, "{query}");
            }
        }
    }
}
