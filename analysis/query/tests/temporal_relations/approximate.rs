use super::*;
use turbo_analysis_layers::TimeKind;

fn spanish() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// An impossible date never resolves to an epoch bound, and `around`,
/// `circa`, `alrededor de` or `cerca de` around it binds nothing: no
/// filter stands and the whole query stays free text (`#3930`). The
/// non-leap `2026-02-29` never resolves either; `2028-02-29` does.
#[test]
fn approximation_of_an_impossible_date_leaves_free_text() {
    let english = on_2026_07_14();
    let spanish = spanish();
    for (analyzer, query, free) in [
        (&english, "around 2026-02-30", "around 2026 02 30"),
        (&english, "circa 2026-02-30", "circa 2026 02 30"),
        (&english, "around 2026-02-29", "around 2026 02 29"),
        (&english, "meetings around 2026-02-30", "meetings around 2026 02 30"),
        (&spanish, "alrededor de 2026-02-30", "alrededor 2026 02 30"),
        (&spanish, "cerca de 2026-02-30", "cerca 2026 02 30"),
        (&spanish, "alrededor de 2026-02-29", "alrededor 2026 02 29"),
        (&spanish, "reunion alrededor de 2026-02-30", "reunion alrededor 2026 02 30"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
    }
}

/// An approximation on a resolvable date is unchanged: comparison, bounds,
/// relation and exact span stay, in English and in Spanish.
#[test]
fn approximation_of_a_valid_date_keeps_its_bound() {
    use QueryComparisonOp::Range;
    use Relation::Approx;
    let day = local("2026-02-28T00:00");
    let next_day = local("2026-03-01T00:00");
    check(&[
        ("around 2026-02-28", Range, day, next_day, Approx),
        ("circa 2026-02-28", Range, day, next_day, Approx),
        ("around 2028-02-29", Range, local("2028-02-29T00:00"), local("2028-03-01T00:00"), Approx),
    ]);
    let spanish = spanish();
    assert_eq!(
        row(&spanish, "alrededor de 2026-02-28"),
        ("alrededor de 2026-02-28".to_owned(), Range, day, next_day, Approx)
    );
    assert_eq!(row(&spanish, "cerca de 2026-02-28"), ("cerca de 2026-02-28".to_owned(), Range, day, next_day, Approx));
    assert_eq!(
        row(&spanish, "alrededor de 2028-02-29"),
        ("alrededor de 2028-02-29".to_owned(), Range, local("2028-02-29T00:00"), local("2028-03-01T00:00"), Approx)
    );
}

/// A cue the grammar leaves on a schedule or a duration is unchanged, and
/// a valid clock stays approximate next to schedule words.
#[test]
fn approximation_keeps_set_schedules_and_durations() {
    let english = on_2026_07_14();
    for (analyzer, query, surface, kind, relation, free) in [
        (&english, "around 5pm every day", "5pm every day", TimeKind::Set, Relation::None, "around"),
        (&english, "around 3 hours", "3 hours", TimeKind::Duration, Relation::None, "around"),
        (&english, "circa 3 hours", "3 hours", TimeKind::Duration, Relation::None, "circa"),
        (&spanish(), "cerca de las dos semanas", "dos semanas", TimeKind::Duration, Relation::None, "cerca"),
        (&spanish(), "alrededor de 5pm every day", "alrededor de 5pm", TimeKind::Time, Relation::Approx, "every day"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(&query[filter.span.range()], surface, "{query}");
        assert_eq!(t.kind, kind, "{query}");
        assert_eq!(t.modifier.relation, relation, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
    }
}
