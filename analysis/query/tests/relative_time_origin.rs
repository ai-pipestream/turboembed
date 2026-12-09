use turbo_analysis_layers::Origin;
use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(lang: &str, reference: Date) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_default_language(lang).with_reference_date(reference).build().unwrap()
}

fn temporal_origin_and_bounds(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Origin, Option<i64>, Option<i64>) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    (t.origin, t.start_epoch_seconds, t.end_epoch_seconds)
}

#[test]
fn english_and_spanish_reference_dependent_dates_report_relative() {
    let july_14 = Date::new(2026, 7, 14).unwrap();
    let july_23 = Date::new(2026, 7, 23).unwrap();
    let aug_14 = Date::new(2026, 8, 14).unwrap();
    let cases = [
        ("en", "previous week", july_14, july_23),
        ("en", "following friday", july_14, july_23),
        ("en", "upcoming friday", july_14, july_23),
        ("en", "friday", july_14, july_23),
        ("en", "prior month", july_14, aug_14),
        ("en", "current month", july_14, aug_14),
        ("en", "today", july_14, july_23),
        ("en", "tomorrow", july_14, july_23),
        ("es", "el viernes", july_14, july_23),
        ("es", "la semana anterior", july_14, july_23),
        ("es", "dentro de 3 días", july_14, july_23),
        ("es", "mañana", july_14, july_23),
    ];
    for (lang, query, d1, d2) in cases {
        let a1 = analyzer(lang, d1);
        let a2 = analyzer(lang, d2);
        let (o1, s1, e1) = temporal_origin_and_bounds(&a1, query);
        let (o2, s2, e2) = temporal_origin_and_bounds(&a2, query);
        assert_eq!(o1, Origin::Relative, "{lang} {query} at {d1}");
        assert_eq!(o2, Origin::Relative, "{lang} {query} at {d2}");
        assert_ne!((s1, e1), (s2, e2), "{lang} {query} bounds must move with the reference");
    }
}

#[test]
fn fixed_dates_stay_absolute_across_reference_dates() {
    let july_14 = Date::new(2026, 7, 14).unwrap();
    let july_23 = Date::new(2026, 7, 23).unwrap();
    for (lang, query) in
        [("en", "2026-03-12"), ("en", "in 2025"), ("en", "12/03/1985"), ("es", "2026-03-12"), ("es", "en 2025")]
    {
        let a1 = analyzer(lang, july_14);
        let a2 = analyzer(lang, july_23);
        let (o1, s1, e1) = temporal_origin_and_bounds(&a1, query);
        let (o2, s2, e2) = temporal_origin_and_bounds(&a2, query);
        assert_eq!(o1, Origin::Absolute, "{lang} {query} at 2026-07-14");
        assert_eq!(o2, Origin::Absolute, "{lang} {query} at 2026-07-23");
        assert_eq!((s1, e1), (s2, e2), "{lang} {query} bounds must not move with the reference");
    }
}
