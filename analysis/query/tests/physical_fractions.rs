//! A slash fraction counts the physical unit as a whole (#4446). Neither
//! planner should bind the denominator alone or leave the numerator behind.

use turbo_query::{
    Date, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn analyzers() -> (OnePassQueryAnalyzer, QueryAnalysisProfile) {
    let date = Date::new(2026, 7, 14).unwrap();
    (
        OnePassQueryAnalyzer::builder().with_default_language("en").with_reference_date(date).build().unwrap(),
        QueryAnalysisProfile::with_reference_date(date),
    )
}

#[test]
fn complete_fractions_keep_their_values_units_and_source_spans() {
    let (planner, profile) = analyzers();
    for (query, decimal, unit, si, base) in [
        ("1/2 meters", "0.5", "m", "0.5", "m"),
        ("1/2 mm", "0.5", "mm", "0.0005", "m"),
        ("1/2 km", "0.5", "km", "500", "m"),
        ("3/4 meters", "0.75", "m", "0.75", "m"),
        ("1 1/2 meters", "1.5", "m", "1.5", "m"),
        ("-1 1/2 mm", "-1.5", "mm", "-0.0015", "m"),
        ("3/2km", "1.5", "km", "1500", "m"),
        ("2 1/2 ft", "2.5", "ft", "0.762", "m"),
        ("3/4 liters", "0.75", "l", "0.00075", "m³"),
        ("0/2 kg", "0", "kg", "0", "kg"),
    ] {
        let plan = planner.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Quantity { raw, si_base_unit, si_plain_value, si_value_f64, .. } = &filter.payload
        else {
            panic!("{query}: {filter:?}");
        };
        assert_eq!((raw.decimal_text.as_str(), raw.unit.as_str()), (decimal, unit), "{query}");
        assert_eq!((si_plain_value.as_str(), si_base_unit.as_str()), (si, base), "{query}");
        assert_eq!(*si_value_f64, si.parse::<f64>().unwrap(), "{query}");
        assert_eq!(filter.surface, query);
        assert_eq!(filter.span, filter.value_span);
        assert_eq!(&query[filter.value_span.range()], query);
        assert!(plan.free_text.is_empty() && plan.residual_terms.is_empty(), "{query}");

        let analysis = profile.analyze(query).unwrap();
        let [value] = analysis.filters.as_slice() else { panic!("{query}: {:?}", analysis.filters) };
        assert_eq!(value.kind, FilterKind::Quantity(raw.clone()), "{query}");
        assert_eq!(value.span, filter.value_span);
        assert_eq!(value.surface, query);
        assert!(analysis.free_text_spans.is_empty() && analysis.residual_terms.is_empty(), "{query}");
    }
}

#[test]
fn comparison_widens_only_the_outer_span() {
    let (planner, profile) = analyzers();
    let query = "📏 café under １/２ km trim";
    let plan = planner.analyze(query).unwrap();
    let [f] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(f.comparison, QueryComparisonOp::Lt);
    assert_eq!(&query[f.span.range()], "under １/２ km");
    assert_eq!(&query[f.value_span.range()], "１/２ km");
    assert!(matches!(f.payload, StructuredFilterPayload::Quantity { si_value_f64: 500.0, .. }));
    assert_eq!(plan.free_text, "café trim");
    let analysis = profile.analyze(query).unwrap();
    let (value, q) = analysis.quantity_filters().next().unwrap();
    assert_eq!(value.span, f.value_span);
    assert_eq!(q.decimal_text, "0.5");
}

#[test]
fn refused_fractions_do_not_leave_denominator_filters() {
    let (planner, profile) = analyzers();
    for query in [
        "1/0 mm",
        "1/0 m",
        "1 1/0 meters",
        "０/０ kg",
        "1//2 km",
        "1 / / 2 mm",
        "1⁄2 mm",
        "1/-2 kg",
        "1/2.5 liters",
        "1 / 2 meters",
        "1/ 2km",
        "1 /2 cm",
        "1/0 km/h",
        "1/0 cm²",
        "1/0 MB",
        "1/0 GB",
        "1/0 MB/s",
        "1/0 hours",
        "１/０ hours",
        "١/٠ minutes",
        "５/６ hours",
        "１/２ hours",
        "٣ ١/٢ hours",
        "５/6 hours",
        "٥/6 minutes",
        "1/0 years old",
    ] {
        let plan = planner.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        let analysis = profile.analyze(query).unwrap();
        assert!(analysis.filters.is_empty(), "{query}: {:?}", analysis.filters);
    }
}

#[test]
fn other_filters_keep_their_own_spans() {
    let (planner, profile) = analyzers();
    for (query, want) in [
        ("1/0 mm and 4 kg", &["4 kg"][..]),
        ("1/2 meters 3/4 kg", &["1/2 meters", "3/4 kg"]),
        ("€12.5 1/2 meters", &["€12.5", "1/2 meters"]),
        ("$5 / 2 meters", &["$5", "2 meters"]),
        ("1/2 / 3 mm", &["1/2", "3 mm"]),
        ("1/2/2026 meters", &["1/2/2026"]),
        ("1/2/2026 mm", &["1/2/2026"]),
        ("1/2", &["1/2"]),
        ("1/2 hour ago", &["1/2 hour ago"]),
        ("１/２ km and 5 minutes", &["１/２ km", "5 minutes"]),
        ("１/０ hours and ４ kg", &["４ kg"]),
        ("1/2%", &["1/2%"]),
        ("1/2 M", &["1/2"]),
        ("2 m2 / 3 mm", &["2 m2", "3 mm"]),
        ("x2 / 3 mm", &["3 mm"]),
        ("20 / 1/2 kg", &["1/2 kg"]),
        ("20 / 1 1/2 kg", &["1 1/2 kg"]),
        ("1/\n\n2 kg", &["2 kg"]),
    ] {
        let plan = planner.analyze(query).unwrap();
        let spans: Vec<_> = plan.filters.iter().map(|f| &query[f.value_span.range()]).collect();
        assert_eq!(spans, want, "{query}");
        let analysis = profile.analyze(query).unwrap();
        let spans: Vec<_> = analysis.filters.iter().map(|f| &query[f.span.range()]).collect();
        assert_eq!(spans, want, "{query}");
    }
}
