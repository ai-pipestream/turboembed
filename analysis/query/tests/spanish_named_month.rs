//! A rejected day must not leave a shorter month filter in either profile.

use turbo_analysis_layers::{Date, DateTime};
use turbo_query::{OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

fn profiles() -> (OnePassQueryAnalyzer, QueryAnalysisProfile) {
    let date = Date::new(2026, 7, 14).unwrap();
    let one = OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    let doc = QueryAnalysisProfile::builder().with_default_language("es").with_reference_date(date).build().unwrap();
    (one, doc)
}

#[test]
fn impossible_day_keeps_the_month_and_year_in_free_text() {
    let (one, doc) = profiles();
    for (query, free) in [
        ("31 de abril de 2026", "31 abril 2026"),
        ("31 de febrero de 2026", "31 febrero 2026"),
        ("31 de junio", "31 junio"),
        ("31 de septiembre del 2026", "31 septiembre 2026"),
        ("31 de noviembre de 2026", "31 noviembre 2026"),
    ] {
        let plan = one.analyze(query).unwrap();
        let analysis = doc.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        assert_eq!(plan.free_text, free, "{query}");
        assert!(analysis.filters.is_empty(), "{query}: {:?}", analysis.filters);
        assert_eq!(analysis.free_text, free, "{query}");
    }
}

#[test]
fn valid_day_and_month_keep_their_full_span_and_start() {
    let (one, doc) = profiles();
    for (query, start) in [
        ("30 de abril de 2026", "2026-04-30T00:00:00"),
        ("31 de mayo de 2026", "2026-05-31T00:00:00"),
        ("29 de febrero de 2028", "2028-02-29T00:00:00"),
        ("abril de 2026", "2026-04-01T00:00:00"),
    ] {
        let expected = Some(DateTime::parse(start).unwrap().local_seconds());
        let plan = one.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(t.start_epoch_seconds, expected, "{query}");
        let analysis = doc.analyze(query).unwrap();
        let filters: Vec<_> = analysis.temporal_filters().collect();
        let [(filter, t)] = filters.as_slice() else { panic!("{query}: {filters:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(t.start_epoch_seconds, expected, "{query}");
    }
}
