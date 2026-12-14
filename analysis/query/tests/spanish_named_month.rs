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
        ("antes del 31 de abril de 2026", "31 abril 2026"),
        ("31 de set. de 2026", "31 set 2026"),
        ("31 de set de 2026", "31 set 2026"),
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
        ("30 de set. de 2026", "2026-09-30T00:00:00"),
        ("set. de 2026", "2026-09-01T00:00:00"),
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

#[test]
fn mixed_ranges_keep_the_valid_day_and_valid_ranges_stay_whole() {
    let (one, doc) = profiles();
    let valid = "entre 30 de abril de 2026 y 1 de mayo de 2026";
    for (query, surface, free, start, end) in [
        ("2 de abril al 31 de abril", "2 de abril", "31 abril", "2027-04-02", "2027-04-03"),
        (
            "del 31 de abril de 2026 al 2 de mayo de 2026",
            "2 de mayo de 2026",
            "31 abril 2026",
            "2026-05-02",
            "2026-05-03",
        ),
        (
            "entre 31 de abril de 2026 y 1 de mayo de 2026",
            "1 de mayo de 2026",
            "31 abril 2026",
            "2026-05-01",
            "2026-05-02",
        ),
        (valid, valid, "", "2026-04-30", "2026-05-02"),
    ] {
        let midnight = |date| Some(DateTime::midnight(Date::parse(date).unwrap()).local_seconds());
        let expected = (midnight(start), midnight(end));
        let plan = one.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(plan.free_text, free, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), expected, "{query}");
        let analysis = doc.analyze(query).unwrap();
        let filters: Vec<_> = analysis.temporal_filters().collect();
        let [(filter, t)] = filters.as_slice() else { panic!("{query}: {filters:?}") };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(analysis.free_text, free, "{query}");
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), expected, "{query}");
    }
}
