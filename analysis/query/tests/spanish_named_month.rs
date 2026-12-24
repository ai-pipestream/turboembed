//! A rejected day must not leave a shorter month filter in either profile.

use turbo_analysis_layers::{Date, DateTime, TimeKind};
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
        ("abril 31 de 2026", "abril 31 2026"),
        ("junio 31 de 2026", "junio 31 2026"),
        ("antes del 31 de abril de 2026", "31 abril 2026"),
        ("31 de set. de 2026", "31 set 2026"),
        ("31 de set de 2026", "31 set 2026"),
        ("antes del 29 de febrero de 2026 a las 5", "29 febrero 2026 5"),
        ("antes del 30 de febrero de 2026 a las 17 horas", "30 febrero 2026 17 horas"),
        ("antes del 30 de febrero a las 17:00", "30 febrero 17 00"),
        ("antes del 30 de febrero de 2026 a las 17:20", "30 febrero 2026 17 20"),
        ("antes del 30 de febrero a las 5", "30 febrero 5"),
        ("antes del 30 de febrero de 2026 a las 5", "30 febrero 2026 5"),
        ("antes del 30 de febrero de 2026", "30 febrero 2026"),
        ("antes del 29 de febrero de 2026", "29 febrero 2026"),
        ("después del 30 de febrero de 2028", "después 30 febrero 2028"),
        ("antes del 30 de febrero", "30 febrero"),
        ("antes del 29 de feb. de 1900", "29 feb 1900"),
        ("< 29 de febrero de 2100", "29 febrero 2100"),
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
        ("29 de febrero", "2028-02-29T00:00:00"),
        ("2026", "2026-01-01T00:00:00"),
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
    use turbo_query::QueryComparisonOp::{Gte, Range};
    let (one, doc) = profiles();
    let valid = "entre 30 de abril de 2026 y 1 de mayo de 2026";
    let leap_range = "entre 29 de febrero de 2028 y 1 de marzo de 2028";
    let inherited = "del 29 de febrero al 1 de marzo de 2028";
    let shared = "del 28 al 29 de febrero de 2028";
    let valid_shared = "desde 28 hasta 29 de febrero de 2028";
    // (query, surface, free text, start day, end day, comparison)
    for (query, surface, free, start, end, op) in [
        ("desde 28 hasta 30 de febrero de 2028", "desde 28", "30 febrero 2028", "2028-02-28", None, Gte),
        (
            "desde 30 hasta 28 de febrero de 2028",
            "28 de febrero de 2028",
            "30",
            "2028-02-28",
            Some("2028-02-29"),
            Range,
        ),
        (
            "del 28 de febrero al 29 de febrero de 2026",
            "del 28 de febrero",
            "29 febrero 2026",
            "2026-02-28",
            Some("2026-03-01"),
            Range,
        ),
        (
            "del 28 de diciembre al 29 de febrero de 2026",
            "del 28 de diciembre",
            "29 febrero 2026",
            "2025-12-28",
            Some("2025-12-29"),
            Range,
        ),
        (
            "del 28 de febrero al 29 de febrero de 2028",
            "del 28 de febrero al 29 de febrero de 2028",
            "",
            "2028-02-28",
            Some("2028-03-01"),
            Range,
        ),
        (valid_shared, valid_shared, "", "2028-02-28", Some("2028-03-01"), Range),
        (
            "del 29 de febrero al 1 de marzo de 2026",
            "1 de marzo de 2026",
            "29 febrero",
            "2026-03-01",
            Some("2026-03-02"),
            Range,
        ),
        ("del 28 al 30 de febrero de 2028", "del 28", "30 febrero 2028", "2028-02-28", Some("2028-02-29"), Range),
        ("del 28 al 29 de febrero de 2026", "del 28", "29 febrero 2026", "2026-02-28", Some("2026-03-01"), Range),
        ("del 30 al 28 de febrero de 2028", "28 de febrero de 2028", "30", "2028-02-28", Some("2028-02-29"), Range),
        (inherited, inherited, "", "2028-02-29", Some("2028-03-02"), Range),
        (shared, shared, "", "2028-02-28", Some("2028-03-01"), Range),
        (leap_range, leap_range, "", "2028-02-29", Some("2028-03-02"), Range),
        (
            "entre 29 de febrero de 2026 y 1 de marzo de 2026",
            "1 de marzo de 2026",
            "29 febrero 2026",
            "2026-03-01",
            Some("2026-03-02"),
            Range,
        ),
        (
            "del 28 de febrero de 2028 al 30 de febrero de 2028",
            "28 de febrero de 2028",
            "30 febrero 2028",
            "2028-02-28",
            Some("2028-02-29"),
            Range,
        ),
        ("2 de abril al 31 de abril", "2 de abril", "31 abril", "2027-04-02", Some("2027-04-03"), Range),
        (
            "del 31 de abril de 2026 al 2 de mayo de 2026",
            "2 de mayo de 2026",
            "31 abril 2026",
            "2026-05-02",
            Some("2026-05-03"),
            Range,
        ),
        (
            "entre 31 de abril de 2026 y 1 de mayo de 2026",
            "1 de mayo de 2026",
            "31 abril 2026",
            "2026-05-01",
            Some("2026-05-02"),
            Range,
        ),
        (valid, valid, "", "2026-04-30", Some("2026-05-02"), Range),
    ] {
        let midnight = |date| Some(DateTime::midnight(Date::parse(date).unwrap()).local_seconds());
        let expected = (midnight(start), end.and_then(midnight));
        let plan = one.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, surface, "{query}");
        assert_eq!(filter.comparison, op, "{query}");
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

#[test]
fn before_a_leap_day_keeps_the_comparison_with_or_without_a_year() {
    let (one, doc) = profiles();
    for (query, date) in [
        ("antes del 29 de febrero de 2000", "2000-02-29T00:00:00"),
        ("antes del 29 de febrero", "2028-02-29T00:00:00"),
        ("antes del 29 de febrero de 2028 a las 17 horas", "2028-02-29T17:00:00"),
        ("antes del 29 de febrero a las 17:00", "2028-02-29T17:00:00"),
        ("antes del 29 de febrero de 2028 a las 17:20", "2028-02-29T17:20:00"),
        ("antes del 29 de febrero a las 5", "2028-02-29T05:00:00"),
    ] {
        let end = Some(DateTime::parse(date).unwrap().local_seconds());
        let plan = one.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(filter.comparison, turbo_query::QueryComparisonOp::Lt);
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (None, end), "{query}");
        let analysis = doc.analyze(query).unwrap();
        let filters: Vec<_> = analysis.temporal_filters().collect();
        let [(filter, t)] = filters.as_slice() else { panic!("{query}: {filters:?}") };
        assert_eq!(filter.surface, query);
        assert_eq!(t.modifier.relation, turbo_analysis_layers::Relation::Before);
        assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (None, end), "{query}");
    }
}

#[test]
fn a_clock_on_the_last_day_keeps_the_shared_month_or_year() {
    use turbo_query::QueryComparisonOp::{Gte, Range};
    let (one, doc) = profiles();
    // A minute clock or joined hour can have its own reading. An invalid
    // endpoint must mask that reading along with its nested year.
    // (dates, surface, free text, from day, until day, invalid end, comparison)
    for (dates, surface, free, from, until, invalid_end, op) in [
        ("del 28 al 30 de febrero de 2028", "del 28", "30 febrero 2028", "2028-02-28", Some("2028-02-29"), true, Range),
        ("desde 28 hasta 30 de febrero de 2028", "desde 28", "30 febrero 2028", "2028-02-28", None, true, Gte),
        (
            "del 28 de febrero al 29 de febrero de 2026",
            "del 28 de febrero",
            "29 febrero 2026",
            "2026-02-28",
            Some("2026-03-01"),
            true,
            Range,
        ),
        (
            "del 28 al 29 de febrero de 2028",
            "del 28 al 29 de febrero de 2028",
            "",
            "2028-02-28",
            Some("2028-03-01"),
            false,
            Range,
        ),
        (
            "del 28 de febrero al 29 de febrero de 2028",
            "del 28 de febrero al 29 de febrero de 2028",
            "",
            "2028-02-28",
            Some("2028-03-01"),
            false,
            Range,
        ),
        (
            "del 29 de febrero al 1 de marzo de 2026",
            "1 de marzo de 2026",
            "29 febrero",
            "2026-03-01",
            Some("2026-03-02"),
            false,
            Range,
        ),
        (
            "del 28 al 30 de abril de 2028",
            "del 28 al 30 de abril de 2028",
            "",
            "2028-04-28",
            Some("2028-05-01"),
            false,
            Range,
        ),
    ] {
        let midnight = |date| Some(DateTime::midnight(Date::parse(date).unwrap()).local_seconds());
        let expected = (midnight(from), until.and_then(midnight));
        for (clock, words) in [("5", "5"), ("17:00", "17 00"), ("17 horas", "17 horas"), ("17h", "17h")] {
            let query = format!("{dates} a las {clock}");
            let separate = !invalid_end && matches!(clock, "17:00" | "17h");
            let residual = if separate { free.to_owned() } else { format!("{free} {words}").trim().to_owned() };
            let plan = one.analyze(&query).unwrap();
            let analysis = doc.analyze(&query).unwrap();
            let filters: Vec<_> = analysis.temporal_filters().collect();
            assert_eq!(plan.filters.len(), 1 + usize::from(separate), "{query}: {:?}", plan.filters);
            assert_eq!(filters.len(), plan.filters.len(), "{query}");
            assert_eq!(plan.free_text, residual, "{query}");
            assert_eq!(analysis.free_text, residual, "{query}");
            if separate {
                let second = &plan.filters[1];
                let StructuredFilterPayload::Temporal(t) = &second.payload else { panic!("{query}: {second:?}") };
                assert_eq!(second.comparison, turbo_query::QueryComparisonOp::Range, "{query}");
                let start = 17 * 3600;
                let end = start + if clock == "17h" { 3600 } else { 60 };
                for (span, t) in [(second.span, t), (filters[1].0.span, filters[1].1)] {
                    assert_eq!(&query[span.range()], clock, "{query}");
                    assert_eq!(t.kind, TimeKind::Time, "{query}");
                    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(start), Some(end)), "{query}");
                }
            }
            let first = &plan.filters[0];
            let StructuredFilterPayload::Temporal(t) = &first.payload else { panic!("{query}: {first:?}") };
            assert_eq!(first.comparison, op, "{query}");
            for (span, t) in [(first.span, t), (filters[0].0.span, filters[0].1)] {
                assert_eq!(&query[span.range()], surface, "{query}");
                assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), expected, "{query}");
            }
        }
    }
}

#[test]
fn joined_hour_counts_after_a_range_stay_durations() {
    let (one, doc) = profiles();
    for (suffix, surface, hours) in
        [("dura 17h", "17h", 17), ("a las 17h diarias", "17h", 17), ("a las 2h de la cirugía", "2h", 2)]
    {
        let query = format!("del 28 al 29 de febrero de 2028 {suffix}");
        let plan = one.analyze(&query).unwrap();
        let analysis = doc.analyze(&query).unwrap();
        let filters: Vec<_> = analysis.temporal_filters().collect();
        let [_, count] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let [_, (f, duration)] = filters.as_slice() else { panic!("{query}: {filters:?}") };
        let StructuredFilterPayload::Temporal(t) = &count.payload else { panic!("{query}: {count:?}") };
        assert_eq!(count.comparison, turbo_query::QueryComparisonOp::Eq, "{query}");
        for (span, t) in [(count.span, t), (f.span, *duration)] {
            assert_eq!(&query[span.range()], surface, "{query}");
            assert_eq!(t.kind, TimeKind::Duration, "{query}");
            assert_eq!(t.duration_ms, Some(hours * 3_600_000), "{query}");
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (None, None), "{query}");
        }
    }
}
