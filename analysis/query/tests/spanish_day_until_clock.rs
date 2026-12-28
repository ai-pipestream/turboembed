//! A day with an explicit start and an upper clock has both bounds (#4154).

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn check(query: &str, expected: &[(&str, i64, i64)], rest: &str) {
    let date = Date::new(2026, 7, 14).unwrap();
    let one = OnePassQueryAnalyzer::builder().with_reference_date(date).with_default_language("es").build().unwrap();
    let profile =
        QueryAnalysisProfile::builder().with_reference_date(date).with_default_language("es").build().unwrap();
    let plan = one.analyze(query).unwrap();
    let analysis = profile.analyze(query).unwrap();
    assert_eq!(plan.filters.len(), expected.len(), "{query}");
    assert_eq!(analysis.filters.len(), expected.len(), "{query}");
    let mut end = 0;
    for (i, &(surface, start, stop)) in expected.iter().enumerate() {
        let f = &plan.filters[i];
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}") };
        let (pf, pt) = analysis.temporal_filters().nth(i).unwrap();
        let offset = query.find(surface).unwrap();
        assert!(offset >= end, "{query}");
        end = offset + surface.len();
        assert_eq!(f.span.range(), offset..end, "{query}");
        assert_eq!(pf.span.range(), offset..end, "{query}");
        assert_eq!((&*f.surface, &*pf.surface), (surface, surface), "{query}");
        assert_eq!(f.comparison, QueryComparisonOp::Range, "{query}");
        for time in [t, pt] {
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (Some(start), Some(stop)), "{query}");
            assert!(time.start_inclusive && !time.end_inclusive, "{query}");
        }
    }
    assert_eq!(plan.free_text, rest, "{query}");
    assert_eq!(analysis.free_text, rest, "{query}");
}

fn today() -> i64 {
    DateTime::parse("2026-07-14T00:00").unwrap().local_seconds()
}

#[test]
fn desde_hasta_keeps_the_day_start_and_the_moved_clock() {
    for (day, start) in [("hoy", today()), ("mañana", today() + 86400)] {
        for (clock, hour) in [
            ("3 horas después de las 3", 6),
            ("3 horas después de las tres", 6),
            ("3 horas después de las 5", 8),
            ("3 horas antes de las 5", 2),
            ("3 horas después de las 23", 26),
            ("las 6", 6),
            ("las 6 de la tarde", 18),
        ] {
            let text = format!("desde {day} hasta {clock}");
            let want = [(text.as_str(), start, start + hour * 3600)];
            check(&text, &want, "");
            check(&format!("café {text} notas"), &want, "café notas");
        }
    }
}

#[test]
fn de_and_entre_keep_their_separate_day_and_clock() {
    for prefix in ["de hoy a", "entre hoy y"] {
        for clock in ["3 horas después de las 3", "3 horas después de las tres"] {
            check(&format!("{prefix} {clock}"), &[("hoy", today(), today() + 86400), (clock, 21600, 25200)], "");
        }
    }
}

#[test]
fn an_explicit_day_on_the_upper_clock_keeps_its_own_date() {
    let query = "desde hoy hasta las 3 del lunes";
    let date = Date::new(2026, 7, 14).unwrap();
    let plan = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(date)
        .build()
        .unwrap()
        .analyze(query)
        .unwrap();
    let profile = QueryAnalysisProfile::builder()
        .with_default_language("es")
        .with_reference_date(date)
        .build()
        .unwrap()
        .analyze(query)
        .unwrap();
    assert_eq!(plan.filters.len(), 2);
    assert_eq!(profile.filters.len(), 2);
    let monday = DateTime::parse("2026-07-20T03:00").unwrap().local_seconds();
    for (i, (surface, lo, hi)) in
        [("desde hoy", Some(today()), None), ("hasta las 3 del lunes", None, Some(monday))].into_iter().enumerate()
    {
        let f = &plan.filters[i];
        let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}") };
        let (pf, pt) = profile.temporal_filters().nth(i).unwrap();
        assert_eq!((&query[f.span.range()], &query[pf.span.range()]), (surface, surface));
        for time in [t, pt] {
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (lo, hi));
        }
    }
    assert!(plan.free_text.is_empty() && profile.free_text.is_empty());
}
