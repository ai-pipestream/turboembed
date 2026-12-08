//! The end of a day alone is its last second, a half-open range of one
//! second (#3323).

use turbo_analysis::{Annotator, Key};
use turbo_analysis_layers::{TimeGrain, Times};
use turbo_grammar::TimeAnnotator;
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

/// The comparison, bounds and duration of the query's one temporal filter.
fn row(query: &str) -> (QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
    (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds, temporal.duration_ms)
}

#[test]
fn end_of_tomorrow_covers_its_final_second() {
    for (query, last_second, next_midnight) in [
        ("end of tomorrow", "2026-07-15T23:59:59", "2026-07-16T00:00"),
        ("end of the day", "2026-07-14T23:59:59", "2026-07-15T00:00"),
        // The last day of a year and a leap day end at the next midnight.
        ("end of dec 31 2026", "2026-12-31T23:59:59", "2027-01-01T00:00"),
        ("the end of feb 29 2028", "2028-02-29T23:59:59", "2028-03-01T00:00"),
    ] {
        assert_eq!(
            row(query),
            (QueryComparisonOp::Range, Some(local(last_second)), Some(local(next_midnight)), Some(1_000)),
            "{query}"
        );
    }
}

#[test]
fn after_the_end_of_a_day_includes_the_next_midnight() {
    for (query, midnight) in [
        ("after the end of the day", "2026-07-15T00:00"),
        ("after end of day", "2026-07-15T00:00"),
        ("after the END of the   day", "2026-07-15T00:00"),
        ("after end of today", "2026-07-15T00:00"),
        ("after the end of tomorrow", "2026-07-16T00:00"),
        ("after the end of dec 31 2026", "2027-01-01T00:00"),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gte, Some(local(midnight)), None, None), "{query}");
    }
    assert_eq!(row("after 3:00pm"), (QueryComparisonOp::Gt, Some(15 * 3600), None, None));
    // The grammar keeps the start of a day as an instant, which `after`
    // leaves out.
    let start = Some(local("2026-07-15T00:00"));
    assert_eq!(row("after the start of tomorrow"), (QueryComparisonOp::Gt, start, None, None));
}

#[test]
fn after_other_periods_and_clock_times_remains_strict() {
    for (query, bound) in [
        ("after the end of the week", "2026-07-20T00:00"),
        ("after the end of this week", "2026-07-20T00:00"),
        ("after the end of the month", "2026-08-01T00:00"),
        ("after the end of july", "2026-08-01T00:00"),
        ("after the end of the year", "2027-01-01T00:00"),
        ("after the end of 2026", "2027-01-01T00:00"),
        ("after tomorrow at 23:59:59", "2026-07-15T23:59:59"),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gt, Some(local(bound)), None, None), "{query}");
    }
}

#[test]
fn incremental_query_analysis_recomputes_cached_day_grain() {
    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    let (mut doc, _) = profile.analyze_document("end of tomorrow").unwrap();
    let key = Key::<Times>::DEFAULT;
    let mut provenance = doc.provenance(key.id()).unwrap().clone();
    provenance.version = "0";

    let times = doc.get_key(&key).unwrap();
    let mut cached = Times::new(times.spans.view());
    for (ix, _) in times.spans.iter() {
        let mut mention = times.get(ix);
        mention.grain = TimeGrain::Day;
        cached.push(mention);
    }
    assert_eq!(cached.grain, [TimeGrain::Day]);
    assert!(doc.remove(key.id()));
    doc.add(&key, cached, provenance).unwrap();

    profile.query_analyzer().analyze_incremental(&mut doc).unwrap();
    assert_eq!(doc.get_key(&key).unwrap().grain, [TimeGrain::Second]);
    assert_eq!(doc.provenance(key.id()).unwrap().version, TimeAnnotator::VERSION);
}
