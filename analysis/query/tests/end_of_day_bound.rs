//! The end of a day alone is its last second, a half-open range of one
//! second (#3323).

use turbo_analysis::{Analyzer, Annotator, Document, Key, Layer, ViewId};
use turbo_analysis_layers::{TimeGrain, TimeKind, Times};
use turbo_grammar::TimeAnnotator;
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, QueryTimeAnnotator, StructuredFilterPayload,
};
use turbo_tokenize::SimpleTokenizer;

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
        ("after the end of the day after tomorrow", "2026-07-17T00:00"),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gte, Some(local(midnight)), None, None), "{query}");
    }
    assert_eq!(row("after 3:00pm"), (QueryComparisonOp::Gt, Some(15 * 3600), None, None));
    // The grammar keeps the start of a day as an instant, which `after`
    // leaves out.
    let start = Some(local("2026-07-15T00:00"));
    assert_eq!(row("after the start of tomorrow"), (QueryComparisonOp::Gt, start, None, None));
}

/// The end of a week, month or year compares the same whether the grammar
/// names it (`this week`) or the word before it does (`the week`). An
/// explicit clock stays strict.
#[test]
fn after_the_end_of_a_period_compares_the_same_in_either_wording() {
    for (by_word, by_grammar, bound) in [
        ("after the end of the week", "after the end of this week", "2026-07-20T00:00"),
        ("after the end of the month", "after the end of july", "2026-08-01T00:00"),
        ("after the end of the year", "after the end of 2026", "2027-01-01T00:00"),
    ] {
        let (comparison, start, end, duration) = row(by_word);
        assert_eq!((start, end, duration), (Some(local(bound)), None, None), "{by_word}");
        assert_eq!(row(by_grammar), (comparison, start, end, duration), "{by_grammar}");
    }
    let clock = Some(local("2026-07-15T23:59:59"));
    assert_eq!(row("after tomorrow at 23:59:59"), (QueryComparisonOp::Gt, clock, None, None));
}

/// Time rows an earlier build stored, with day grain and the version the
/// query wrapper had before it took the grammar's ("0"), are replaced.
/// `Times` has no content digest yet, so `analyze_incremental` runs the
/// step on every pass whatever the version says. The tokenizer here is
/// cacheable, so once `Times` has a digest, the version on these rows is
/// what makes the step run.
#[test]
fn incremental_analysis_replaces_time_rows_an_earlier_build_stored() {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let times_step = QueryTimeAnnotator::english(Some(reference));
    let analyzer = Analyzer::builder().add(SimpleTokenizer::default()).add(times_step).build().unwrap();
    let mut doc = Document::new("end of tomorrow");
    analyzer.analyze_incremental(&mut doc).unwrap();
    let key = Key::<Times>::DEFAULT;
    assert_eq!(doc.content_digest(key.id()), None);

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

    assert!(analyzer.analyze_incremental(&mut doc).unwrap().was_executed(QueryTimeAnnotator::ID));
    assert_eq!(doc.get_key(&key).unwrap().grain, [TimeGrain::Second]);
    assert_eq!(doc.provenance(key.id()).unwrap().version, QueryTimeAnnotator::VERSION);
}

/// `end of friday` and a moved end of that same day are one second, and
/// the query filter's exclusive end is the next midnight. The annotator
/// and the analyzer read the same instant.
#[test]
fn end_of_friday_and_a_moved_end_of_the_day_agree() {
    let last = local("2026-07-17T23:59:59");
    let next_midnight = local("2026-07-18T00:00");
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let annotator = TimeAnnotator::english();
    for query in [
        "end of friday",
        "end of the day on friday",
        "end of 3 days from today",
        "the end of 3 days from today",
        "end of the day 3 days from today",
        "3 days from the end of the day",
        "end of 2 weeks from today",
        "2 weeks from the end of the day",
    ] {
        let times = annotator.find(query, ViewId::SOURCE, Some(reference));
        assert_eq!(times.len(), 1, "{query}");
        let (ix, span) = times.spans.iter().next().unwrap();
        assert_eq!(&query[span.range()], query, "{query}");
        let mention = times.get(ix);
        let expected_last = if query.contains("2 weeks") { local("2026-07-28T23:59:59") } else { last };
        let expected_end = if query.contains("2 weeks") { local("2026-07-29T00:00") } else { next_midnight };
        assert_eq!(
            (mention.kind, mention.grain, mention.start, mention.end),
            (TimeKind::DateTime, TimeGrain::Second, Some(expected_last), None),
            "{query}"
        );
        assert_eq!(
            row(query),
            (QueryComparisonOp::Range, Some(expected_last), Some(expected_end), Some(1_000)),
            "{query}"
        );
    }
}

/// A day moved by months stays one day. An hour moved by hours stays one
/// hour. A named month stays that month. Widening, narrowing, or moving
/// either edge fails.
#[test]
fn moved_spans_keep_the_grain_the_text_names() {
    assert_eq!(
        row("in 3 months"),
        (QueryComparisonOp::Range, Some(local("2026-10-14T00:00")), Some(local("2026-10-15T00:00")), Some(86_400_000)),
    );
    assert_eq!(
        row("3 months ago"),
        (QueryComparisonOp::Range, Some(local("2026-04-14T00:00")), Some(local("2026-04-15T00:00")), Some(86_400_000)),
    );
    assert_eq!(
        row("in 2 weeks"),
        (QueryComparisonOp::Range, Some(local("2026-07-28T00:00")), Some(local("2026-07-29T00:00")), Some(86_400_000)),
    );
    assert_eq!(
        row("2 days from today"),
        (QueryComparisonOp::Range, Some(local("2026-07-16T00:00")), Some(local("2026-07-17T00:00")), Some(86_400_000)),
    );
    assert_eq!(
        row("3 hours from now"),
        (QueryComparisonOp::Range, Some(local("2026-07-14T03:00")), Some(local("2026-07-14T04:00")), Some(3_600_000)),
    );
    assert_eq!(
        row("next month"),
        (
            QueryComparisonOp::Range,
            Some(local("2026-08-01T00:00")),
            Some(local("2026-09-01T00:00")),
            Some(31 * 86_400_000)
        ),
    );
}

/// The filter span is the source surface, including after a multibyte
/// prefix, and the same bytes round-trip through UTF-16 and code points.
#[test]
fn the_filter_span_equals_its_source_surface() {
    let text = "café end of friday";
    let plan = analyzer().analyze(text).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
    assert_eq!(&text[filter.span.range()], filter.surface);
    assert_eq!(&text[filter.value_span.range()], "end of friday");
    let doc = Document::new(text);
    let utf16 = doc.view_span_to_utf16(ViewId::SOURCE, filter.value_span).unwrap();
    assert_eq!(doc.view_span_from_utf16(ViewId::SOURCE, utf16).unwrap(), filter.value_span);
    let points = doc.view_span_to_code_point(ViewId::SOURCE, filter.value_span).unwrap();
    assert_eq!(doc.view_span_from_code_point(ViewId::SOURCE, points).unwrap(), filter.value_span);
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(temporal.grain, TimeGrain::Second);
    assert_eq!(
        (temporal.start_epoch_seconds, temporal.end_epoch_seconds),
        (Some(local("2026-07-17T23:59:59")), Some(local("2026-07-18T00:00")))
    );
}
