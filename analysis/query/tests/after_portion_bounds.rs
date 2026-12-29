//! `after` before a named portion of a period (#3406, #3411). The start of
//! a period is an instant, which `after` leaves out (`gt`). Its middle and
//! its end are periods of their own: `after` is bound at their exclusive
//! end and takes that instant in (`gte`). A word that is not one of those
//! portions does not invent a bound, and a missing portion stays the whole
//! period.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, TimeGrain};

type Row = (QueryComparisonOp, Option<i64>, Option<i64>, TimeGrain);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The comparison and bounds of the query's one temporal filter, read on
/// Tuesday 2026-07-14.
fn row(query: &str) -> Row {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
    assert_eq!(filter.surface, query, "{query}");
    let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.comparison, temporal.start_epoch_seconds, temporal.end_epoch_seconds, temporal.grain)
}

/// The start of a day, week, month or year is the instant the period
/// begins at, in every wording of the portion and of the period.
#[test]
fn after_the_start_of_a_period_is_strict() {
    for (query, start, grain) in [
        ("after the start of tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("after the start of today", "2026-07-14T00:00", TimeGrain::Day),
        ("after the start of the day", "2026-07-14T00:00", TimeGrain::Day),
        ("after the beginning of tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("after early tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("> the start of tomorrow", "2026-07-15T00:00", TimeGrain::Day),
        ("after the start of the week", "2026-07-13T00:00", TimeGrain::Week),
        ("after the start of this week", "2026-07-13T00:00", TimeGrain::Week),
        ("after the beginning of the week", "2026-07-13T00:00", TimeGrain::Week),
        ("after the start of next week", "2026-07-20T00:00", TimeGrain::Week),
        ("after the start of the month", "2026-07-01T00:00", TimeGrain::Month),
        ("after the start of july", "2026-07-01T00:00", TimeGrain::Month),
        ("after early july", "2026-07-01T00:00", TimeGrain::Month),
        ("after the start of next month", "2026-08-01T00:00", TimeGrain::Month),
        ("after the start of the year", "2026-01-01T00:00", TimeGrain::Year),
        ("after the start of 2026", "2026-01-01T00:00", TimeGrain::Year),
        ("after the beginning of 2026", "2026-01-01T00:00", TimeGrain::Year),
        ("> the start of 2026", "2026-01-01T00:00", TimeGrain::Year),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gt, Some(local(start)), None, grain), "{query}");
    }
}

/// The middle of a period is a period: alone it is a range, and `after`
/// it is from the end of that range on.
#[test]
fn after_the_middle_of_a_period_includes_the_end_of_the_middle() {
    for (after, middle, middle_start, middle_end, grain) in [
        (
            "after the middle of tomorrow",
            "the middle of tomorrow",
            "2026-07-15T10:00",
            "2026-07-15T14:00",
            TimeGrain::Day,
        ),
        ("after mid tomorrow", "mid tomorrow", "2026-07-15T10:00", "2026-07-15T14:00", TimeGrain::Day),
        ("after the middle of today", "the middle of today", "2026-07-14T10:00", "2026-07-14T14:00", TimeGrain::Day),
        ("> the middle of tomorrow", "the middle of tomorrow", "2026-07-15T10:00", "2026-07-15T14:00", TimeGrain::Day),
        (
            "after the middle of the week",
            "the middle of the week",
            "2026-07-14T00:00",
            "2026-07-17T00:00",
            TimeGrain::Week,
        ),
        (
            "after the middle of this week",
            "the middle of this week",
            "2026-07-14T00:00",
            "2026-07-17T00:00",
            TimeGrain::Week,
        ),
        (
            "after the middle of the month",
            "the middle of the month",
            "2026-07-10T00:00",
            "2026-07-21T00:00",
            TimeGrain::Month,
        ),
        ("after the middle of july", "the middle of july", "2026-07-10T00:00", "2026-07-21T00:00", TimeGrain::Month),
        ("after mid july", "mid july", "2026-07-10T00:00", "2026-07-21T00:00", TimeGrain::Month),
        (
            "after the middle of the year",
            "the middle of the year",
            "2026-05-01T00:00",
            "2026-09-01T00:00",
            TimeGrain::Year,
        ),
        ("after the middle of 2026", "the middle of 2026", "2026-05-01T00:00", "2026-09-01T00:00", TimeGrain::Year),
        ("after mid 2026", "mid 2026", "2026-05-01T00:00", "2026-09-01T00:00", TimeGrain::Year),
    ] {
        let end = Some(local(middle_end));
        assert_eq!(row(middle), (QueryComparisonOp::Range, Some(local(middle_start)), end, grain), "{middle}");
        assert_eq!(row(after), (QueryComparisonOp::Gte, end, None, grain), "{after}");
    }
}

/// The end of a week, month or year is `gte` at the next period's first
/// instant, whether the grammar names the period (`this week`, `july`,
/// `2026`) or the article does (`the week`). #3325 pinned `gt` here and
/// #3315 made it `gte`; the pair test in `end_of_day_bound.rs` holds the
/// two wordings together without naming the comparison.
#[test]
fn after_the_end_of_a_week_month_or_year_includes_the_next_period() {
    for (query, next, grain) in [
        ("after the end of the week", "2026-07-20T00:00", TimeGrain::Week),
        ("after the end of this week", "2026-07-20T00:00", TimeGrain::Week),
        ("after end of week", "2026-07-20T00:00", TimeGrain::Week),
        ("after the end of next week", "2026-07-27T00:00", TimeGrain::Week),
        ("after the end of the month", "2026-08-01T00:00", TimeGrain::Month),
        ("after the end of july", "2026-08-01T00:00", TimeGrain::Month),
        ("after late july", "2026-08-01T00:00", TimeGrain::Month),
        ("after the end of last month", "2026-07-01T00:00", TimeGrain::Month),
        ("after the end of the year", "2027-01-01T00:00", TimeGrain::Year),
        ("after the end of 2026", "2027-01-01T00:00", TimeGrain::Year),
        ("after end of year", "2027-01-01T00:00", TimeGrain::Year),
        ("after the end of next year", "2028-01-01T00:00", TimeGrain::Year),
    ] {
        assert_eq!(row(query), (QueryComparisonOp::Gte, Some(local(next)), None, grain), "{query}");
    }
}

struct Harness {
    one: OnePassQueryAnalyzer,
    profile: turbo_query::QueryAnalysisProfile,
    docs: turbo_analysis::Analyzer,
}

fn harness() -> Harness {
    use turbo_analysis::Analyzer;
    use turbo_query::{QueryAnalysisProfile, QueryTimeAnnotator};
    use turbo_tokenize::SimpleTokenizer;

    let day = Date::new(2026, 7, 14).unwrap();
    Harness {
        one: OnePassQueryAnalyzer::builder().with_reference_date(day).build().unwrap(),
        profile: QueryAnalysisProfile::with_reference_date(day),
        docs: Analyzer::builder()
            .add(SimpleTokenizer::default())
            .add(QueryTimeAnnotator::english(Some(DateTime::midnight(day))))
            .build()
            .unwrap(),
    }
}

/// AnalyzeQuery, the query profile, and the document time row name the
/// same portion, grain and instant. The filter span is that phrase on
/// `ViewId::SOURCE`, including when the phrase sits inside a sentence.
fn assert_after(
    h: &Harness,
    text: &str,
    phrase: &str,
    cmp: QueryComparisonOp,
    start: &str,
    grain: TimeGrain,
    portion: turbo_analysis_layers::Portion,
) {
    use turbo_analysis::{Document, Key, ViewId};
    use turbo_analysis_layers::{Relation, Times};

    let bound = Some(local(start));
    let plan = h.one.analyze(text).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
    assert_eq!(&text[filter.span.range()], filter.surface, "{text}");
    assert_eq!(filter.surface, phrase, "{text}");
    assert_eq!(filter.comparison, cmp, "{text}");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}: {filter:?}") };
    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds, t.grain), (bound, None, grain), "{text}");
    assert_eq!((t.modifier.relation, t.modifier.portion), (Relation::After, portion), "{text}");

    let analysis = h.profile.analyze(text).unwrap();
    let got: Vec<_> = analysis.temporal_filters().collect();
    let [(pf, pt)] = got.as_slice() else { panic!("{text}: {got:?}") };
    assert_eq!(&text[pf.span.range()], pf.surface, "{text}");
    assert_eq!(pf.surface, phrase, "{text}");
    assert_eq!((pt.start_epoch_seconds, pt.end_epoch_seconds, pt.grain), (bound, None, grain), "{text}");
    assert_eq!((pt.modifier.relation, pt.modifier.portion), (Relation::After, portion), "{text}");

    let mut doc = Document::new(text);
    h.docs.analyze_incremental(&mut doc).unwrap();
    let times = doc.get_key(&Key::<Times>::DEFAULT).unwrap();
    assert_eq!(times.spans.view(), ViewId::SOURCE, "{text}");
    let mentions: Vec<_> = times
        .spans
        .iter()
        .map(|(ix, span)| {
            let m = times.get(ix);
            (&text[span.range()], m.grain, m.modifier.relation, m.modifier.portion, m.start, m.end)
        })
        .collect();
    assert_eq!(mentions, vec![(phrase, grain, Relation::After, portion, bound, None)], "{text}");
}

/// The start, middle and end of a day, a week and a month. The bound is
/// the instant strictly after that portion: `gt` the start, and `gte` the
/// exclusive end of the middle or the end. It is not the following period.
#[test]
fn a_portion_in_a_document_matches_analyze_query() {
    use turbo_analysis_layers::Portion::{End, Mid, Start};

    let h = harness();
    let rows = [
        ("after the start of tomorrow", QueryComparisonOp::Gt, "2026-07-15T00:00", TimeGrain::Day, Start),
        ("after the start of the week", QueryComparisonOp::Gt, "2026-07-13T00:00", TimeGrain::Week, Start),
        ("after the start of the month", QueryComparisonOp::Gt, "2026-07-01T00:00", TimeGrain::Month, Start),
        ("after the middle of tomorrow", QueryComparisonOp::Gte, "2026-07-15T14:00", TimeGrain::Day, Mid),
        ("after the middle of the week", QueryComparisonOp::Gte, "2026-07-17T00:00", TimeGrain::Week, Mid),
        ("after the middle of the month", QueryComparisonOp::Gte, "2026-07-21T00:00", TimeGrain::Month, Mid),
        ("after the end of tomorrow", QueryComparisonOp::Gte, "2026-07-16T00:00", TimeGrain::Day, End),
        ("after the end of the day", QueryComparisonOp::Gte, "2026-07-15T00:00", TimeGrain::Day, End),
        ("after the end of the week", QueryComparisonOp::Gte, "2026-07-20T00:00", TimeGrain::Week, End),
        ("after the end of the month", QueryComparisonOp::Gte, "2026-08-01T00:00", TimeGrain::Month, End),
    ];
    for (phrase, cmp, start, grain, portion) in rows {
        assert_after(&h, phrase, phrase, cmp, start, grain, portion);
        let text = format!("notes {phrase} please");
        assert_after(&h, &text, phrase, cmp, start, grain, portion);
    }
}

/// The upper-bound mirror of `after` at a portion (#3759). The start of a
/// period is the instant it begins at: `until`, `before` and `<` end
/// before it (`lt`), and an inclusive `<=` or `as late as` ends at it and
/// takes it in (`lte`), as `after` leaves it out (`gt`). The middle and
/// the end of a period are stretches: `<=` keeps their exclusive end, so
/// `<= mid july` ends where `> mid july` starts.
#[test]
fn lte_before_the_start_takes_the_start_in() {
    use QueryComparisonOp::{Lt, Lte};
    use turbo_analysis_layers::Modifier;
    use turbo_analysis_layers::Portion::{End, Mid, Start};
    use turbo_analysis_layers::Relation::{Before, Until};

    let h = harness();
    let rows = [
        (
            "until the start of tomorrow",
            Lt,
            "2026-07-15T00:00",
            TimeGrain::Day,
            Modifier { relation: Before, portion: Start },
        ),
        (
            "before the start of tomorrow",
            Lt,
            "2026-07-15T00:00",
            TimeGrain::Day,
            Modifier { relation: Before, portion: Start },
        ),
        (
            "< the start of tomorrow",
            Lt,
            "2026-07-15T00:00",
            TimeGrain::Day,
            Modifier { relation: Before, portion: Start },
        ),
        (
            "<= the start of tomorrow",
            Lte,
            "2026-07-15T00:00",
            TimeGrain::Day,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "\u{2264} the start of tomorrow",
            Lte,
            "2026-07-15T00:00",
            TimeGrain::Day,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "until the start of the week",
            Lt,
            "2026-07-13T00:00",
            TimeGrain::Week,
            Modifier { relation: Before, portion: Start },
        ),
        (
            "<= the start of the week",
            Lte,
            "2026-07-13T00:00",
            TimeGrain::Week,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "until the start of july",
            Lt,
            "2026-07-01T00:00",
            TimeGrain::Month,
            Modifier { relation: Before, portion: Start },
        ),
        (
            "<= the start of july",
            Lte,
            "2026-07-01T00:00",
            TimeGrain::Month,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "until the start of 2026",
            Lt,
            "2026-01-01T00:00",
            TimeGrain::Year,
            Modifier { relation: Before, portion: Start },
        ),
        (
            "<= the start of 2026",
            Lte,
            "2026-01-01T00:00",
            TimeGrain::Year,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "<= the beginning of 2026",
            Lte,
            "2026-01-01T00:00",
            TimeGrain::Year,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "until the middle of tomorrow",
            Lt,
            "2026-07-15T10:00",
            TimeGrain::Day,
            Modifier { relation: Before, portion: Mid },
        ),
        (
            "<= the middle of tomorrow",
            Lt,
            "2026-07-15T14:00",
            TimeGrain::Day,
            Modifier { relation: Until, portion: Mid },
        ),
        ("<= mid july", Lt, "2026-07-21T00:00", TimeGrain::Month, Modifier { relation: Until, portion: Mid }),
        ("as late as mid july", Lt, "2026-07-21T00:00", TimeGrain::Month, Modifier { relation: Until, portion: Mid }),
        ("<= early july", Lte, "2026-07-01T00:00", TimeGrain::Month, Modifier { relation: Until, portion: Start }),
        (
            "as late as early july",
            Lte,
            "2026-07-01T00:00",
            TimeGrain::Month,
            Modifier { relation: Until, portion: Start },
        ),
        (
            "until the end of july",
            Lt,
            "2026-08-01T00:00",
            TimeGrain::Month,
            Modifier { relation: Before, portion: End },
        ),
        ("<= the end of july", Lt, "2026-08-01T00:00", TimeGrain::Month, Modifier { relation: Until, portion: End }),
    ];
    for (phrase, cmp, end, grain, modifier) in rows {
        assert_upper(&h, phrase, phrase, cmp, end, grain, modifier);
        let text = format!("notes {phrase} please");
        assert_upper(&h, &text, phrase, cmp, end, grain, modifier);
    }
}

/// The comparison, bounds, relation and portion of the query's one
/// temporal filter, on both public query APIs and the document time row.
fn assert_upper(
    h: &Harness,
    text: &str,
    phrase: &str,
    cmp: QueryComparisonOp,
    end: &str,
    grain: TimeGrain,
    modifier: turbo_analysis_layers::Modifier,
) {
    use turbo_analysis::{Document, Key, ViewId};
    use turbo_analysis_layers::Times;

    let bound = Some(local(end));
    let plan = h.one.analyze(text).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
    assert_eq!(&text[filter.span.range()], filter.surface, "{text}");
    assert_eq!(filter.surface, phrase, "{text}");
    assert_eq!(filter.comparison, cmp, "{text}");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}: {filter:?}") };
    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds, t.grain), (None, bound, grain), "{text}");
    assert_eq!(t.end_inclusive, cmp == QueryComparisonOp::Lte, "{text}");
    assert_eq!(t.modifier, modifier, "{text}");

    let analysis = h.profile.analyze(text).unwrap();
    let got: Vec<_> = analysis.temporal_filters().collect();
    let [(pf, pt)] = got.as_slice() else { panic!("{text}: {got:?}") };
    assert_eq!(&text[pf.span.range()], pf.surface, "{text}");
    assert_eq!(pf.surface, phrase, "{text}");
    assert_eq!((pt.start_epoch_seconds, pt.end_epoch_seconds, pt.grain), (None, bound, grain), "{text}");
    assert_eq!(pt.end_inclusive, cmp == QueryComparisonOp::Lte, "{text}");
    assert_eq!(pt.modifier, modifier, "{text}");

    let mut doc = Document::new(text);
    h.docs.analyze_incremental(&mut doc).unwrap();
    let times = doc.get_key(&Key::<Times>::DEFAULT).unwrap();
    assert_eq!(times.spans.view(), ViewId::SOURCE, "{text}");
    let mentions: Vec<_> = times
        .spans
        .iter()
        .map(|(ix, span)| {
            let m = times.get(ix);
            (&text[span.range()], m.grain, m.modifier, m.start, m.end)
        })
        .collect();
    assert_eq!(mentions, vec![(phrase, grain, modifier, None, bound)], "{text}");
}

/// `top`, `front`, `half` and `portion` are not time portions. Neither is
/// `start`, `middle` or `end` in front of a word that is not a period.
#[test]
fn a_portion_word_that_is_not_a_time_does_not_invent_a_bound() {
    use turbo_analysis::{Document, Key, ViewId};
    use turbo_analysis_layers::{Portion, Relation, Times};

    let h = harness();
    for text in [
        "after the start of the meeting",
        "after the end of the report",
        "after the middle of the road",
        "after early retirement",
        "after the late show",
    ] {
        let plan = h.one.analyze(text).unwrap();
        assert!(plan.filters.is_empty(), "{text}: {:?}", plan.filters);
        assert!(h.profile.analyze(text).unwrap().temporal_filters().next().is_none(), "{text}");
        let mut doc = Document::new(text);
        h.docs.analyze_incremental(&mut doc).unwrap();
        let times = doc.get_key(&Key::<Times>::DEFAULT);
        assert!(times.is_none_or(|t| t.spans.is_empty()), "{text}");
    }
    for (text, surface, start, end, grain) in [
        ("after the top of tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00", TimeGrain::Day),
        ("after the front of the week", "the week", "2026-07-13T00:00", "2026-07-20T00:00", TimeGrain::Week),
        ("after the half of july", "july", "2026-07-01T00:00", "2026-08-01T00:00", TimeGrain::Month),
        ("after the portion of the day", "the day", "2026-07-14T00:00", "2026-07-15T00:00", TimeGrain::Day),
    ] {
        let plan = h.one.analyze(text).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        assert_eq!(&text[filter.span.range()], filter.surface, "{text}");
        assert_eq!(filter.surface, surface, "{text}");
        assert_eq!(filter.comparison, QueryComparisonOp::Range, "{text}");
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}: {filter:?}") };
        assert_eq!(
            (t.start_epoch_seconds, t.end_epoch_seconds, t.grain),
            (Some(local(start)), Some(local(end)), grain),
            "{text}"
        );
        assert_eq!((t.modifier.relation, t.modifier.portion), (Relation::None, Portion::Whole), "{text}");

        let analysis = h.profile.analyze(text).unwrap();
        let got: Vec<_> = analysis.temporal_filters().collect();
        let [(pf, pt)] = got.as_slice() else { panic!("{text}: {got:?}") };
        assert_eq!(&text[pf.span.range()], surface, "{text}");
        assert_eq!(
            (pt.start_epoch_seconds, pt.end_epoch_seconds, pt.grain),
            (t.start_epoch_seconds, t.end_epoch_seconds, t.grain),
            "{text}"
        );
        assert_eq!((pt.modifier.relation, pt.modifier.portion), (Relation::None, Portion::Whole), "{text}");

        let mut doc = Document::new(text);
        h.docs.analyze_incremental(&mut doc).unwrap();
        let times = doc.get_key(&Key::<Times>::DEFAULT).unwrap();
        assert_eq!(times.spans.view(), ViewId::SOURCE, "{text}");
        let found: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| {
                let m = times.get(ix);
                (&text[span.range()], m.modifier.relation, m.modifier.portion, m.grain, m.start)
            })
            .collect();
        assert_eq!(found, vec![(surface, Relation::None, Portion::Whole, grain, Some(local(start)))], "{text}");
    }
}

/// A missing portion is the whole period. `after the of the week` is the
/// week, not `after the end of the week`. `after tomorrow` keeps portion
/// `Whole`: the document row stays on that day's midnight, while `after
/// the end of tomorrow` is the next midnight.
#[test]
fn a_missing_portion_is_not_the_end() {
    use turbo_analysis::{Document, Key, ViewId};
    use turbo_analysis_layers::{Portion, Relation, Times};

    let h = harness();
    for (text, surface, start, end, grain) in [
        ("after the of the week", "the week", "2026-07-13T00:00", "2026-07-20T00:00", TimeGrain::Week),
        ("after of tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00", TimeGrain::Day),
    ] {
        let plan = h.one.analyze(text).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        assert_eq!(&text[filter.span.range()], surface, "{text}");
        assert_eq!(filter.comparison, QueryComparisonOp::Range, "{text}");
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{text}: {filter:?}") };
        assert_eq!((t.modifier.relation, t.modifier.portion), (Relation::None, Portion::Whole), "{text}");
        assert_eq!(
            (t.start_epoch_seconds, t.end_epoch_seconds, t.grain),
            (Some(local(start)), Some(local(end)), grain),
            "{text}"
        );
        let analysis = h.profile.analyze(text).unwrap();
        let got: Vec<_> = analysis.temporal_filters().collect();
        let [(_, pt)] = got.as_slice() else { panic!("{text}: {got:?}") };
        assert_eq!(
            (pt.modifier.portion, pt.start_epoch_seconds, pt.grain),
            (Portion::Whole, t.start_epoch_seconds, grain),
            "{text}"
        );
    }

    assert_after(
        &h,
        "after this week",
        "after this week",
        QueryComparisonOp::Gte,
        "2026-07-20T00:00",
        TimeGrain::Week,
        Portion::Whole,
    );
    assert_after(
        &h,
        "after the week",
        "after the week",
        QueryComparisonOp::Gte,
        "2026-07-20T00:00",
        TimeGrain::Week,
        Portion::Whole,
    );

    let plan = h.one.analyze("after tomorrow").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(&plan.query[filter.span.range()], "after tomorrow");
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.comparison, QueryComparisonOp::Gte);
    assert_eq!((t.modifier.relation, t.modifier.portion, t.grain), (Relation::After, Portion::Whole, TimeGrain::Day));
    assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (Some(local("2026-07-16T00:00")), None));
    let analysis = h.profile.analyze("after tomorrow").unwrap();
    let got: Vec<_> = analysis.temporal_filters().collect();
    let [(_, pt)] = got.as_slice() else { panic!("{got:?}") };
    assert_eq!((pt.modifier.portion, pt.start_epoch_seconds), (Portion::Whole, t.start_epoch_seconds));

    let src = "after tomorrow";
    let mut doc = Document::new(src);
    h.docs.analyze_incremental(&mut doc).unwrap();
    let times = doc.get_key(&Key::<Times>::DEFAULT).unwrap();
    assert_eq!(times.spans.view(), ViewId::SOURCE);
    let found: Vec<_> = times
        .spans
        .iter()
        .map(|(ix, span)| {
            let m = times.get(ix);
            (&src[span.range()], m.modifier.relation, m.modifier.portion, m.start, m.end)
        })
        .collect();
    assert_eq!(found, vec![(src, Relation::After, Portion::Whole, Some(local("2026-07-15T00:00")), None)]);
}
