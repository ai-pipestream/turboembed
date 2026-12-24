//! A direction word in front of `around`, `rond` or `omstreeks` bounds
//! the point it leads (#3810): the filter takes the whole phrase and
//! compares in that direction, as `before around` and `na rond` do.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each temporal filter of `query`, read on Tuesday 2026-07-14: surface,
/// comparison, start and end.
fn filters(language: &str, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .map(|filter| {
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

/// Each mention the document grammar reads: surface and relation.
fn mentions(annotator: &TimeAnnotator, text: &str) -> Vec<(String, Relation)> {
    let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    times.spans.iter().map(|(i, s)| (text[s.range()].to_owned(), times.get(i).modifier.relation)).collect()
}

const FOUR_PM: i64 = 16 * 3_600;
const ELEVEN: i64 = 11 * 3_600;

#[test]
fn english_direction_words_bound_an_approximate_point() {
    use QueryComparisonOp::{Gte, Lt};
    for (query, op, start, end) in [
        ("since around 4pm", Gte, Some(FOUR_PM), None),
        ("from around 4pm", Gte, Some(FOUR_PM), None),
        ("until around 4pm", Lt, None, Some(FOUR_PM)),
        ("till around 4pm", Lt, None, Some(FOUR_PM)),
        ("by around 4pm", Lt, None, Some(FOUR_PM)),
        ("since around July 20", Gte, Some(local("2026-07-20T00:00")), None),
        ("until around 4pm tomorrow", Lt, None, Some(local("2026-07-15T16:00"))),
    ] {
        assert_eq!(filters("en", query), [(query.to_owned(), op, start, end)], "{query}");
    }
    // The direction word leaves the free text.
    let rows = filters("en", "invoices since around July 20");
    assert_eq!(rows, [("since around July 20".to_owned(), Gte, Some(local("2026-07-20T00:00")), None)]);
}

#[test]
fn dutch_direction_words_bound_an_approximate_point() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    for (query, op, start, end) in [
        ("sinds rond 11 uur", Gte, Some(ELEVEN), None),
        ("vanaf rond 11 uur", Gte, Some(ELEVEN), None),
        ("tot rond 11 uur", Lt, None, Some(ELEVEN)),
        ("uiterlijk rond 11 uur", Lt, None, Some(ELEVEN)),
        ("sinds omstreeks 11 uur", Gte, Some(ELEVEN), None),
        ("vanaf omstreeks 11 uur", Gte, Some(ELEVEN), None),
        ("tot omstreeks 11 uur", Lt, None, Some(ELEVEN)),
        ("uiterlijk omstreeks 11 uur", Lt, None, Some(ELEVEN)),
        ("na omstreeks 11 uur", Gt, Some(ELEVEN), None),
        ("voor omstreeks 11 uur", Lt, None, Some(ELEVEN)),
    ] {
        assert_eq!(filters("nl", query), [(query.to_owned(), op, start, end)], "{query}");
    }
}

#[test]
fn a_range_keeps_its_two_ends() {
    let range = QueryComparisonOp::Range;
    assert_eq!(
        filters("en", "from around 4pm to 6pm"),
        [("4pm to 6pm".to_owned(), range, Some(FOUR_PM), Some(18 * 3_600))]
    );
    let (start, end) = (local("2026-07-20T00:00"), local("2026-07-26T00:00"));
    assert_eq!(
        filters("en", "from around July 20 to July 25"),
        [("July 20 to July 25".to_owned(), range, Some(start), Some(end))]
    );
}

#[test]
fn a_range_after_any_direction_word_keeps_its_two_ends() {
    let range = QueryComparisonOp::Range;
    let (july_20, july_26) = (local("2026-07-20T00:00"), local("2026-07-26T00:00"));
    for (query, surface, start, end) in [
        ("since around 4pm to 6pm", "4pm to 6pm", FOUR_PM, 18 * 3_600),
        ("until around 4pm to 6pm", "4pm to 6pm", FOUR_PM, 18 * 3_600),
        ("till around 4pm to 6pm", "4pm to 6pm", FOUR_PM, 18 * 3_600),
        ("by around 4pm to 6pm", "4pm to 6pm", FOUR_PM, 18 * 3_600),
        ("since around 4pm until 6pm", "4pm until 6pm", FOUR_PM, 18 * 3_600),
        ("since around july 20 to july 25", "july 20 to july 25", july_20, july_26),
        ("until around july 20 to july 25", "july 20 to july 25", july_20, july_26),
        ("since around monday to friday", "monday to friday", local("2026-07-13T00:00"), local("2026-07-18T00:00")),
        ("since around July 1 to July 5", "July 1 to July 5", local("2026-07-01T00:00"), local("2026-07-06T00:00")),
    ] {
        assert_eq!(filters("en", query), [(surface.to_owned(), range, Some(start), Some(end))], "{query}");
        let found = mentions(&TimeAnnotator::english(), query);
        assert_eq!(found, [(surface.to_owned(), Relation::None)], "{query}");
    }
    let (july_1, july_6) = (Some(local("2026-07-01T00:00")), Some(local("2026-07-06T00:00")));
    let week = (Some(local("2026-07-13T00:00")), Some(local("2026-07-18T00:00")));
    let years = (Some(local("2010-01-01T00:00")), Some(local("2017-01-01T00:00")));
    for (query, start, end) in [
        ("vanaf omstreeks 1 juli tot 5 juli", july_1, july_6),
        ("sinds omstreeks 1 juli tot 5 juli", july_1, july_6),
        ("vanaf omstreeks maandag tot vrijdag", week.0, week.1),
        ("vanaf omstreeks 2010 tot 2016", years.0, years.1),
        ("sinds omstreeks 2010 tot 2016", years.0, years.1),
        ("vanaf rond 2010 tot 2016", years.0, years.1),
    ] {
        // The loose start is part of the one range.
        let surface = query;
        assert_eq!(filters("nl", query), [(surface.to_owned(), range, start, end)], "{query}");
    }
    for (query, surface) in
        [("sinds rond 11 uur tot 13 uur", "11 uur tot 13 uur"), ("tot rond 11 uur tot 13 uur", "11 uur tot 13 uur")]
    {
        let rows = filters("nl", query);
        assert_eq!(rows.len(), 1, "{query}: {rows:?}");
        assert!(rows[0].0.ends_with(surface) && rows[0].1 == range, "{query}: {rows:?}");
        assert_eq!((rows[0].2, rows[0].3), (Some(ELEVEN), Some(13 * 3_600)), "{query}");
    }
}

#[test]
fn documents_read_the_bound_but_not_a_source() {
    assert_eq!(
        mentions(&TimeAnnotator::english(), "open since around 4pm"),
        [("since around 4pm".to_owned(), Relation::Since)]
    );
    assert_eq!(
        mentions(&TimeAnnotator::english(), "closed until around 4pm"),
        [("until around 4pm".to_owned(), Relation::Before)]
    );
    assert_eq!(
        mentions(&TimeAnnotator::dutch(), "open sinds rond 11 uur"),
        [("sinds rond 11 uur".to_owned(), Relation::Since)]
    );
    // `from` and `vanaf` name a source as often as a start, so a
    // document keeps the approximate point alone.
    let approx = Relation::Approx;
    assert_eq!(mentions(&TimeAnnotator::english(), "photos from around 2018"), [("around 2018".to_owned(), approx)]);
    assert_eq!(mentions(&TimeAnnotator::dutch(), "misselijk vanaf rond 13.00"), [("rond 13.00".to_owned(), approx)]);
}
