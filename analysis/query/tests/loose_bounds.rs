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
fn an_opposing_later_tail_takes_precedence_over_a_loose_upper_bound() {
    use QueryComparisonOp::{Gte, Range};
    let year_start = Some(local("2010-01-01T00:00"));
    let year_end = Some(local("2011-01-01T00:00"));
    for query in ["until around 2010 or later", "by around 2010 or later"] {
        assert_eq!(filters("en", query), [("2010 or later".to_owned(), Gte, year_start, None)], "{query}");
    }
    assert_eq!(
        filters("en", "until around july 20 or later"),
        [("july 20 or later".to_owned(), Gte, Some(local("2026-07-20T00:00")), None)]
    );
    for query in ["tot omstreeks 2010 of later", "voor omstreeks 2010 of later"] {
        assert_eq!(filters("nl", query), [("omstreeks 2010".to_owned(), Range, year_start, year_end)], "{query}");
    }
    assert_eq!(
        filters("nl", "tot omstreeks 20 juli of later"),
        [("omstreeks 20 juli".to_owned(), Range, Some(local("2026-07-20T00:00")), Some(local("2026-07-21T00:00")))]
    );
}

/// The first words of a longer point are no bound by themselves: `de 20`
/// in `de 20 juli of later`, `20 juli` in `20 juli 2026 of later`.
#[test]
fn a_later_tail_is_seen_past_the_rest_of_the_point() {
    use QueryComparisonOp::{Gte, Range};
    let day = (Some(local("2026-07-20T00:00")), Some(local("2026-07-21T00:00")));
    for (query, surface) in [
        ("uiterlijk rond de 20 juli of later", "de 20 juli of later"),
        ("uiterlijk rond de 20e juli of later", "de 20e juli of later"),
        ("uiterlijk rond de 20 juli 2026 of later", "de 20 juli 2026 of later"),
        ("tot rond de 20 juli of later", "de 20 juli of later"),
    ] {
        assert_eq!(filters("nl", query), [(surface.to_owned(), Gte, day.0, None)], "{query}");
    }
    // `omstreeks` and its point stay the approximate day, month or season,
    // as in `voor omstreeks 2010 of later`.
    let july = (Some(local("2026-07-01T00:00")), Some(local("2026-08-01T00:00")));
    let spring = (Some(local("2016-03-01T00:00")), Some(local("2016-06-01T00:00")));
    for (query, surface, (start, end)) in [
        ("uiterlijk omstreeks de 20 juli of later", "omstreeks de 20 juli", day),
        ("voor omstreeks de 20 juli of later", "omstreeks de 20 juli", day),
        ("voor omstreeks 20 juli 2026 of later", "omstreeks 20 juli 2026", day),
        ("voor omstreeks de 20 juli 2026 of later", "omstreeks de 20 juli 2026", day),
        ("uiterlijk omstreeks maandag 20 juli of later", "omstreeks maandag 20 juli", day),
        ("voor omstreeks juli 2026 of later", "omstreeks juli 2026", july),
        ("voor omstreeks lente 2016 of later", "omstreeks lente 2016", spring),
    ] {
        assert_eq!(filters("nl", query), [(surface.to_owned(), Range, start, end)], "{query}");
    }
    // A document reads no upper bound in them either.
    for text in ["uiterlijk rond de 20 juli of later", "voor omstreeks 20 juli 2026 of later"] {
        let read = mentions(&TimeAnnotator::dutch(), text);
        assert!(read.iter().all(|(_, relation)| *relation != Relation::Before), "{text}: {read:?}");
    }
}

/// A bound takes the whole point or none of it: where a tail takes the
/// point away, `4:30` is no bound without its `pm`, nor `20 juli om 16`
/// without its `uur`.
#[test]
fn a_loose_bound_takes_the_whole_point_or_none() {
    #[rustfmt::skip]
    let rows: &[(&str, &str, &[&str])] = &[
        ("en", "until around 4:30 pm until Friday", &["around 4:30 pm", "until Friday"]),
        ("en", "since around 4:30 pm to July 25", &["around 4:30 pm", "July 25"]),
        ("en", "by around 4:30 pm to 2020", &["around 4:30 pm", "2020"]),
        ("en", "until around 4:30 pm or later", &["4:30 pm or later"]),
        ("en", "before around spring 2016 to 2020", &["spring 2016 to 2020"]),
        // The newest reading of `4pm` alone has no longer sibling; the clock with its day has.
        ("en", "until around 4pm tomorrow until Friday", &["around 4pm", "tomorrow until Friday"]),
        // `July 20` stops at the hour of a clock, so it is no longer point and takes no bound from `July`.
        ("en", "before around July 20:30", &["before around July", "20:30"]),
        ("en", "since around July 20:30", &["since around July", "20:30"]),
        // Minutes are glued to their hour, after a full stop too. A space or a word is no minute.
        ("en", "before around July 20.30", &["before around July"]),
        ("nl", "voor rond juli 20.30", &["voor rond juli", "20.30"]),
        ("en", "before around July 20: 30 photos", &["before around July 20"]),
        ("en", "before around July 20 :30", &["before around July 20"]),
        ("en", "before around July 20:x", &["before around July 20"]),
        // An hour has one or two digits: a year, a month name or `5pm` before the sign is none.
        ("en", "before around 20 July 2026:30", &["before around 20 July 2026"]),
        ("en", "since around spring 2016:30", &["since around spring 2016"]),
        ("en", "until around tomorrow 5pm:30", &["until around tomorrow 5pm"]),
        ("nl", "sinds rond de 20 juli:00", &["sinds rond de 20 juli"]),
        ("en", "since around July.5", &["since around July"]),
        ("en", "before around 2010-07-20:30", &["before around 2010-07-20"]),
        ("nl", "voor rond 20-7:30", &["voor rond 20-7"]),
        // Minutes are a number: a second stop or a bracket after the sign is none.
        ("en", "before around July 20...", &["before around July 20"]),
        ("en", "before around July 20:)", &["before around July 20"]),
        // A full stop stands between hour and minutes too, where the digits are a chain.
        ("nl", "sinds rond de 16.00.00", &[]),
        ("en", "since around the 16.00.00", &[]),
        ("nl", "vanaf omstreeks 20 juli om 16 uur tot 25 juli", &["omstreeks 20 juli om 16 uur", "tot 25 juli"]),
        ("nl", "tot omstreeks 20 juli om 16 uur of later", &["omstreeks 20 juli om 16 uur"]),
        ("nl", "uiterlijk omstreeks vrijdag 20 juli tot 25 juli", &["vrijdag 20 juli tot 25 juli"]),
        ("nl", "voor omstreeks de 20 juli tot 2020", &["omstreeks de 20 juli", "tot 2020"]),
        ("nl", "voor omstreeks kerst 2025 of later", &["omstreeks kerst 2025"]),
        // With no such tail the bound holds the whole point.
        ("en", "until around 4:30 pm on foot", &["until around 4:30 pm"]),
        ("nl", "vanaf omstreeks 20 juli om 16 uur open", &["vanaf omstreeks 20 juli om 16 uur"]),
        ("nl", "voor omstreeks de 20 juli klaar", &["voor omstreeks de 20 juli"]),
    ];
    for (language, query, want) in rows {
        let read: Vec<_> = filters(language, query).into_iter().map(|(text, ..)| text).collect();
        assert_eq!(read, *want, "{query}");
    }
    for (annotator, text) in [
        (TimeAnnotator::english(), "until around 4:30 pm until Friday"),
        (TimeAnnotator::dutch(), "tot omstreeks 20 juli om 16 uur tot 25 juli"),
    ] {
        let read = mentions(&annotator, text);
        assert!(!read.iter().any(|(surface, _)| surface.ends_with("4:30") || surface.ends_with("16")), "{read:?}");
    }
}

#[test]
fn dutch_before_and_after_give_way_to_a_range() {
    for query in [
        "na omstreeks maandag tot vrijdag",
        "voor omstreeks maandag tot vrijdag",
        "na omstreeks maandag t/m vrijdag",
        "tot omstreeks maandag t/m vrijdag",
        "uiterlijk omstreeks maandag t/m vrijdag",
    ] {
        let want = [(
            query[query.find("maandag").unwrap()..].to_owned(),
            QueryComparisonOp::Range,
            Some(local("2026-07-13T00:00")),
            Some(local("2026-07-18T00:00")),
        )];
        assert_eq!(filters("nl", query), want, "{query}");
    }
    // `rond` keeps its bound before a `tot` or an `of later` that makes no
    // range with it, as `na 17 uur tot sluiting` does.
    for (query, surface, op) in [
        ("na rond 17 uur tot sluiting", "na rond 17 uur", QueryComparisonOp::Gt),
        ("voor rond 17 uur tot sluiting", "voor rond 17 uur", QueryComparisonOp::Lt),
        ("na rond 2010 tot de zomer", "na rond 2010", QueryComparisonOp::Gte),
        ("voor rond 2010 of later", "voor rond 2010", QueryComparisonOp::Lt),
    ] {
        let read: Vec<_> = filters("nl", query).into_iter().map(|(text, op, ..)| (text, op)).collect();
        assert_eq!(read, [(surface.to_owned(), op)], "{query}");
    }
}

#[test]
fn an_end_after_a_loose_season_with_no_year_keeps_its_filter() {
    for (query, surface) in [
        ("after around spring until today", "until today"),
        ("before around spring until friday", "until friday"),
        ("after around spring to 2012", "2012"),
    ] {
        let read: Vec<_> = filters("en", query).into_iter().map(|(text, ..)| text).collect();
        assert_eq!(read, [surface], "{query}");
    }
}

#[test]
fn before_and_after_around_give_way_to_a_season_range() {
    for query in ["before around spring to summer", "after around spring to summer"] {
        assert_eq!(
            mentions(&TimeAnnotator::english(), query),
            [("spring to summer".to_owned(), Relation::None)],
            "{query}"
        );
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

/// A document shows the grammar its whole text, where a query shows it a
/// window of tokens, so what stands after the sign is read here: a word, a
/// second stop or a sentence that begins with no space is no minute.
#[test]
fn a_document_keeps_the_bound_before_a_sign_with_no_minutes() {
    for (text, mention, relation) in [
        ("open before around July 20:x", "before around July 20", Relation::Before),
        ("open before around July 20...", "before around July 20", Relation::Before),
        ("open since around July 20.Closed after", "since around July 20", Relation::Since),
    ] {
        assert_eq!(mentions(&TimeAnnotator::english(), text), [(mention.to_owned(), relation)], "{text}");
    }
}

/// An upper bound said loosely ends where the same bound said exactly
/// ends: `until around 2010` takes 2010 in, as `until 2010` does, and
/// `by around July 20` takes that day in. A clock is an instant either
/// way (`until around 4pm`, above).
#[test]
fn a_loose_upper_bound_ends_where_the_exact_one_does() {
    use QueryComparisonOp::Lt;
    for (language, loose, exact, end) in [
        ("en", "until around 2010", "until 2010", "2011-01-01T00:00"),
        ("en", "till around july", "till july", "2026-08-01T00:00"),
        ("en", "until around last week", "until last week", "2026-07-13T00:00"),
        ("en", "until around July 20", "until July 20", "2026-07-21T00:00"),
        ("en", "by around July 20", "by July 20", "2026-07-21T00:00"),
        // `by` takes a day in and ends before a longer period.
        ("en", "by around 2010", "by 2010", "2010-01-01T00:00"),
        ("en", "until around monday", "until monday", "2026-07-21T00:00"),
        ("en", "by around monday", "by monday", "2026-07-21T00:00"),
        ("nl", "tot rond 2010", "tot 2010", "2011-01-01T00:00"),
        ("nl", "tot omstreeks 20 juli", "tot 20 juli", "2026-07-21T00:00"),
        ("nl", "tot rond juli", "tot juli", "2026-08-01T00:00"),
        ("nl", "tot rond maandag", "tot maandag", "2026-07-21T00:00"),
        // Dutch `uiterlijk` ends before its day, said loosely or not.
        ("nl", "uiterlijk rond 20 juli", "uiterlijk 20 juli", "2026-07-20T00:00"),
    ] {
        let end = Some(local(end));
        assert_eq!(filters(language, loose), [(loose.to_owned(), Lt, None, end)], "{loose}");
        assert_eq!(filters(language, exact), [(exact.to_owned(), Lt, None, end)], "{exact}");
    }
    // A document keeps `Before`, as it does for the exact bound.
    for (annotator, loose, exact) in [
        (TimeAnnotator::english(), "until around 2010", "until 2010"),
        (TimeAnnotator::dutch(), "tot rond 2010", "tot 2010"),
    ] {
        assert_eq!(mentions(&annotator, loose), [(loose.to_owned(), Relation::Before)]);
        assert_eq!(mentions(&annotator, exact), [(exact.to_owned(), Relation::Before)]);
    }
}

/// `de 16` before a colon is the hour of a clock, not a day of the month
/// for the loose bound to take.
#[test]
fn a_dutch_clock_after_its_article_is_not_cut() {
    for query in [
        "sinds rond de 16:00",
        "vanaf omstreeks de 16:00",
        "uiterlijk rond de 16:00",
        "tot rond de 16:00",
        "voor rond de 16:00",
        "na omstreeks de 16:00",
        "sinds rond de 16.00",
        "voor rond de 16.00",
    ] {
        let rows = filters("nl", query);
        assert_eq!(rows.len(), 1, "{query}: {rows:?}");
        let clock = &query[query.len() - 5..];
        assert_eq!((rows[0].0.as_str(), rows[0].2), (clock, Some(16 * 3_600)), "{query}");
    }
    let rows = filters("nl", "sinds rond 16:00");
    assert_eq!(rows[0].0, "sinds rond 16:00");
}

/// A full stop or a colon right after the point ends the sentence, not a
/// clock, so the bound stays.
#[test]
fn a_loose_bound_stands_before_a_stop() {
    use QueryComparisonOp::Lt;
    for (language, query, bound, end) in [
        ("en", "until around 2010. More", "until around 2010", "2011-01-01T00:00"),
        ("en", "by around July 20.", "by around July 20", "2026-07-21T00:00"),
        ("nl", "tot rond 20 juli. Daarna", "tot rond 20 juli", "2026-07-21T00:00"),
    ] {
        assert_eq!(filters(language, query), [(bound.to_owned(), Lt, None, Some(local(end)))], "{query}");
    }
    let (en, nl) = (TimeAnnotator::english(), TimeAnnotator::dutch());
    for (annotator, text, bound, relation) in [
        (&en, "Open since around 2010. Closed.", "since around 2010", Relation::Since),
        (&en, "Closed until around 4pm.", "until around 4pm", Relation::Before),
        (&en, "Due by around July 20.", "by around July 20", Relation::Before),
        (&en, "since around 2010: photos", "since around 2010", Relation::Since),
        (&nl, "open sinds rond 2010.", "sinds rond 2010", Relation::Since),
        (&nl, "open tot rond 16:00.", "tot rond 16:00", Relation::Before),
    ] {
        assert_eq!(mentions(annotator, text), [(bound.to_owned(), relation)], "{text}");
    }
}

/// `from` names the source where a tail bounds the point from above:
/// `photos from around 2010 or earlier` ends with 2010, as `photos from
/// 2010 or earlier` does.
#[test]
fn from_around_yields_to_or_earlier() {
    use QueryComparisonOp::{Gte, Lt};
    let end = Some(local("2011-01-01T00:00"));
    for tail in ["or earlier", "or before", "and earlier", "and before"] {
        let query = format!("photos from around 2010 {tail}");
        assert_eq!(filters("en", &query), [(format!("2010 {tail}"), Lt, None, end)], "{query}");
    }
    let start = Some(local("2010-01-01T00:00"));
    assert_eq!(
        filters("en", "photos from around 2010 and before 2015"),
        [
            ("from around 2010".to_owned(), Gte, start, None),
            ("before 2015".to_owned(), Lt, None, Some(local("2015-01-01T00:00"))),
        ]
    );
}
