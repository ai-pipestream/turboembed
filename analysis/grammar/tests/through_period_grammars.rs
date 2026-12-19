//! `through`, `thru` and `up to`, and Dutch `tot en met`, before a whole
//! date bound it only in the query grammars: the document grammars read
//! the date alone, as they always have (#4209, #4465). When the words
//! after the date go on naming a point inside it (`through tomorrow 3pm`,
//! `through july 20 at 5pm`), the date is not the point, and the query
//! reads the point as it does with no cue.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

type Row = (String, String, Option<i64>, Option<i64>);

/// Each row's surface, modifier and bounds, read on 2026-07-14.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<Row> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.modifier.to_string(), r.start, r.end)
        })
        .collect()
}

fn english() -> (TimeAnnotator, TimeAnnotator) {
    (TimeAnnotator::english(), TimeAnnotator::english_for_queries())
}

fn dutch() -> (TimeAnnotator, TimeAnnotator) {
    (TimeAnnotator::dutch(), TimeAnnotator::dutch_for_queries())
}

/// The query grammars read the cue as they read `until` (`tot`) before
/// the date: an upper bound that takes in the whole date. The document
/// grammars read the date alone.
fn bounds_only_in_the_query_grammar(
    document: &TimeAnnotator,
    query: &TimeAnnotator,
    text: &str,
    date: &str,
    until: &str,
) {
    let alone = rows(document, date);
    assert_eq!(alone.len(), 1, "{date}");
    assert_eq!(rows(document, text), alone, "document {text}");
    let [(_, modifier, start, end)] = &rows(query, until)[..] else { panic!("{until}") };
    assert_eq!((modifier.as_str(), *start), ("until", None), "{until}");
    assert_eq!(rows(query, text), vec![(text.to_string(), modifier.clone(), *start, *end)], "query {text}");
}

#[test]
fn the_cue_bounds_a_relative_period_only_in_the_query_grammars() {
    let (en_document, en_query) = english();
    let (nl_document, nl_query) = dutch();
    for (document, query, text, period, until) in [
        (&en_document, &en_query, "through next week", "next week", "until next week"),
        (&en_document, &en_query, "thru next week", "next week", "until next week"),
        (&en_document, &en_query, "up to next week", "next week", "until next week"),
        (&en_document, &en_query, "through tomorrow", "tomorrow", "until tomorrow"),
        (&nl_document, &nl_query, "tot en met volgende week", "volgende week", "tot volgende week"),
        (&nl_document, &nl_query, "tot en met morgen", "morgen", "tot morgen"),
    ] {
        bounds_only_in_the_query_grammar(document, query, text, period, until);
    }
}

/// A named date takes the bound as a relative period does (#4465), and so
/// does a period the next words go on naming into a date of its own.
#[test]
fn the_cue_bounds_a_named_date_only_in_the_query_grammars() {
    let (en_document, en_query) = english();
    let (nl_document, nl_query) = dutch();
    for (document, query, text, date, until) in [
        (&en_document, &en_query, "through july 20", "july 20", "until july 20"),
        (&en_document, &en_query, "thru july 20", "july 20", "until july 20"),
        (&en_document, &en_query, "up to july 20", "july 20", "until july 20"),
        (&en_document, &en_query, "through july 20 2027", "july 20 2027", "until july 20 2027"),
        (&en_document, &en_query, "through july", "july", "until july"),
        (&en_document, &en_query, "through 2027", "2027", "until 2027"),
        (&en_document, &en_query, "through friday", "friday", "until friday"),
        (&en_document, &en_query, "through friday july 24", "friday july 24", "until friday july 24"),
        (&en_document, &en_query, "through christmas", "christmas", "until christmas"),
        (&en_document, &en_query, "through the week 31", "the week 31", "until the week 31"),
        (&en_document, &en_query, "up to the week 31", "the week 31", "until the week 31"),
        (&en_document, &en_query, "through the week 5", "the week 5", "until the week 5"),
        (&en_document, &en_query, "through the year 2008", "the year 2008", "until the year 2008"),
        (&en_document, &en_query, "thru the year 2008", "the year 2008", "until the year 2008"),
        (&en_document, &en_query, "through next week monday", "next week monday", "until next week monday"),
        (&en_document, &en_query, "through next week friday", "next week friday", "until next week friday"),
        (&en_document, &en_query, "through last week of october", "last week of october", "until last week of october"),
        (&nl_document, &nl_query, "tot en met 20 juli", "20 juli", "tot 20 juli"),
        (&nl_document, &nl_query, "tot en met 20 juli 2027", "20 juli 2027", "tot 20 juli 2027"),
        (&nl_document, &nl_query, "tot en met juli", "juli", "tot juli"),
        (&nl_document, &nl_query, "tot en met vrijdag", "vrijdag", "tot vrijdag"),
        (&nl_document, &nl_query, "tot en met kerst", "kerst", "tot kerst"),
        (
            &nl_document,
            &nl_query,
            "tot en met volgende week maandag",
            "volgende week maandag",
            "tot volgende week maandag",
        ),
    ] {
        bounds_only_in_the_query_grammar(document, query, text, date, until);
    }
}

#[test]
fn a_period_the_next_words_go_on_naming_reads_as_with_no_cue() {
    let (_, en_query) = english();
    let (_, nl_query) = dutch();
    for (query, text, point) in [
        (&en_query, "through the week after", "the week after"),
        (&en_query, "up to the week after", "the week after"),
        (&en_query, "through the month of october", "the month of october"),
        (&en_query, "through tomorrow 3pm", "tomorrow 3pm"),
        (&en_query, "up to today 5pm", "today 5pm"),
        (&en_query, "through tomorrow at 3pm", "tomorrow at 3pm"),
        (&en_query, "up to tomorrow noon", "tomorrow noon"),
        (&en_query, "through tomorrow morning", "tomorrow morning"),
        (&en_query, "through tomorrow 5:30", "tomorrow 5:30"),
        (&en_query, "through tomorrow 5 pm", "tomorrow 5 pm"),
        (&en_query, "through tomorrow at five", "tomorrow at five"),
        (&en_query, "through tomorrow at noon", "tomorrow at noon"),
        (&en_query, "through tomorrow in the morning", "tomorrow in the morning"),
        (&en_query, "through tomorrow after 3pm", "tomorrow after 3pm"),
        (&en_query, "through tomorrow five pm", "tomorrow five pm"),
        (&en_query, "through tomorrow 5 p.m.", "tomorrow 5 p.m."),
        (&nl_query, "tot en met de week 31", "de week 31"),
        (&nl_query, "tot en met het jaar 2008", "het jaar 2008"),
        (&nl_query, "tot en met de maand van oktober", "de maand van oktober"),
        (&nl_query, "tot en met de dag van morgen", "de dag van morgen"),
        (&nl_query, "tot en met het weekend van 10 april", "het weekend van 10 april"),
        (&nl_query, "tot en met morgen 15 uur", "morgen 15 uur"),
        (&nl_query, "tot en met morgen om 15 uur", "morgen om 15 uur"),
        (&nl_query, "tot en met morgen ochtend", "morgen ochtend"),
        (&nl_query, "tot en met morgen om vijf", "morgen om vijf"),
        (&nl_query, "tot en met morgen 15:00", "morgen 15:00"),
        (&nl_query, "tot en met morgen na 15:00", "morgen na 15:00"),
        (&nl_query, "tot en met morgen vijf uur", "morgen vijf uur"),
        (&nl_query, "tot en met morgen tien uur", "morgen tien uur"),
        (&nl_query, "tot en met morgen half vier", "morgen half vier"),
        (&nl_query, "tot en met morgen half 4", "morgen half 4"),
        (&nl_query, "tot en met morgen rond vijf", "morgen rond vijf"),
        (&nl_query, "tot en met morgen om 5.30", "morgen om 5.30"),
        (&nl_query, "tot en met morgen 5.30 uur", "morgen 5.30 uur"),
        (&nl_query, "tot en met morgen 5u", "morgen 5u"),
        (&en_query, "through tomorrow 5.30", "tomorrow 5.30"),
        (&en_query, "through tomorrow by 5pm", "tomorrow by 5pm"),
        (&nl_query, "tot en met morgen 's middags", "morgen 's middags"),
        (&nl_query, "tot en met morgen 's avonds", "morgen 's avonds"),
        (&nl_query, "tot en met morgen om half 4", "morgen om half 4"),
        (&nl_query, "tot en met morgen 17.00", "morgen 17.00"),
        (&nl_query, "tot en met morgen voor 5 uur", "morgen voor 5 uur"),
        (&en_query, "through july 20 3pm", "july 20 3pm"),
        (&en_query, "through july 20 at 5pm", "july 20 at 5pm"),
        (&en_query, "through july 20 5 pm", "july 20 5 pm"),
        (&en_query, "through july 20 2027 3pm", "july 20 2027 3pm"),
        (&en_query, "through friday morning", "friday morning"),
        (&en_query, "through friday july 24 3pm", "friday july 24 3pm"),
        (&nl_query, "tot en met 20 juli 15 uur", "20 juli 15 uur"),
        (&nl_query, "tot en met 20 juli om 15 uur", "20 juli om 15 uur"),
        (&nl_query, "tot en met vrijdag 15 uur", "vrijdag 15 uur"),
        (&nl_query, "tot en met vrijdag vijf uur", "vrijdag vijf uur"),
        (&en_query, "through friday five pm", "friday five pm"),
        (&en_query, "through in 2 days 3 hours", "in 2 days 3 hours"),
        (&en_query, "through the day after tomorrow 3pm", "the day after tomorrow 3pm"),
        (&en_query, "through the day before yesterday 3pm", "the day before yesterday 3pm"),
        (&en_query, "through the day after july 20 3pm", "the day after july 20 3pm"),
        (&en_query, "through the day before friday 3pm", "the day before friday 3pm"),
        (&nl_query, "tot en met over 2 dagen een uur", "over 2 dagen een uur"),
        (&nl_query, "tot en met over 2 dagen 30 minuten", "over 2 dagen 30 minuten"),
        (&nl_query, "tot en met over 2 dagen 3 uren", "over 2 dagen 3 uren"),
        (&nl_query, "tot en met over 2 dagen 15 uur", "over 2 dagen 15 uur"),
        (&en_query, "through 2 weeks from today 3pm", "2 weeks from today 3pm"),
        (&en_query, "through a day after tomorrow 3pm", "a day after tomorrow 3pm"),
        (&en_query, "through 2 weeks from today at 3pm", "2 weeks from today at 3pm"),
        (&en_query, "through 2 days before friday 3pm", "2 days before friday 3pm"),
        (&en_query, "through 2 weeks from today noon", "2 weeks from today noon"),
        (&en_query, "through a week from monday five pm", "a week from monday five pm"),
        (&nl_query, "tot en met 2 weken na vandaag 15 uur", "2 weken na vandaag 15 uur"),
        (&nl_query, "tot en met 2 dagen voor vrijdag om 15 uur", "2 dagen voor vrijdag om 15 uur"),
        (&nl_query, "tot en met 2 weken vanaf vandaag half 4", "2 weken vanaf vandaag half 4"),
    ] {
        assert_eq!(rows(query, text), rows(query, point), "{text}");
    }
}

/// A clock after a period longer than a day does not join it, so the
/// period keeps its bound and the clock reads on its own.
#[test]
fn a_clock_after_a_longer_period_keeps_the_bound() {
    let (_, en_query) = english();
    let found = rows(&en_query, "through next week 3pm");
    assert_eq!(found.len(), 2);
    let (_, modifier, start, end) = rows(&en_query, "until next week").remove(0);
    assert_eq!(found[0], ("through next week".to_string(), modifier, start, end));
    assert_eq!(found[1].0, "3pm");
}

/// The rows with the cue taken off the surface of the one it bounds.
fn without_cue(rows: Vec<Row>, cue: &str) -> Vec<Row> {
    rows.into_iter()
        .map(|(surface, modifier, start, end)| {
            (
                surface.strip_prefix(cue).map_or(surface.clone(), |rest| rest.trim_start().to_string()),
                modifier,
                start,
                end,
            )
        })
        .collect()
}

/// A period that the next words do not join keeps its bound, whatever
/// those words are: the rows are the ones `until` (`tot`) gives, which has
/// no such rule, and the bounded one is an `until` row.
#[test]
fn a_period_the_next_words_do_not_join_keeps_the_bound() {
    let (_, en_query) = english();
    let (_, nl_query) = dutch();
    for (query, cue, until, text) in [
        (&en_query, "through", "until", "tomorrow at the office"),
        (&en_query, "through", "until", "tomorrow at the"),
        (&en_query, "through", "until", "tomorrow 5"),
        (&en_query, "through", "until", "tomorrow 5 people"),
        (&en_query, "through", "until", "tomorrow monday"),
        (&en_query, "through", "until", "tomorrow of october"),
        (&en_query, "through", "until", "tomorrow after lunch"),
        (&en_query, "through", "until", "today at the office"),
        (&en_query, "through", "until", "next week after lunch"),
        (&en_query, "through", "until", "next week after 3pm"),
        (&en_query, "through", "until", "next week of october"),
        (&en_query, "through", "until", "next week morning"),
        (&en_query, "through", "until", "next month monday"),
        (&en_query, "thru", "until", "next year morning"),
        (&en_query, "up to", "until", "next fortnight monday"),
        (&en_query, "through", "until", "the month at the office"),
        (&en_query, "through", "until", "the month monday"),
        (&en_query, "through", "until", "the week 2008"),
        (&en_query, "through", "until", "the week 3pm"),
        (&en_query, "through", "until", "the week monday"),
        (&en_query, "through", "until", "next year friday"),
        (&en_query, "through", "until", "the month 10"),
        (&en_query, "through", "until", "tomorrow 13 pm"),
        (&en_query, "through", "until", "tomorrow twenty pm"),
        (&en_query, "through", "until", "tomorrow 25:30"),
        (&en_query, "through", "until", "tomorrow 5 uur"),
        (&en_query, "through", "until", "tomorrow at 99"),
        (&en_query, "through", "until", "tomorrow at twenty"),
        (&en_query, "through", "until", "christmas 3pm"),
        (&en_query, "through", "until", "christmas morning"),
        (&en_query, "through", "until", "christmas at 5pm"),
        (&en_query, "through", "until", "easter 3pm"),
        (&en_query, "through", "until", "halloween morning"),
        (&en_query, "through", "until", "next christmas 3pm"),
        (&en_query, "through", "until", "christmas eve 3pm"),
        (&en_query, "through", "until", "easter sunday 3pm"),
        (&en_query, "through", "until", "christmas day 3pm"),
        (&en_query, "through", "until", "christmas 2026 3pm"),
        (&en_query, "through", "until", "easter sunday morning"),
        (&en_query, "through", "until", "2 days from now 3pm"),
        (&en_query, "through", "until", "2 days from now morning"),
        (&en_query, "through", "until", "3 days ago 3pm"),
        (&en_query, "through", "until", "in 2 days 3pm"),
        (&en_query, "through", "until", "2 weeks from today morning"),
        (&en_query, "through", "until", "2 weeks from today after 3pm"),
        (&en_query, "through", "until", "a day after tomorrow morning"),
        (&en_query, "through", "until", "2 days before christmas 3pm"),
        (&en_query, "through", "until", "in 2 days morning"),
        (&en_query, "through", "until", "in 2 days at 3"),
        (&en_query, "through", "until", "the day after christmas 3pm"),
        (&en_query, "through", "until", "in 2 days 3 uren"),
        (&en_query, "through", "until", "in 2 days een hour"),
        (&en_query, "through", "until", "in 2 days 30 minuten"),
        (&en_query, "through", "until", "2 days before the day before yesterday morning"),
        (&en_query, "through", "until", "2 days before the day after tomorrow morning"),
        (&en_query, "through", "until", "a week after the day before friday morning"),
        (&nl_query, "tot en met", "tot", "over 2 dagen 3 hours"),
        (&nl_query, "tot en met", "tot", "over 2 dagen 30 minutes"),
        (&nl_query, "tot en met", "tot", "morgen om het kantoor"),
        (&nl_query, "tot en met", "tot", "morgen 5"),
        (&nl_query, "tot en met", "tot", "morgen maandag"),
        (&nl_query, "tot en met", "tot", "volgende week ochtend"),
        (&nl_query, "tot en met", "tot", "volgende maand maandag"),
        (&nl_query, "tot en met", "tot", "volgende week van oktober"),
        (&nl_query, "tot en met", "tot", "de maand om het kantoor"),
        (&nl_query, "tot en met", "tot", "de maand 10"),
        (&nl_query, "tot en met", "tot", "de maand 12"),
        (&nl_query, "tot en met", "tot", "morgen vijf"),
        (&nl_query, "tot en met", "tot", "morgen een uur"),
        (&nl_query, "tot en met", "tot", "morgen dertien uur"),
        (&nl_query, "tot en met", "tot", "morgen 25 uur"),
        (&nl_query, "tot en met", "tot", "morgen half werk"),
        (&nl_query, "tot en met", "tot", "morgen half twintig"),
        (&nl_query, "tot en met", "tot", "morgen half 25"),
        (&nl_query, "tot en met", "tot", "morgen 5 pm"),
        (&nl_query, "tot en met", "tot", "morgen om twintig"),
        (&nl_query, "tot en met", "tot", "morgen 's werks"),
        (&nl_query, "tot en met", "tot", "morgen om half werk"),
        (&nl_query, "tot en met", "tot", "morgen 25.30"),
        (&nl_query, "tot en met", "tot", "kerst ochtend"),
        (&nl_query, "tot en met", "tot", "kerst 15 uur"),
        (&nl_query, "tot en met", "tot", "2 dagen geleden 15 uur"),
        (&nl_query, "tot en met", "tot", "2 weken na vandaag ochtend"),
        (&nl_query, "tot en met", "tot", "2 weken na vandaag 's middags"),
        (&nl_query, "tot en met", "tot", "2 dagen na kerst 15 uur"),
        (&nl_query, "tot en met", "tot", "over 2 dagen ochtend"),
        (&nl_query, "tot en met", "tot", "over 2 dagen 15:00"),
        (&nl_query, "tot en met", "tot", "over 2 dagen om 3 uur"),
        (&nl_query, "tot en met", "tot", "over 2 dagen half 4"),
        (&nl_query, "tot en met", "tot", "over 2 dagen 5u"),
    ] {
        let bounded = rows(query, &format!("{cue} {text}"));
        let [(surface, modifier, ..), ..] = &bounded[..] else { panic!("{cue} {text}") };
        assert_eq!(modifier, "until", "{cue} {text}");
        assert!(surface.starts_with(cue), "{cue} {text}: {surface}");
        assert_eq!(
            without_cue(bounded.clone(), cue),
            without_cue(rows(query, &format!("{until} {text}")), until),
            "{cue} {text}"
        );
    }
}
