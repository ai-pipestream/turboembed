//! A bare relative offset names the period it lands in (#3805): in a
//! search, `3 months ago` is the whole of that month and `in 3 weeks` the
//! whole of that week, as `last month` and `next week` are whole periods.
//! An offset counted from a named day lands on one day (`2 weeks from
//! today`, `3 months before friday`), and so does an offset under a
//! bound (`since 3 months ago`). The document grammar marks the day the
//! offset lands on in both cases.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, QueryProfileBuilder, StructuredFilterPayload, TimeGrain,
};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn reference() -> Date {
    Date::new(2026, 7, 14).unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, TimeGrain);

/// The query's one temporal filter, read on Tuesday 2026-07-14.
fn one_pass(query: &str) -> (Row, String) {
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(reference()).build().unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(&query[filter.span.range()], filter.surface, "{query}");
    (
        (filter.surface.clone(), filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds, time.grain),
        plan.free_text.clone(),
    )
}

/// The same filter through the query profile.
fn profile(query: &str) -> (String, Option<i64>, Option<i64>, TimeGrain) {
    let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
    let analysis = profile.analyze(query).unwrap();
    let filters: Vec<_> = analysis.temporal_filters().collect();
    let [(filter, time)] = filters.as_slice() else { panic!("{query}: {} filters", filters.len()) };
    (filter.surface.clone(), time.start_epoch_seconds, time.end_epoch_seconds, time.grain)
}

fn period(query: &str, surface: &str, start: &str, end: &str, grain: TimeGrain, free_text: &str) {
    let (start, end) = (Some(local(start)), Some(local(end)));
    assert_eq!(
        one_pass(query),
        ((surface.to_owned(), QueryComparisonOp::Range, start, end, grain), free_text.to_owned()),
        "{query}"
    );
    assert_eq!(profile(query), (surface.to_owned(), start, end, grain), "{query}");
}

#[test]
fn a_bare_offset_is_the_period_it_lands_in() {
    use TimeGrain::{Day, Month, Week, Year};
    for (query, start, end, grain) in [
        ("3 months ago", "2026-04-01T00:00", "2026-05-01T00:00", Month),
        ("in 3 months", "2026-10-01T00:00", "2026-11-01T00:00", Month),
        ("1 month ago", "2026-06-01T00:00", "2026-07-01T00:00", Month),
        ("in 1 month", "2026-08-01T00:00", "2026-09-01T00:00", Month),
        ("6 months ago", "2026-01-01T00:00", "2026-02-01T00:00", Month),
        ("7 months ago", "2025-12-01T00:00", "2026-01-01T00:00", Month),
        ("in 6 months", "2027-01-01T00:00", "2027-02-01T00:00", Month),
        ("3 weeks ago", "2026-06-22T00:00", "2026-06-29T00:00", Week),
        ("in 3 weeks", "2026-08-03T00:00", "2026-08-10T00:00", Week),
        ("in 2 weeks", "2026-07-27T00:00", "2026-08-03T00:00", Week),
        ("1 week ago", "2026-07-06T00:00", "2026-07-13T00:00", Week),
        ("2 years ago", "2024-01-01T00:00", "2025-01-01T00:00", Year),
        ("in 2 years", "2028-01-01T00:00", "2029-01-01T00:00", Year),
        // A count of days lands on a day either way.
        ("3 days ago", "2026-07-11T00:00", "2026-07-12T00:00", Day),
        ("in 3 days", "2026-07-17T00:00", "2026-07-18T00:00", Day),
    ] {
        period(query, query, start, end, grain, "");
    }
}

#[test]
fn words_around_the_offset_stay_free_text() {
    use TimeGrain::{Month, Week};
    for (query, surface, start, end, grain, free_text) in [
        ("reports 3 months ago", "3 months ago", "2026-04-01T00:00", "2026-05-01T00:00", Month, "reports"),
        ("invoices in 3 weeks", "in 3 weeks", "2026-08-03T00:00", "2026-08-10T00:00", Week, "invoices"),
        ("meeting notes 3 weeks ago", "3 weeks ago", "2026-06-22T00:00", "2026-06-29T00:00", Week, "meeting notes"),
        ("in 3 months budget review", "in 3 months", "2026-10-01T00:00", "2026-11-01T00:00", Month, "budget review"),
    ] {
        period(query, surface, start, end, grain, free_text);
    }
}

/// From a named day the offset lands on one day.
#[test]
fn an_offset_from_a_named_day_is_one_day() {
    for (query, day) in [
        ("2 weeks from today", "2026-07-28"),
        ("2 weeks after today", "2026-07-28"),
        ("3 weeks before today", "2026-06-23"),
        ("3 months from today", "2026-10-14"),
        ("3 months from now", "2026-10-14"),
        ("3 months after tomorrow", "2026-10-15"),
        ("3 months before friday", "2026-04-17"),
        ("2 years from today", "2028-07-14"),
    ] {
        let start = local(&format!("{day}T00:00"));
        let (row, free_text) = one_pass(query);
        assert_eq!(
            (row, free_text.as_str()),
            ((query.to_owned(), QueryComparisonOp::Range, Some(start), Some(start + 86_400), TimeGrain::Day), ""),
            "{query}"
        );
        assert_eq!(profile(query), (query.to_owned(), Some(start), Some(start + 86_400), TimeGrain::Day), "{query}");
    }
}

/// Under a bound the offset is the day it lands on, not its period.
#[test]
fn a_bound_on_an_offset_is_bound_at_its_day() {
    use QueryComparisonOp::{Gte, Lt};
    for (query, op, start, end) in [
        ("since 3 months ago", Gte, Some("2026-04-14T00:00"), None),
        ("before 3 weeks ago", Lt, None, Some("2026-06-23T00:00")),
        ("before 3 months ago", Lt, None, Some("2026-04-14T00:00")),
    ] {
        let (row, _) = one_pass(query);
        assert_eq!(row, (query.to_owned(), op, start.map(local), end.map(local), TimeGrain::Day), "{query}");
    }
}

/// A count of hours is a clock time, never a calendar period.
#[test]
fn an_offset_in_hours_is_an_hour() {
    for (query, start) in [("in 3 hours", "2026-07-14T03:00"), ("3 hours ago", "2026-07-13T21:00")] {
        let start = local(start);
        let (row, _) = one_pass(query);
        assert_eq!(
            row,
            (query.to_owned(), QueryComparisonOp::Range, Some(start), Some(start + 3_600), TimeGrain::Hour),
            "{query}"
        );
    }
}

/// In a document the mention is the day the offset lands on, whether or
/// not a day is named.
#[test]
fn the_document_grammar_marks_the_day_the_offset_lands_on() {
    let grammar = TimeAnnotator::english();
    for (text, day) in [
        ("3 months ago", "2026-04-14"),
        ("in 3 months", "2026-10-14"),
        ("3 weeks ago", "2026-06-23"),
        ("in 3 weeks", "2026-08-04"),
        ("in 2 weeks", "2026-07-28"),
        ("2 weeks from today", "2026-07-28"),
        ("3 months before friday", "2026-04-17"),
    ] {
        let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
        let found: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| {
                let time = times.get(ix);
                (&text[span.range()], time.grain, time.start, time.timex)
            })
            .collect();
        assert_eq!(found, [(text, TimeGrain::Day, Some(local(&format!("{day}T00:00"))), day)], "{text}");
    }
}

/// The article belongs to the weekday that the length moves (#4971).
/// With July 14, 2026 as today, the next June starts on a Tuesday.
#[test]
fn a_move_from_a_weekday_with_an_article_is_one_day() {
    let grammar = TimeAnnotator::english();
    let profile = QueryProfileBuilder::new().with_reference_date(reference()).build().unwrap();
    for (text, day) in [
        ("the day after monday", "2026-07-21"),
        ("the day after the monday", "2026-07-21"),
        ("the day before the friday", "2026-07-16"),
        ("2 days after the monday", "2026-07-22"),
        ("the day after a Monday", "2026-07-21"),
        ("the day before a Friday", "2026-07-16"),
        ("2 days from a Wednesday", "2026-07-17"),
        ("the day after the Monday July 20", "2026-07-21"),
        ("the day after the Monday August 10", "2026-08-11"),
        ("2 days before the Monday, August 10, 2026", "2026-08-08"),
        ("2 days from the Monday - August 10", "2026-08-12"),
        ("the day before the Friday July 31", "2026-07-30"),
        ("the day after the Sun, August 16, 2026", "2026-08-17"),
        ("the day after the Monday (August 10)", "2026-08-11"),
        ("the day after Monday (August 10)", "2026-08-11"),
        ("the day after the Sun (August 16 )", "2026-08-17"),
        ("2 weeks from the Friday", "2026-07-31"),
        ("the day after the first monday in june", "2027-06-08"),
        ("the day after the first monday of june", "2027-06-08"),
        ("the day before the first Monday in next month", "2026-08-02"),
        ("the day after the last Monday in June", "2027-06-29"),
        ("the day after the last Monday of June", "2027-06-29"),
        ("2 days before the second Friday in June", "2027-06-09"),
        ("the day after first Monday in June 2026", "2026-06-02"),
        ("the day after the 5th", "2026-08-06"),
    ] {
        let start = local(&format!("{day}T00:00"));
        let end = start + 86_400;
        let times = grammar.find(text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
        let found: Vec<_> = times
            .spans
            .iter()
            .map(|(ix, span)| {
                let t = times.get(ix);
                (&text[span.range()], t.grain, t.start, t.timex)
            })
            .collect();
        assert_eq!(found, [(text, TimeGrain::Day, Some(start), day)], "{text}");
        let expected = (text.to_owned(), QueryComparisonOp::Range, Some(start), Some(end), TimeGrain::Day);
        assert_eq!(one_pass(text), (expected, String::new()), "{text}");
        let plan = profile.analyze(text).unwrap();
        let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let turbo_query::FilterKind::Temporal(t) = &f.kind else { panic!("{text}") };
        assert_eq!(
            (&text[f.span.range()], t.grain, t.start_epoch_seconds, t.end_epoch_seconds),
            (text, TimeGrain::Day, Some(start), Some(end)),
            "{text}"
        );
        assert_eq!(plan.free_text, "", "{text}");
    }
}

#[test]
fn the_weekday_keeps_the_surrounding_words_and_the_sun_is_no_weekday() {
    period(
        "café the day after the monday sales",
        "the day after the monday",
        "2026-07-21T00:00",
        "2026-07-22T00:00",
        TimeGrain::Day,
        "café sales",
    );
    let (row, free) = one_pass("after the Monday meeting");
    assert_eq!(
        row,
        ("after the Monday".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-21T00:00")), None, TimeGrain::Day)
    );
    assert_eq!(free, "meeting");
    let text = "2 days after the sun rose";
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
    let surfaces: Vec<_> = times.spans.iter().map(|(_, span)| &text[span.range()]).collect();
    assert_eq!(surfaces, ["2 days"]);
    let (row, free) = one_pass(text);
    assert_eq!((row.0.as_str(), row.1, free.as_str()), ("2 days", QueryComparisonOp::Eq, "sun rose"));
}

/// A determiner already belongs to "this Monday". The extra "the"
/// does not become part of that date.
#[test]
fn a_weekday_with_this_keeps_its_own_article_out() {
    let text = "from the this Monday";
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
    let surfaces: Vec<_> = times.spans.iter().map(|(_, span)| &text[span.range()]).collect();
    assert_eq!(surfaces, ["this Monday"]);
    let plan = OnePassQueryAnalyzer::builder().with_reference_date(reference()).build().unwrap().analyze(text).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
    assert_eq!(&text[filter.value_span.range()], "this Monday");
}

/// A range that starts with "from the Monday" still needs its other
/// end. The article on either day does not change the range.
#[test]
fn weekday_articles_keep_both_ends_of_the_range() {
    let grammar = TimeAnnotator::english();
    for (head, join) in [("from", "to"), ("from", "through"), ("from", "until"), ("between", "and")] {
        for monday in ["Monday", "the Monday"] {
            for friday in ["Friday", "the Friday"] {
                let text = format!("{head} {monday} {join} {friday}");
                period(&text, &text, "2026-07-13T00:00", "2026-07-18T00:00", TimeGrain::Day, "");
                let times = grammar.find(&text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
                let dates: Vec<_> = times
                    .spans
                    .iter()
                    .map(|(ix, span)| {
                        let time = times.get(ix);
                        (&text[span.range()], time.start, time.end)
                    })
                    .collect();
                assert_eq!(
                    dates,
                    [(text.as_str(), Some(local("2026-07-13T00:00")), Some(local("2026-07-17T00:00")))],
                    "{text}"
                );
            }
        }
    }
}

#[test]
fn a_conjunction_alone_does_not_open_a_weekday_range() {
    let text = "Monday and the Friday show";
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(DateTime::midnight(reference())));
    let surfaces: Vec<_> = times.spans.iter().map(|(_, span)| &text[span.range()]).collect();
    assert_eq!(surfaces, ["Monday", "Friday"]);
    period(
        "between Monday and the sun rose",
        "Monday",
        "2026-07-20T00:00",
        "2026-07-21T00:00",
        TimeGrain::Day,
        "sun rose",
    );
}
