//! An inclusive upper bound on the start of a period stops at that start
//! (#3759). The start of a day, week, month or year is the instant the
//! period begins at: `until` and `<` end before it, `<=` ends at it and
//! takes it in, and `>` starts after it, so `<=` and `>` meet there. The
//! middle and the end of a period are periods of their own and keep
//! their exclusive end, and so does the whole period.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (QueryComparisonOp, Option<i64>, Option<i64>, bool);

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// The comparison, the bounds and whether the end is taken in, of the
/// query's one temporal filter, read on Tuesday 2026-07-14.
fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    assert_eq!(filter.surface, query, "{query}");
    assert_eq!(plan.free_text, "", "{query}");
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{query}: {filter:?}") };
    (filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds, time.end_inclusive)
}

fn lte(end: &str) -> Row {
    (QueryComparisonOp::Lte, None, Some(local(end)), true)
}

fn lt(end: &str) -> Row {
    (QueryComparisonOp::Lt, None, Some(local(end)), false)
}

/// The document grammar's one mention: its relation and its end.
fn mention(grammar: &TimeAnnotator, text: &str) -> (Relation, Option<i64>, Option<i64>) {
    let reference = DateTime::midnight(Date::new(2026, 7, 14).unwrap());
    let times = grammar.find(text, ViewId::SOURCE, Some(reference));
    let spans: Vec<_> = times.spans.iter().collect();
    let [(ix, span)] = spans.as_slice() else { panic!("{text}: {} mentions", spans.len()) };
    assert_eq!(&text[span.range()], text, "{text}");
    let time = times.get(*ix);
    (time.modifier.relation, time.start, time.end)
}

/// Every row of the issue: the sign ends where the word does, with the
/// instant in.
#[test]
fn lte_before_the_start_of_a_period_ends_at_the_start() {
    for (period, start) in [
        ("the start of tomorrow", "2026-07-15T00:00"),
        ("the start of today", "2026-07-14T00:00"),
        ("the start of the day", "2026-07-14T00:00"),
        ("the beginning of tomorrow", "2026-07-15T00:00"),
        ("early tomorrow", "2026-07-15T00:00"),
        ("the start of monday", "2026-07-20T00:00"),
        ("early monday", "2026-07-20T00:00"),
        ("the start of christmas", "2026-12-25T00:00"),
        ("the start of the week", "2026-07-13T00:00"),
        ("the start of this week", "2026-07-13T00:00"),
        ("the beginning of the week", "2026-07-13T00:00"),
        ("the start of next week", "2026-07-20T00:00"),
        ("the start of last week", "2026-07-06T00:00"),
        ("the start of the month", "2026-07-01T00:00"),
        ("the start of july", "2026-07-01T00:00"),
        ("early july", "2026-07-01T00:00"),
        ("the beginning of next month", "2026-08-01T00:00"),
        ("the start of the year", "2026-01-01T00:00"),
        ("the start of 2026", "2026-01-01T00:00"),
        ("the beginning of 2026", "2026-01-01T00:00"),
        ("early 2027", "2027-01-01T00:00"),
        ("the start of next year", "2027-01-01T00:00"),
    ] {
        let at = Some(local(start));
        for sign in ["<=", "\u{2264}"] {
            let query = format!("{sign} {period}");
            assert_eq!(row("en", &query), lte(start), "{query}");
            assert_eq!(mention(&TimeAnnotator::english(), &query), (Relation::Until, None, at), "{query}");
        }
        // `until` and `<` end before the same instant, `>` starts after it.
        for cue in ["until", "before", "<"] {
            let query = format!("{cue} {period}");
            assert_eq!(row("en", &query), lt(start), "{query}");
        }
        let query = format!("> {period}");
        assert_eq!(row("en", &query), (QueryComparisonOp::Gt, at, None, false), "{query}");
    }
}

#[test]
fn a_decade_starts_at_its_first_instant() {
    assert_eq!(row("en", "<= the start of the 90s"), lte("1990-01-01T00:00"));
    assert_eq!(row("en", "until the start of the 90s"), lt("1990-01-01T00:00"));
}

/// The worded inclusive bounds read the same instant.
#[test]
fn worded_inclusive_bounds_agree_with_the_sign() {
    for query in [
        "as late as early july",
        "as late as the start of july",
        "no later than the start of july",
        "not after the start of july",
        "not > the start of july",
    ] {
        assert_eq!(row("en", query), lte("2026-07-01T00:00"), "{query}");
    }
    // Negated, the bound is everything after that instant.
    assert_eq!(
        row("en", "not <= the start of july"),
        (QueryComparisonOp::Gt, Some(local("2026-07-01T00:00")), None, false),
    );
}

#[test]
fn spanish_and_dutch_starts_end_at_the_start() {
    for (language, query, start) in [
        ("es", "<= principios de julio", "2026-07-01T00:00"),
        ("es", "<= el inicio de julio", "2026-07-01T00:00"),
        ("es", "<= el inicio de mañana", "2026-07-15T00:00"),
        ("es", "no más tarde de principios de julio", "2026-07-01T00:00"),
        ("nl", "<= begin juli", "2026-07-01T00:00"),
        ("nl", "<= het begin van juli", "2026-07-01T00:00"),
        ("nl", "<= het begin van 2026", "2026-01-01T00:00"),
        ("nl", "<= begin volgende week", "2026-07-20T00:00"),
        ("nl", "niet later dan begin juli", "2026-07-01T00:00"),
    ] {
        assert_eq!(row(language, query), lte(start), "{query}");
    }
    for (language, query, start) in
        [("es", "hasta principios de julio", "2026-07-01T00:00"), ("nl", "tot begin juli", "2026-07-01T00:00")]
    {
        assert_eq!(row(language, query), lt(start), "{query}");
    }
    for (language, query) in [("es", "> principios de julio"), ("nl", "> begin juli")] {
        assert_eq!(
            row(language, query),
            (QueryComparisonOp::Gt, Some(local("2026-07-01T00:00")), None, false),
            "{query}"
        );
    }
}

/// The middle, the end and the whole period end where they did: at the
/// exclusive end of what they name, where `>` on the same words starts.
#[test]
fn the_middle_the_end_and_the_whole_period_keep_their_end() {
    for (query, end) in [
        ("<= the middle of tomorrow", "2026-07-15T14:00"),
        ("<= mid tomorrow", "2026-07-15T14:00"),
        ("<= mid july", "2026-07-21T00:00"),
        ("<= the middle of the month", "2026-07-21T00:00"),
        ("<= the end of july", "2026-08-01T00:00"),
        ("<= the end of tomorrow", "2026-07-16T00:00"),
        ("<= the end of 2026", "2027-01-01T00:00"),
        ("until the end of july", "2026-08-01T00:00"),
        ("<= july", "2026-08-01T00:00"),
        ("<= 2026", "2027-01-01T00:00"),
        ("<= tomorrow", "2026-07-16T00:00"),
    ] {
        assert_eq!(row("en", query), lt(end), "{query}");
    }
    assert_eq!(row("en", "> mid july"), (QueryComparisonOp::Gte, Some(local("2026-07-21T00:00")), None, false));
    assert_eq!(row("en", "not <= mid july"), (QueryComparisonOp::Gte, Some(local("2026-07-21T00:00")), None, false));
    for (language, query, end) in [
        ("es", "<= mediados de julio", "2026-07-21T00:00"),
        ("es", "<= finales de julio", "2026-08-01T00:00"),
        ("nl", "<= eind juli", "2026-08-01T00:00"),
    ] {
        assert_eq!(row(language, query), lt(end), "{query}");
    }
    // A clock stays an instant the sign takes in.
    assert_eq!(row("en", "<= 3pm"), (QueryComparisonOp::Lte, None, Some(54_000), true));
}
