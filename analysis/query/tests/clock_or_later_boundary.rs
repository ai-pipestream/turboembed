//! An English point followed by `or later`, `and later`, `or after`, `and
//! after` or `and greater` is an inclusive lower bound. `later` and
//! `greater` keep it before a following word (`3pm or later appointments`),
//! as `or earlier` keeps an upper one, and yield only where the word starts
//! a time phrase of its own (`later today`, `later this week`). `after` is
//! a preposition before any word, so it bounds only where the phrase ends.
//! The token passed to the grammar for that check stays outside the filter
//! span.

use turbo_analysis::ViewId;
use turbo_analysis_layers::Relation;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(text: &str) -> i64 {
    DateTime::parse(text).unwrap().local_seconds()
}

#[derive(Clone, Copy)]
struct Filter {
    surface: &'static str,
    op: QueryComparisonOp,
    start: i64,
    end: Option<i64>,
    relation: Relation,
}

fn plain(surface: &'static str, start: i64, end: i64) -> Filter {
    Filter { surface, op: QueryComparisonOp::Range, start, end: Some(end), relation: Relation::None }
}

fn bound(surface: &'static str, start: i64) -> Filter {
    Filter { surface, op: QueryComparisonOp::Gte, start, end: None, relation: Relation::Since }
}

fn check(
    analyzer: &OnePassQueryAnalyzer,
    grammar: &TimeAnnotator,
    query: &str,
    filters: &[Filter],
    outside: Option<&str>,
) {
    let times = grammar.find(query, ViewId::SOURCE, None);
    let mentions: Vec<_> =
        times.spans.iter().map(|(ix, span)| (&query[span.range()], times.get(ix).modifier.relation)).collect();
    let want: Vec<_> = filters.iter().map(|filter| (filter.surface, filter.relation)).collect();
    assert_eq!(mentions, want, "{query}");

    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(plan.filters.len(), filters.len(), "{query}: {:?}", plan.filters);
    for (got, filter) in plan.filters.iter().zip(filters) {
        let StructuredFilterPayload::Temporal(time) = &got.payload else { panic!("{query}: {got:?}") };
        assert_eq!(&query[got.span.range()], got.surface.as_str(), "{query}");
        assert_eq!(&query[got.value_span.range()], got.surface.as_str(), "{query}");
        assert_eq!(
            (
                got.surface.as_str(),
                got.comparison,
                time.start_epoch_seconds,
                time.end_epoch_seconds,
                time.modifier.relation,
            ),
            (filter.surface, filter.op, Some(filter.start), filter.end, filter.relation),
            "{query}",
        );
        assert!(time.start_inclusive, "{query}");
        assert!(!time.end_inclusive, "{query}");
        if let Some(word) = outside {
            assert!(!got.surface.split_whitespace().any(|token| token == word), "{query}");
        }
    }
    if let Some(word) = outside {
        assert!(plan.free_text.split_whitespace().any(|token| token == word), "{query}: {:?}", plan.free_text);
    }
}

#[test]
fn a_following_word_keeps_the_bound() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let hour = 54_000;
    for (query, surface, start) in [
        ("3pm or later appointments", "3pm or later", hour),
        ("3 pm or later appointments", "3 pm or later", hour),
        ("3 p.m. or later appointments", "3 p.m. or later", hour),
        ("3p.m. or later appointments", "3p.m. or later", hour),
        ("3:00pm or later appointments", "3:00pm or later", hour),
        ("3:00 pm or later appointments", "3:00 pm or later", hour),
        ("15:00 or later appointments", "15:00 or later", hour),
        ("noon or later appointments", "noon or later", 43_200),
        ("midnight or later appointments", "midnight or later", 0),
        ("at 6.30 or later appointments", "at 6.30 or later", 23_400),
        ("at 6 or later appointments", "at 6 or later", 21_600),
        ("at six thirty or later appointments", "at six thirty or later", 23_400),
        ("3PM OR LATER appointments", "3PM OR LATER", hour),
        ("3pm  or   later   appointments", "3pm  or   later", hour),
        ("3pm or\tlater\tappointments", "3pm or\tlater", hour),
        ("3pm or later\nappointments", "3pm or later", hour),
        ("3pm or later and appointments", "3pm or later", hour),
        ("3pm or later or notes", "3pm or later", hour),
        ("meetings at 3pm or later please", "3pm or later", hour),
        ("3pm or later than expected", "3pm or later", hour),
        ("3pm or later next time", "3pm or later", hour),
        ("3pm or later in the notes", "3pm or later", hour),
        ("3pm or later for urgent notes", "3pm or later", hour),
    ] {
        let outside = if query.contains("notes") {
            "notes"
        } else if query.contains("please") {
            "please"
        } else if query.contains("expected") {
            "expected"
        } else if query.contains("time") {
            "time"
        } else {
            "appointments"
        };
        check(&analyzer, &grammar, query, &[bound(surface, start)], Some(outside));
    }

    check(
        &analyzer,
        &grammar,
        "today at 6 or later appointments",
        &[bound("today at 6 or later", local("2026-07-14T06:00"))],
        Some("appointments"),
    );
    for (query, surface, start, outside) in [
        ("2018 or later appointments", "2018 or later", "2018-01-01T00:00", "appointments"),
        ("January 5 or later notes", "January 5 or later", "2027-01-05T00:00", "notes"),
        ("July or later invoices", "July or later", "2026-07-01T00:00", "invoices"),
        ("next week or later deliveries", "next week or later", "2026-07-20T00:00", "deliveries"),
        ("tomorrow or later flights", "tomorrow or later", "2026-07-15T00:00", "flights"),
        ("christmas or later orders", "christmas or later", "2026-12-25T00:00", "orders"),
    ] {
        check(&analyzer, &grammar, query, &[bound(surface, local(start))], Some(outside));
    }
}

/// `after` is a preposition before any word, so in a document `or after`
/// and `and after` bound only where the phrase ends: before a word the
/// point stays plain, as on `2026 and after the merger`. A query reads
/// the same before a determiner, and keeps the bound before a bare word.
#[test]
fn after_before_a_word_is_no_suffix_in_a_document() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    for (text, point) in [
        ("3pm or after appointments", "3pm"),
        ("3pm and after appointments", "3pm"),
        ("3pm or after the meeting", "3pm"),
        ("2018 or after reports", "2018"),
        ("2018 and after reports", "2018"),
        ("2026 and after the merger", "2026"),
        ("2026 and after an emoji", "2026"),
        ("monday or after appointments", "monday"),
    ] {
        let times = grammar.find(text, ViewId::SOURCE, None);
        let mentions: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        assert_eq!(mentions, [(point, Relation::None)], "{text}");
    }
    let (y2026, y2027) = (local("2026-01-01T00:00"), local("2027-01-01T00:00"));
    for (query, filter) in [
        ("3pm or after the meeting", plain("3pm", 54_000, 57_600)),
        ("2026 and after the merger", plain("2026", y2026, y2027)),
        ("2026 and after an emoji", plain("2026", y2026, y2027)),
    ] {
        check(&analyzer, &grammar, query, &[filter], None);
    }
    for (query, surface) in [
        ("3pm or after appointments", "3pm or after"),
        ("2018 and after reports", "2018 and after"),
        ("on Friday and after growth", "Friday and after"),
        ("early 2018 or after growth", "early 2018 or after"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!((filter.surface.as_str(), filter.comparison), (surface, QueryComparisonOp::Gte), "{query}");
    }
}

/// `and later` and `and greater` bound as `or later` does before a word,
/// and `or after` and `and after` before punctuation or the end, in a
/// document and in a query.
#[test]
fn every_suffix_keeps_its_bound_before_a_word() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let year = local("2018-01-01T00:00");
    let monday = local("2026-07-20T00:00");
    for (query, surface, start, outside) in [
        ("3pm and later appointments", "3pm and later", 54_000, "appointments"),
        ("3pm and greater appointments", "3pm and greater", 54_000, "appointments"),
        ("2018 and later reports", "2018 and later", year, "reports"),
        ("2018 and greater reports", "2018 and greater", year, "reports"),
        ("monday and later appointments", "monday and later", monday, "appointments"),
        ("3pm and greater than expected", "3pm and greater", 54_000, "expected"),
        ("3pm and later; appointments", "3pm and later", 54_000, "appointments"),
        ("3pm or after, appointments", "3pm or after", 54_000, "appointments"),
    ] {
        check(&analyzer, &grammar, query, &[bound(surface, start)], Some(outside));
    }
    for query in ["3pm and later", "3pm or after", "3pm and after", "3pm and greater"] {
        check(&analyzer, &grammar, query, &[bound(query, 54_000)], None);
    }
}

/// The last word of the suffix starts a time phrase of its own, so the
/// point stays plain and the phrase reads as it does alone.
#[test]
fn a_phrase_the_suffix_word_starts_takes_it() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let three = plain("3pm", 54_000, 57_600);
    let after = |surface: &'static str, start: i64| Filter {
        surface,
        op: QueryComparisonOp::Gt,
        start,
        end: None,
        relation: Relation::After,
    };
    for (query, phrase, start, end) in [
        ("3pm or later today", "later today", "2026-07-14T12:00", "2026-07-15T00:00"),
        ("3pm and later today", "later today", "2026-07-14T12:00", "2026-07-15T00:00"),
        ("3pm or later this week", "later this week", "2026-07-16T00:00", "2026-07-20T00:00"),
        ("3pm or later in the week", "later in the week", "2026-07-16T00:00", "2026-07-20T00:00"),
        ("3pm or later next Friday", "later next Friday", "2026-07-24T12:00", "2026-07-25T00:00"),
        ("3pm or later last Friday", "later last Friday", "2026-07-10T12:00", "2026-07-11T00:00"),
    ] {
        check(&analyzer, &grammar, query, &[three, plain(phrase, local(start), local(end))], None);
    }
    let monday = plain("monday", local("2026-07-20T00:00"), local("2026-07-21T00:00"));
    let later_this_week = plain("later this week", local("2026-07-16T00:00"), local("2026-07-20T00:00"));
    check(&analyzer, &grammar, "monday or later this week", &[monday, later_this_week], None);

    // `after` and `greater than` before a point bound that point, strictly.
    for (query, phrase) in [
        ("3pm or after 5pm", "after 5pm"),
        ("3pm and after 5pm", "after 5pm"),
        ("3pm or later than 5pm", "later than 5pm"),
        ("3pm and greater than 5pm", "greater than 5pm"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [first, second] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!((first.surface.as_str(), first.comparison), ("3pm", QueryComparisonOp::Range), "{query}");
        let StructuredFilterPayload::Temporal(time) = &second.payload else { panic!("{query}: {second:?}") };
        assert_eq!(
            (second.surface.as_str(), second.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
            (phrase, QueryComparisonOp::Gt, Some(61_200), None),
            "{query}",
        );
        let times = grammar.find(query, ViewId::SOURCE, None);
        let mentions: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&query[span.range()], times.get(ix).modifier.relation)).collect();
        assert_eq!(mentions, [("3pm", Relation::None), (after(phrase, 61_200).surface, Relation::After)], "{query}");
    }

    // A day after the bound stays a day of its own, as after `or earlier`.
    for (query, day, start, end) in [
        ("3pm or later tomorrow", "tomorrow", "2026-07-15T00:00", "2026-07-16T00:00"),
        ("3pm or later Wednesday", "Wednesday", "2026-07-15T00:00", "2026-07-16T00:00"),
        ("3pm or later yesterday", "yesterday", "2026-07-13T00:00", "2026-07-14T00:00"),
    ] {
        check(&analyzer, &grammar, query, &[bound("3pm or later", 54_000), plain(day, local(start), local(end))], None);
    }
    // With no point before `or`, `later Wednesday` is the second half of
    // that day, as it is alone.
    for query in ["later Wednesday", "notes or later Wednesday"] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(
            (filter.surface.as_str(), time.start_epoch_seconds, time.end_epoch_seconds),
            ("later Wednesday", Some(local("2026-07-15T12:00")), Some(local("2026-07-16T00:00"))),
            "{query}",
        );
    }
}

#[test]
fn punctuation_and_the_end_of_input_keep_the_bound() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let hour = 54_000;
    for (query, surface, start, outside) in [
        ("3pm or later", "3pm or later", hour, None),
        ("3pm or later;", "3pm or later", hour, None),
        ("3pm or later.", "3pm or later", hour, None),
        ("3pm or later\n", "3pm or later", hour, None),
        ("3pm or later, appointments", "3pm or later", hour, Some("appointments")),
        ("3pm or later: appointments", "3pm or later", hour, Some("appointments")),
        ("3pm or later. appointments", "3pm or later", hour, Some("appointments")),
        ("3pm or later; appointments", "3pm or later", hour, Some("appointments")),
        ("3 pm or later", "3 pm or later", hour, None),
        ("3 pm or later; appointments", "3 pm or later", hour, Some("appointments")),
        ("3:00pm or later", "3:00pm or later", hour, None),
        ("3:00 pm or later; notes", "3:00 pm or later", hour, Some("notes")),
        ("15:00 or later", "15:00 or later", hour, None),
        ("15:00 or later; appointments", "15:00 or later", hour, Some("appointments")),
        ("noon or later", "noon or later", 43_200, None),
        ("noon or later; appointments", "noon or later", 43_200, Some("appointments")),
        ("midnight or later", "midnight or later", 0, None),
        ("midnight or later; shift", "midnight or later", 0, Some("shift")),
        ("3 p.m. or later", "3 p.m. or later", hour, None),
        ("3p.m. or later; appointments", "3p.m. or later", hour, Some("appointments")),
        ("at 6.30 or later", "at 6.30 or later", 23_400, None),
        ("at 6.30 or later; appointments", "at 6.30 or later", 23_400, Some("appointments")),
        ("at 6 or later", "at 6 or later", 21_600, None),
        ("3PM OR LATER; appointments", "3PM OR LATER", hour, Some("appointments")),
        ("3pm or later \"notes\"", "3pm or later", hour, Some("notes")),
        ("3pm or later (notes)", "3pm or later", hour, Some("notes")),
        ("(3pm or later)", "3pm or later", hour, None),
        ("3pm or later)", "3pm or later", hour, None),
        ("\"3pm or later\"", "3pm or later", hour, None),
        ("3pm or later\u{2014} appointments", "3pm or later", hour, Some("appointments")),
    ] {
        check(&analyzer, &grammar, query, &[bound(surface, start)], outside);
    }
    let six = local("2026-07-14T06:00");
    check(
        &analyzer,
        &grammar,
        "today at 6 or later; appointments",
        &[bound("today at 6 or later", six)],
        Some("appointments"),
    );
    check(
        &analyzer,
        &grammar,
        "2018 or later; appointments",
        &[bound("2018 or later", local("2018-01-01T00:00"))],
        Some("appointments"),
    );
}

#[test]
fn a_following_time_stays_its_own_filter() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let three = plain("3pm", 54_000, 57_600);
    let four = plain("4pm", 57_600, 61_200);
    let five = plain("5pm", 61_200, 64_800);
    check(&analyzer, &grammar, "3pm or later; 4pm", &[bound("3pm or later", 54_000), four], None);
    check(&analyzer, &grammar, "3pm or later, 4pm", &[bound("3pm or later", 54_000), four], None);
    let later = bound("3pm or later", 54_000);
    check(&analyzer, &grammar, "3pm or later 4pm", &[later, four], None);
    check(&analyzer, &grammar, "3pm or later at 4pm", &[later, four], None);
    check(&analyzer, &grammar, "3pm or later and 5pm", &[later, five], None);
    check(&analyzer, &grammar, "3pm or later or 5pm or later", &[later, bound("5pm or later", 61_200)], None);
    check(
        &analyzer,
        &grammar,
        "3pm or later today",
        &[three, plain("later today", local("2026-07-14T12:00"), local("2026-07-15T00:00"))],
        None,
    );
}

#[test]
fn an_apostrophe_on_later_stays_outside_the_filter() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let hour = 54_000;
    for (query, surface, outside) in [
        ("3pm or later's", "3pm or later", None),
        ("3pm or later's appointments", "3pm or later", Some("appointments")),
        ("3pm or later\u{2019}s appointments", "3pm or later", Some("appointments")),
        ("3PM OR LATER'S appointments", "3PM OR LATER", Some("appointments")),
    ] {
        check(&analyzer, &grammar, query, &[bound(surface, hour)], outside);
    }
    check(
        &analyzer,
        &grammar,
        "January 5 or later's notes",
        &[bound("January 5 or later", local("2027-01-05T00:00"))],
        Some("notes"),
    );
    // A mark between the two words is not the suffix. A line break is.
    check(&analyzer, &grammar, "3pm or' later appointments", &[plain("3pm", hour, 57_600)], Some("appointments"));
    check(
        &analyzer,
        &grammar,
        "3pm or\u{2019} later appointments",
        &[plain("3pm", hour, 57_600)],
        Some("appointments"),
    );
    check(&analyzer, &grammar, "3pm or\nlater appointments", &[bound("3pm or\nlater", hour)], Some("appointments"));
    check(&analyzer, &grammar, "3pm or\nlater", &[bound("3pm or\nlater", hour)], None);

    let plan = analyzer.analyze("not 3pm or later's appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "not 3pm or later");
    assert_eq!(filter.comparison, QueryComparisonOp::Lt);
    assert!(!filter.surface.contains("appointments"));
    assert!(plan.free_text.split_whitespace().any(|token| token == "appointments"));

    check(
        &analyzer,
        &grammar,
        "3pm to 5pm or later's appointments",
        &[plain("3pm", hour, 57_600), bound("5pm or later", 61_200)],
        Some("appointments"),
    );

    check(
        &analyzer,
        &grammar,
        "3pm or later's tomorrow",
        &[bound("3pm or later", hour), plain("tomorrow", local("2026-07-15T00:00"), local("2026-07-16T00:00"))],
        None,
    );
}

#[test]
fn weekdays_and_negated_bounds_follow_the_same_boundary() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let monday = local("2026-07-20T00:00");
    check(
        &analyzer,
        &grammar,
        "monday or later appointments",
        &[bound("monday or later", monday)],
        Some("appointments"),
    );
    check(
        &analyzer,
        &grammar,
        "monday or later; appointments",
        &[bound("monday or later", monday)],
        Some("appointments"),
    );

    // `not` negates the bound, before a word as before punctuation.
    for (query, surface, op, start, end) in [
        ("not 3pm or later appointments", "not 3pm or later", QueryComparisonOp::Lt, None, Some(54_000)),
        ("not 3pm or later; appointments", "not 3pm or later", QueryComparisonOp::Lt, None, Some(54_000)),
        ("not 3pm and later appointments", "not 3pm and later", QueryComparisonOp::Lt, None, Some(54_000)),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(
            (filter.surface.as_str(), filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
            (surface, op, start, end),
            "{query}",
        );
        assert!(plan.free_text.split_whitespace().any(|token| token == "appointments"), "{query}");
    }
}

/// The temporal filters of `query`: surface, comparison, start and end.
fn bounds(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<(String, QueryComparisonOp, Option<i64>, Option<i64>)> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.to_string(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn a_bound_or_a_range_in_front_keeps_its_point() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let (y2010, y2018) = (local("2010-01-01T00:00"), local("2018-01-01T00:00"));
    for (query, surface, op, start, end) in [
        ("by friday or later please", "by friday", Lt, None, Some(local("2026-07-18T00:00"))),
        ("open until noon or later growth", "until noon", Lt, None, Some(43_200)),
        ("before 3pm or later appointments", "before 3pm", Lt, None, Some(54_000)),
        ("before 2018 or later growth", "before 2018", Lt, None, Some(y2018)),
        ("< 2018 or later growth", "< 2018", Lt, None, Some(y2018)),
        ("after noon or later appointments", "after noon", Gt, Some(43_200), None),
        ("since 2018 or later growth", "since 2018", Gte, Some(y2018), None),
        ("2010 to 2015 or later growth", "2010 to 2015", Range, Some(y2010), Some(local("2016-01-01T00:00"))),
        // Nothing in front owns the point, so the suffix still bounds it.
        ("open 5pm and later appointments", "5pm and later", Gte, Some(61_200), None),
        ("early 2018 or later growth", "early 2018 or later", Gte, Some(y2018), None),
        ("on friday or later please", "friday or later", Gte, Some(local("2026-07-17T00:00")), None),
    ] {
        assert_eq!(bounds(&analyzer, query), [(surface.to_owned(), op, start, end)], "{query}");
    }
    let grammar = TimeAnnotator::english();
    for (text, surface, relation) in [
        ("until 2018 and later growth", "until 2018", Relation::Before),
        ("before noon and later growth", "before noon", Relation::Before),
        ("since 3pm and after appointments", "since 3pm", Relation::Since),
        ("2010 to 2015 and later growth", "2010 to 2015", Relation::None),
        ("2018 and later growth", "2018 and later", Relation::Since),
    ] {
        let times = grammar.find(text, ViewId::SOURCE, None);
        let mentions: Vec<_> =
            times.spans.iter().map(|(ix, span)| (&text[span.range()], times.get(ix).modifier.relation)).collect();
        assert_eq!(mentions, [(surface, relation)], "{text}");
    }
}

/// With a word after the suffix, the grammar needs to see that word
/// before it can give the point back to the leading bound or range (#4980).
#[test]
fn a_trailing_word_keeps_the_leading_bound_in_both_query_apis() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    let day = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(day).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::builder().with_reference_date(day).build().unwrap();
    for (prefix, surface, op, start, end, free) in [
        ("before 3pm", "before 3pm", Lt, None, Some(54_000), ""),
        ("before 3 p.m.", "before 3 p.m.", Lt, None, Some(54_000), ""),
        ("not before 3pm", "not before 3pm", Gte, Some(54_000), None, ""),
        ("< 2018", "< 2018", Lt, None, Some(local("2018-01-01T00:00")), ""),
        ("between 2pm and 3pm", "between 2pm and 3pm", Range, Some(50_400), Some(54_000), ""),
        ("open until noon", "until noon", Lt, None, Some(43_200), "open "),
        ("until 2018", "until 2018", Lt, None, Some(local("2019-01-01T00:00")), ""),
        ("since 2018", "since 2018", Gte, Some(local("2018-01-01T00:00")), None, ""),
        ("after noon", "after noon", Gt, Some(43_200), None, ""),
        ("2010 to 2015", "2010 to 2015", Range, Some(local("2010-01-01T00:00")), Some(local("2016-01-01T00:00")), ""),
    ] {
        for (join, tail) in [("and", "later"), ("or", "later"), ("and", "greater"), ("and", "after"), ("or", "after")] {
            let text = format!("{prefix} {join} {tail} growth");
            let plan = analyzer.analyze(&text).unwrap();
            let [f] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{text}") };
            assert_eq!((&text[f.span.range()], f.surface.as_str(), f.comparison), (surface, surface, op), "{text}");
            assert_eq!((t.start_epoch_seconds, t.end_epoch_seconds), (start, end), "{text}");
            let other = profile.analyze(&text).unwrap();
            let [p] = other.filters.as_slice() else { panic!("{text}: {:?}", other.filters) };
            let turbo_query::FilterKind::Temporal(v) = &p.kind else { panic!("{text}") };
            assert_eq!((&text[p.span.range()], p.surface.as_str()), (surface, surface), "{text}");
            assert_eq!((v.start_epoch_seconds, v.end_epoch_seconds), (start, end), "{text}");
            // "after" is a stopword, "later" and "greater" are search terms.
            let rest = if tail == "after" { "growth".to_owned() } else { format!("{tail} growth") };
            assert_eq!(plan.free_text, format!("{free}{rest}"), "{text}");
            assert_eq!(other.free_text, plan.free_text, "{text}");
        }
    }
}

#[test]
fn later_than_keeps_a_part_of_a_date_or_a_clock_in_words() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (query, surface, op, start) in [
        ("2020 and later than mid 2021", "later than mid 2021", Gte, local("2021-09-01T00:00")),
        ("3pm or later than mid july", "later than mid july", Gte, local("2026-07-21T00:00")),
        ("3pm or later than half past five", "later than half past five", Gt, 19_800),
        ("3pm or later than five pm", "later than five pm", Gt, 61_200),
    ] {
        let read = bounds(&analyzer, query);
        assert_eq!(read.len(), 2, "{query}: {read:?}");
        assert_eq!(read[1], (surface.to_owned(), op, Some(start), None), "{query}");
    }
    assert_eq!(
        bounds(&analyzer, "before 3pm and later than half past five"),
        [
            ("before 3pm".to_owned(), Lt, None, Some(54_000)),
            ("later than half past five".to_owned(), Gt, Some(19_800), None),
        ],
    );
    // `than` with no point after it starts no bound.
    for query in ["3pm or later than expected", "3pm or later than two weeks"] {
        assert_eq!(bounds(&analyzer, query)[0], ("3pm or later".to_owned(), Gte, Some(54_000), None), "{query}");
    }
}
