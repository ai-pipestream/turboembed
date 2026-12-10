//! An English clock followed by `or later` is an inclusive lower bound only
//! when that suffix ends the clause. A following word, including one after a
//! newline, tab, or extra spaces, leaves the plain clock. Punctuation and the
//! end of the input keep the bound. The token passed to the grammar for that
//! check stays outside the filter span.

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
fn a_following_word_leaves_the_plain_clock() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let grammar = TimeAnnotator::english();
    let hour = 54_000;
    let next_hour = 57_600;
    for (query, surface, start, end) in [
        ("3pm or later appointments", "3pm", hour, next_hour),
        ("3 pm or later appointments", "3 pm", hour, next_hour),
        ("3 p.m. or later appointments", "3 p.m.", hour, next_hour),
        ("3p.m. or later appointments", "3p.m.", hour, next_hour),
        ("3:00pm or later appointments", "3:00pm", hour, 54_060),
        ("3:00 pm or later appointments", "3:00 pm", hour, 54_060),
        ("15:00 or later appointments", "15:00", hour, 54_060),
        ("noon or later appointments", "noon", 43_200, 46_800),
        ("midnight or later appointments", "midnight", 0, 3_600),
        ("at 6.30 or later appointments", "at 6.30", 23_400, 23_460),
        ("at 6 or later appointments", "6", 21_600, 25_200),
        ("at six thirty or later appointments", "six thirty", 23_400, 23_460),
        ("3PM OR LATER appointments", "3PM", hour, next_hour),
        ("3pm  or   later   appointments", "3pm", hour, next_hour),
        ("3pm or\tlater\tappointments", "3pm", hour, next_hour),
        ("3pm or later\nappointments", "3pm", hour, next_hour),
        ("3pm or later and appointments", "3pm", hour, next_hour),
        ("3pm or later or notes", "3pm", hour, next_hour),
        ("meetings at 3pm or later please", "3pm", hour, next_hour),
    ] {
        let outside = if query.contains("notes") {
            "notes"
        } else if query.contains("please") {
            "please"
        } else {
            "appointments"
        };
        check(&analyzer, &grammar, query, &[plain(surface, start, end)], Some(outside));
    }

    let six = local("2026-07-14T06:00");
    check(
        &analyzer,
        &grammar,
        "today at 6 or later appointments",
        &[plain("today at 6", six, local("2026-07-14T07:00"))],
        Some("appointments"),
    );
    check(
        &analyzer,
        &grammar,
        "2018 or later appointments",
        &[plain("2018", local("2018-01-01T00:00"), local("2019-01-01T00:00"))],
        Some("appointments"),
    );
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
    check(&analyzer, &grammar, "3pm or later 4pm", &[three, four], None);
    check(&analyzer, &grammar, "3pm or later at 4pm", &[three, four], None);
    check(&analyzer, &grammar, "3pm or later and 5pm", &[three, five], None);
    check(&analyzer, &grammar, "3pm or later or 5pm or later", &[three, bound("5pm or later", 61_200)], None);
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
    check(&analyzer, &grammar, "3pm or\nlater appointments", &[plain("3pm", hour, 57_600)], Some("appointments"));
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
        &[plain("monday", monday, local("2026-07-21T00:00"))],
        Some("appointments"),
    );
    check(
        &analyzer,
        &grammar,
        "monday or later; appointments",
        &[bound("monday or later", monday)],
        Some("appointments"),
    );

    // `not` negates the bound. With the plain clock there is no bound left
    // to negate, as `not 3pm appointments` reads a plain 3pm.
    for (query, surface, op, start, end) in [
        ("not 3pm or later appointments", "3pm", QueryComparisonOp::Range, Some(54_000), Some(57_600)),
        ("not 3pm or later; appointments", "not 3pm or later", QueryComparisonOp::Lt, None, Some(54_000)),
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
