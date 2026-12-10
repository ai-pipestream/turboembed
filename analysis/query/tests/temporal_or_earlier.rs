use turbo_analysis_layers::Relation;
use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn clock_or_earlier_includes_the_named_instant() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (query, bound) in [("3pm or earlier", 54_000), ("3:30pm or earlier", 55_800), ("12am or earlier", 0)] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (
                filter.surface.as_str(),
                filter.comparison,
                time.start_epoch_seconds,
                time.end_epoch_seconds,
                time.modifier.relation
            ),
            (query, QueryComparisonOp::Lte, None, Some(bound), Relation::Until),
        );
    }
}

#[test]
fn clock_suffix_preserves_the_datetime() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let plan = analyzer.analyze("today at 3pm or earlier").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, "today at 3pm or earlier");
    assert_eq!(filter.comparison, QueryComparisonOp::Lte);
    assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (None, Some(1_784_041_200)));
}

#[test]
fn clock_suffix_keeps_bound_before_following_words() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (query, expected_free_text) in [
        ("3pm or earlier appointments", "appointments"),
        ("3pm or earlier; appointments", "appointments"),
        ("3pm or earlier notes", "notes"),
        ("3pm or earlier tomorrow’s notes", "tomorrow’s notes"),
        ("3pm or earlier for urgent notes", "urgent notes"),
        ("3pm or earlier in the notes", "notes"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (
                filter.surface.as_str(),
                filter.comparison,
                time.start_epoch_seconds,
                time.end_epoch_seconds,
                time.modifier.relation,
            ),
            ("3pm or earlier", QueryComparisonOp::Lte, None, Some(54_000), Relation::Until),
            "{query}",
        );
        assert!(plan.free_text.contains(expected_free_text), "{query}: {:?}", plan.free_text);
    }

    let plan = analyzer.analyze("café 3pm or earlier notes; Friday").unwrap();
    let [clock, date] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &clock.payload else { panic!("{clock:?}") };
    assert_eq!(
        (clock.surface.as_str(), clock.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
        ("3pm or earlier", QueryComparisonOp::Lte, None, Some(54_000)),
    );
    assert_eq!((date.surface.as_str(), date.comparison), ("Friday", QueryComparisonOp::Range));
    assert!(plan.free_text.contains("notes"), "{:?}", plan.free_text);

    let plan = analyzer.analyze("3pm or earlier today").unwrap();
    let [clock, day] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((clock.surface.as_str(), clock.comparison), ("3pm", QueryComparisonOp::Range));
    assert_eq!(day.surface, "earlier today");
}

#[test]
fn a_bare_hour_requires_the_clock_cue() {
    let analyzer = OnePassQueryAnalyzer::builder().build().unwrap();
    let plan = analyzer.analyze("at 6 or earlier").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, "at 6 or earlier");
    assert_eq!(filter.comparison, QueryComparisonOp::Lte);
    assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (None, Some(21_600)));

    let plan = analyzer.analyze("6 or earlier").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))));
}

#[test]
fn a_bare_hour_or_later_mirrors_or_earlier() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for query in ["at 6 or later", "at six or later"] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (
                filter.surface.as_str(),
                filter.comparison,
                time.start_epoch_seconds,
                time.end_epoch_seconds,
                time.modifier.relation
            ),
            (query, QueryComparisonOp::Gte, Some(21_600), None, Relation::Since),
        );
    }

    let plan = analyzer.analyze("6 or later").unwrap();
    assert!(!plan.filters.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_))));

    // A word after the bound names what is bounded (#3360): the bound stays.
    let plan = analyzer.analyze("at 6 or later appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "at 6 or later");
    assert_eq!(filter.comparison, QueryComparisonOp::Gte);

    let plan = analyzer.analyze("at 6 or later; appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "at 6 or later");
    assert_eq!(filter.comparison, QueryComparisonOp::Gte);

    let plan = analyzer.analyze("at 6 or later today").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
    assert_eq!(surfaces, [("6", QueryComparisonOp::Range), ("later today", QueryComparisonOp::Range)]);
}

#[test]
fn now_or_earlier_mirrors_now_or_later() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let row = |query: &str| {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        let surface = filter.surface.clone();
        (surface, filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds, time.modifier.relation)
    };
    let (_, _, now, _, _) = row("now or later");
    assert!(now.is_some());
    assert_eq!(row("now or later"), ("now or later".to_owned(), QueryComparisonOp::Gte, now, None, Relation::Since));
    assert_eq!(
        row("now or earlier"),
        ("now or earlier".to_owned(), QueryComparisonOp::Lte, None, now, Relation::Until),
    );
}

#[test]
/// A word after `or later` names what is bounded, as for `3pm or later`
/// (#3360), so the lower bound stays before it as before a semicolon.
fn bare_clock_or_later_stays_a_lower_bound_before_a_word() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (clock, start) in [("today at 6", 1_784_008_800), ("at six thirty", 23_400), ("at 6.30", 23_400)] {
        let bound = format!("{clock} or later");
        for query in [format!("{bound} appointments"), format!("{bound}; appointments")] {
            let (surface, op, expected_end) = (bound.as_str(), QueryComparisonOp::Gte, None);
            let plan = analyzer.analyze(&query).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
            assert_eq!(
                (filter.surface.as_str(), filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
                (surface, op, Some(start), expected_end),
                "{query}",
            );
            assert!(time.start_inclusive, "{query}");
        }
    }
}

#[test]
fn before_clock_or_earlier_keeps_strict_before() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let plan = analyzer.analyze("before 3pm or earlier").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(
        (
            filter.surface.as_str(),
            filter.comparison,
            time.start_epoch_seconds,
            time.end_epoch_seconds,
            time.modifier.relation
        ),
        ("before 3pm", QueryComparisonOp::Lt, None, Some(54_000), Relation::Before),
    );
}

#[test]
fn clock_or_earlier_keeps_bound_before_coordinating_conjunction() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for query in ["3pm or earlier and 5pm or later", "3pm or earlier or 5pm or later"] {
        let plan = analyzer.analyze(query).unwrap();
        let [first, second] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(first_time) = &first.payload else { panic!("{first:?}") };
        let StructuredFilterPayload::Temporal(second_time) = &second.payload else { panic!("{second:?}") };
        assert_eq!(
            (
                first.surface.as_str(),
                first.comparison,
                first_time.start_epoch_seconds,
                first_time.end_epoch_seconds,
                first_time.modifier.relation
            ),
            ("3pm or earlier", QueryComparisonOp::Lte, None, Some(54_000), Relation::Until),
            "{query}",
        );
        assert_eq!(
            (
                second.surface.as_str(),
                second.comparison,
                second_time.start_epoch_seconds,
                second_time.end_epoch_seconds,
                second_time.modifier.relation
            ),
            ("5pm or later", QueryComparisonOp::Gte, Some(61_200), None, Relation::Since),
            "{query}",
        );
    }

    let plan = analyzer.analyze("3pm or earlier and urgent").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("3pm or earlier", QueryComparisonOp::Lte));
}

#[test]
fn suffix_lookahead_cannot_emit_a_time_from_the_next_token() {
    use turbo_analysis_layers::Times;
    use turbo_query::QueryAnalysisProfile;

    // Each tail is a single query token. The grammar can extend "earlier"
    // into the possessive, or start a separate date inside the filename.
    let profile = QueryAnalysisProfile::new();
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for tail in ["tomorrow’s", "report.today"] {
        let query = format!("café 3pm or earlier {tail} notes; Friday");
        let (doc, _) = profile.analyze_document(&query).unwrap();
        let times = doc.get::<Times>().unwrap();
        let surfaces: Vec<_> = times.spans.iter().map(|(_, span)| &query[span.range()]).collect();
        assert_eq!(surfaces, ["3pm or earlier", "Friday"], "{query}");

        let plan = analyzer.analyze(&query).unwrap();
        let [clock, date] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &clock.payload else { panic!("{clock:?}") };
        assert_eq!(
            (&query[clock.span.range()], clock.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
            ("3pm or earlier", QueryComparisonOp::Lte, None, Some(54_000)),
            "{query}",
        );
        assert_eq!(&query[date.span.range()], "Friday");
        assert!(plan.free_text.contains(tail), "{query}: {:?}", plan.free_text);
    }
}
