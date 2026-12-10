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
        ("3pm or earlier than expected", "expected"),
        ("3pm or earlier this notes", "notes"),
        ("3pm or earlier next time", "next time"),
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

    // A day name longer than the bound does not take `earlier` from it.
    for (query, day) in [("3pm or earlier Wednesday", "Wednesday"), ("noon or earlier September", "September")] {
        let plan = analyzer.analyze(query).unwrap();
        let [clock, date] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        assert_eq!(clock.comparison, QueryComparisonOp::Lte, "{query}");
        assert_eq!((date.surface.as_str(), date.comparison), (day, QueryComparisonOp::Range), "{query}");
    }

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

    // A word after the suffix leaves the plain hour, as `3pm or later appointments` does.
    let plan = analyzer.analyze("at 6 or later appointments").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(filter.surface, "6");
    assert_eq!(filter.comparison, QueryComparisonOp::Range);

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
/// A word after `or later` leaves the plain clock. Punctuation keeps the bound.
fn a_word_after_or_later_leaves_the_plain_clock() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    for (clock, plain, start, end) in [
        ("today at 6", "today at 6", 1_784_008_800, 1_784_012_400),
        ("at six thirty", "six thirty", 23_400, 23_460),
        ("at 6.30", "at 6.30", 23_400, 23_460),
    ] {
        let word = format!("{clock} or later appointments");
        let plan = analyzer.analyze(&word).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{word}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (filter.surface.as_str(), filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
            (plain, QueryComparisonOp::Range, Some(start), Some(end)),
            "{word}",
        );
        assert!(time.start_inclusive, "{word}");

        let marked = format!("{clock} or later; appointments");
        let bound = format!("{clock} or later");
        let plan = analyzer.analyze(&marked).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{marked}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(
            (filter.surface.as_str(), filter.comparison, time.start_epoch_seconds, time.end_epoch_seconds),
            (bound.as_str(), QueryComparisonOp::Gte, Some(start), None),
            "{marked}",
        );
        assert!(time.start_inclusive, "{marked}");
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

#[test]
fn or_earlier_tomorrow_stays_a_bound_and_a_day() {
    use turbo_analysis::{Key, View, ViewId};
    use turbo_analysis_layers::Times;
    use turbo_query::QueryAnalysisProfile;

    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap();
    let tomorrow = analyzer.analyze("tomorrow").unwrap();
    let [day] = tomorrow.filters.as_slice() else { panic!("{:?}", tomorrow.filters) };
    let StructuredFilterPayload::Temporal(day_time) = &day.payload else { panic!("{day:?}") };

    let plan = analyzer.analyze("3pm or earlier tomorrow").unwrap();
    let [clock, date] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &clock.payload else { panic!("{clock:?}") };
    assert_eq!(
        (
            clock.surface.as_str(),
            clock.comparison,
            time.start_epoch_seconds,
            time.end_epoch_seconds,
            time.modifier.relation,
        ),
        ("3pm or earlier", QueryComparisonOp::Lte, None, Some(54_000), Relation::Until),
    );
    let StructuredFilterPayload::Temporal(date_time) = &date.payload else { panic!("{date:?}") };
    assert_eq!(
        (date.surface.as_str(), date.comparison, date_time.start_epoch_seconds, date_time.end_epoch_seconds),
        ("tomorrow", day.comparison, day_time.start_epoch_seconds, day_time.end_epoch_seconds),
    );
    assert!(!plan.free_text.contains("tomorrow"), "{:?}", plan.free_text);

    for mark in ["'", "\u{2019}", "\u{2018}", "\u{FF07}"] {
        let query = format!("3pm or earlier tomorrow{mark}s notes");
        let plan = analyzer.analyze(&query).unwrap();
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
        assert!(plan.free_text.contains("notes"), "{query}: {:?}", plan.free_text);
        assert!(!plan.free_text.contains("earlier"), "{query}: {:?}", plan.free_text);
        assert!(!filter.surface.contains("notes"), "{query}");
    }

    let plan = analyzer.analyze("3pm or earlier widgets").unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!((filter.surface.as_str(), filter.comparison), ("3pm or earlier", QueryComparisonOp::Lte));
    assert!(plan.free_text.contains("widgets"), "{:?}", plan.free_text);

    let plan = analyzer.analyze("3pm or earlier 5pm").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| (f.surface.as_str(), f.comparison)).collect();
    assert_eq!(surfaces, [("3pm or earlier", QueryComparisonOp::Lte), ("5pm", QueryComparisonOp::Range)],);
    let plan = analyzer.analyze("3pm or earlier Friday").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["3pm or earlier", "Friday"]);
    let plan = analyzer.analyze("3pm or earlier 2 hours").unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["3pm or earlier", "2 hours"]);

    let profile = QueryAnalysisProfile::with_reference_date(Date::new(2026, 7, 14).unwrap());
    for query in [
        "caf\u{e9} 3pm or earlier tomorrow",
        "cafe\u{0301} 3pm or earlier notes",
        "3pm or earlier tomorrow\u{2018}s notes",
        "3pm or earlier tomorrow\u{FF07}s notes",
        "3pm or earlier tomorrow'\u{0301}s notes",
    ] {
        let (doc, plan) = profile.analyze_document(query).unwrap();
        let times = doc.get::<Times>().unwrap();
        let view = times.spans.view();
        assert!(!times.spans.is_empty(), "{query}");
        for (_, span) in times.spans.iter() {
            let source = doc.to_source(view, span);
            assert_eq!(&query[source.range()], &query[span.range()], "{query}");
            let utf16 = doc.view_to_source_utf16(view, span).unwrap();
            assert_eq!(doc.source_utf16_to_view(view, utf16).unwrap(), span, "{query}");
            let points = doc.view_to_source_code_point(view, span).unwrap();
            assert_eq!(doc.source_code_point_to_view(view, points).unwrap(), span, "{query}");
            let src_utf16 = doc.view_span_to_utf16(ViewId::SOURCE, source).unwrap();
            assert_eq!(doc.view_span_from_utf16(ViewId::SOURCE, src_utf16).unwrap(), source, "{query}");
            let src_points = doc.view_span_to_code_point(ViewId::SOURCE, source).unwrap();
            assert_eq!(doc.view_span_from_code_point(ViewId::SOURCE, src_points).unwrap(), source, "{query}");
        }
        if let Some(clean) = doc.get_key(&Key::<View>::named("invisible_clean")) {
            for filter in &plan.filters {
                let child = clean.alignment().span_to_child(filter.span);
                assert_eq!(clean.alignment().span_to_parent(child), filter.span, "{query}");
            }
        }
        for filter in &plan.filters {
            assert_eq!(&query[filter.span.range()], filter.surface, "{query}");
        }
    }
}
