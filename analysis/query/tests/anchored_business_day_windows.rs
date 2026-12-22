use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

#[test]
fn anchored_business_day_windows_preserve_the_full_phrase() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap();
    for (phrase, start, end) in [
        ("3 business days starting July 20", "2026-07-20T00:00", "2026-07-23T00:00"),
        ("3 working days starting on July 20", "2026-07-20T00:00", "2026-07-23T00:00"),
        ("4 business days starting July 22", "2026-07-22T00:00", "2026-07-28T00:00"),
    ] {
        let query = format!("reports due {phrase}");
        let plan = analyzer.analyze(&query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(&query[filter.span.range()], phrase);
        assert_eq!((filter.surface.as_str(), filter.comparison), (phrase, QueryComparisonOp::Range));
        assert!(temporal.start_inclusive);
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds));
    }
}

#[test]
fn counted_business_day_windows_require_whole_counts_in_both_query_apis() {
    let reference = Date::new(2026, 7, 14).unwrap();
    for language in ["en", "es", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(reference)
            .build()
            .unwrap();
        let profile = turbo_query::QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(reference)
            .build()
            .unwrap();
        for unit in ["business", "working"] {
            let phrase = format!("1.5 to 3 {unit} days from today");
            let one = analyzer.analyze(&phrase).unwrap();
            let other = profile.analyze(&phrase).unwrap();
            assert!(one.filters.is_empty() && other.filters.is_empty(), "{language} {phrase}");
            for free in [one.free_text, other.free_text] {
                assert!(
                    free.contains("1.5") && free.contains(&format!("3 {unit} days")) && free.contains("today"),
                    "{language} {phrase}: {free}"
                );
            }

            let phrase = format!("1 to 3 {unit} days from today");
            let one = analyzer.analyze(&phrase).unwrap();
            let other = profile.analyze(&phrase).unwrap();
            let [filter] = one.filters.as_slice() else { panic!("{language} {phrase}: {:?}", one.filters) };
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
            assert_eq!(filter.comparison, QueryComparisonOp::Range);
            assert_eq!(other.filters.len(), 1, "{language} {phrase}");
            let (f, u) = other.temporal_filters().next().unwrap();
            for (span, surface, start, end) in [
                (filter.span, &filter.surface, t.start_epoch_seconds, t.end_epoch_seconds),
                (f.span, &f.surface, u.start_epoch_seconds, u.end_epoch_seconds),
            ] {
                assert_eq!((&phrase[span.range()], surface.as_str()), (phrase.as_str(), phrase.as_str()), "{language}");
                assert_eq!(start, DateTime::parse("2026-07-15T00:00").map(DateTime::local_seconds));
                assert_eq!(end, DateTime::parse("2026-07-18T00:00").map(DateTime::local_seconds));
            }
        }
    }
}

#[test]
fn zero_as_an_upper_count_keeps_the_reference_day() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    for tail in ["0 days from today", "0 days ago"] {
        let query = format!("1.5 to {tail}");
        let plan = analyzer.analyze(&query).unwrap();
        let analysis = profile.analyze(&query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}") };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}") };
        let (f, u) = analysis.temporal_filters().next().unwrap();
        assert_eq!(analysis.filters.len(), 1);
        assert_eq!((&query[filter.span.range()], &query[f.span.range()]), (tail, tail));
        assert_eq!((&*plan.free_text, &*analysis.free_text), ("1.5", "1.5"));
        for time in [t, u] {
            assert_eq!(time.start_epoch_seconds, DateTime::parse("2026-07-14T00:00").map(DateTime::local_seconds));
            assert_eq!(time.end_epoch_seconds, DateTime::parse("2026-07-15T00:00").map(DateTime::local_seconds));
        }
    }
}

#[test]
fn a_vague_duration_after_and_preserves_an_independent_date() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    let query = "since 5.12 and several days of logs";
    let plan = analyzer.analyze(query).unwrap();
    let other = profile.analyze(query).unwrap();
    let first = &plan.filters[0];
    let StructuredFilterPayload::Temporal(t) = &first.payload else { panic!("{query}") };
    let (f, pt) = other.temporal_filters().next().unwrap();
    assert_eq!((&query[first.span.range()], &query[f.span.range()]), ("since 5.12", "since 5.12"));
    for time in [t, pt] {
        assert_eq!(time.start_epoch_seconds, DateTime::parse("2027-05-12T00:00").map(DateTime::local_seconds));
        assert_eq!(time.end_epoch_seconds, None);
    }
    let vague = "between 1.5 and a few business days from today";
    let plan = analyzer.analyze(vague).unwrap();
    let analysis = profile.analyze(vague).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
    assert_eq!(&vague[filter.span.range()], "from today");
    assert_eq!(analysis.filters.len(), 1);
    let (f, _) = analysis.temporal_filters().next().unwrap();
    assert_eq!(&vague[f.span.range()], "today");
    for pair in [
        "between 1.5 and 3 business days from today",
        "1.5 until 3 business days from today",
        "from 1.5 to 3 business days after today",
    ] {
        assert!(analyzer.analyze(pair).unwrap().filters.is_empty());
        assert!(profile.analyze(pair).unwrap().filters.is_empty());
    }
}

#[test]
fn after_a_duration_range_does_not_create_an_open_date_bound() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    for (text, expected) in [
        ("Samples were collected after 1.5 and 3 hours of treatment.", "3 hours"),
        ("Wait times rose from 1.5 to 2.5 - 3 hours.", "3 hours"),
        ("Refunds arrive after 1.5 - 3 business days\n\nContact support for help.", "3 business days"),
        ("Refunds arrive after 1.5 - 3 business days https://example.com/returns for details", "3 business days"),
        ("Refunds arrive after 1.5 - 3 business days https://example.com/returns", "3 business days"),
        ("Plan on 1.5 to 3 business days for delivery.", "3 business days"),
        ("Count on 1.5 to 3 working days.", "3 working days"),
        ("Refunds arrive after 1.5 - 3 business days of processing.", "3 business days"),
        ("Symptoms return after 1.5 and 3 days.", "3 days"),
        ("Symptoms improve after 1.5 - 3 days of treatment.", "3 days"),
        ("Refunds arrive after 1.5 - 2.5 business days.", "2.5 business days"),
    ] {
        let plan = analyzer.analyze(text).unwrap();
        let analysis = profile.analyze(text).unwrap();
        let url = "https://example.com/returns";
        let count = if text.contains(url) { 2 } else { 1 };
        assert_eq!((plan.filters.len(), analysis.filters.len()), (count, count), "{text}");
        if count == 2 {
            assert_eq!(&text[plan.filters[1].span.range()], url);
            assert_eq!(&text[analysis.filters[1].span.range()], url);
        }
        let filter = &plan.filters[0];
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(analysis.temporal_filters().count(), 1);
        let (f, u) = analysis.temporal_filters().next().unwrap();
        for (span, time) in [(filter.span, t), (f.span, u)] {
            assert_eq!(&text[span.range()], expected);
            assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (None, None));
        }
    }
}

#[test]
fn an_ambiguous_mixed_range_does_not_create_a_partial_filter() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    let text = "from 5.12 until a few days ago";
    let plan = analyzer.analyze(text).unwrap();
    let analysis = profile.analyze(text).unwrap();
    assert!(plan.filters.is_empty());
    assert!(analysis.filters.is_empty());
    assert_eq!((&*plan.free_text, &*analysis.free_text), ("5.12 days ago", "5.12 days ago"));
}

#[test]
fn later_does_not_pair_a_decimal_with_a_calendar_date_in_either_query_api() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    let text = "between 1.5 and 3 business days later";
    let plan = analyzer.analyze(text).unwrap();
    let analysis = profile.analyze(text).unwrap();
    assert!(plan.filters.is_empty());
    assert!(analysis.filters.is_empty());
    assert_eq!((&*plan.free_text, &*analysis.free_text), ("1.5 3 business days later", "1.5 3 business days later"));
}

#[test]
fn a_dashed_comment_keeps_the_deadline_in_both_query_apis() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    for (text, expected, until) in [
        ("Submit by 5.12 - three business days before the deadline.", "by 5.12", "2027-05-13T00:00"),
        ("Submit before 2.15 - three business days before the deadline.", "before 2.15", "2027-02-15T00:00"),
        (
            "Submit no later than 2.15 - three business days before the deadline.",
            "no later than 2.15",
            "2027-02-16T00:00",
        ),
        ("Submit before 2.15 - three business days are needed for review.", "before 2.15", "2027-02-15T00:00"),
        ("Submit before 2.5 - three business days are needed for review.", "before 2.5", "2027-02-05T00:00"),
        ("Submit by 5.25 - ten business days are needed for review.", "by 5.25", "2027-05-26T00:00"),
        ("Submit by 2.5 - three business days are needed for review.", "by 2.5", "2027-02-06T00:00"),
        ("Closed until 5.25 - ten business days.", "until 5.25", "2027-05-26T00:00"),
        ("Closed until 5.25 - ten business days required.", "until 5.25", "2027-05-26T00:00"),
        ("Submit by 2.5 – three working days required.", "by 2.5", "2027-02-06T00:00"),
        ("Submit by 5.25 - ten business days\u{a0}required", "by 5.25", "2027-05-26T00:00"),
        ("Submit by 5.25 - three business days before the deadline.", "by 5.25", "2027-05-26T00:00"),
    ] {
        let plan = analyzer.analyze(text).unwrap();
        let analysis = profile.analyze(text).unwrap();
        let filter = &plan.filters[0];
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        let (f, u) = analysis.temporal_filters().next().unwrap();
        for (span, time) in [(filter.span, t), (f.span, u)] {
            assert_eq!(&text[span.range()], expected);
            assert_eq!(time.start_epoch_seconds, None);
            assert_eq!(time.end_epoch_seconds, DateTime::parse(until).map(DateTime::local_seconds));
        }
    }
}

#[test]
fn a_duration_comment_supplies_context_without_extending_the_query_span() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    let text = "Errors after 5.25 - ten business days without power.";
    let plan = analyzer.analyze(text).unwrap();
    let analysis = profile.analyze(text).unwrap();
    let filter = &plan.filters[0];
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
    let (f, u) = analysis.temporal_filters().next().unwrap();
    for (span, time) in [(filter.span, t), (f.span, u)] {
        assert_eq!(&text[span.range()], "after 5.25");
        assert_eq!(time.start_epoch_seconds, DateTime::parse("2027-05-26T00:00").map(DateTime::local_seconds));
        assert_eq!(time.end_epoch_seconds, None);
    }
    for free in [&plan.free_text, &analysis.free_text] {
        assert!(free.contains("power"), "{free}");
    }
}

#[test]
fn unresolved_event_keeps_the_explicit_start_date() {
    let date = Date::new(2026, 7, 14).unwrap();
    let analyzer = OnePassQueryAnalyzer::builder().with_reference_date(date).build().unwrap();
    let profile = turbo_query::QueryAnalysisProfile::with_reference_date(date);
    for (text, surface, profile_surface, start) in [
        (
            "Applications open beginning 2.5 until three business days before the deadline.",
            "beginning 2.5",
            "beginning 2.5",
            "2027-02-05T00:00",
        ),
        (
            "Applications open starting from 2.5 until three business days before the deadline.",
            "starting from 2.5",
            "starting from 2.5",
            "2027-02-05T00:00",
        ),
        (
            "Applications open starting 2.5 until three business days before the deadline.",
            "starting 2.5",
            "starting 2.5",
            "2027-02-05T00:00",
        ),
        ("Closed on 5.25 until ten business days after the audit.", "on 5.25", "5.25", "2027-05-25T00:00"),
    ] {
        let plan = analyzer.analyze(text).unwrap();
        let analysis = profile.analyze(text).unwrap();
        let filter = &plan.filters[0];
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        let (f, u) = analysis.temporal_filters().next().unwrap();
        assert_eq!((&text[filter.span.range()], &text[f.span.range()]), (surface, profile_surface), "{text}");
        for time in [t, u] {
            assert_eq!(time.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds), "{text}");
        }
    }
}
