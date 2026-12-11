use turbo_analysis_layers::Origin;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type TemporalRow = (std::ops::Range<usize>, String, Option<i64>, Option<i64>);

#[test]
fn business_day_windows_become_full_temporal_filters() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 15).unwrap()).build().unwrap();
    for (query, start, end) in [
        ("within 3 business days", "2026-07-15T00:00", "2026-07-18T00:00"),
        ("reports due within 3 working days", "2026-07-15T00:00", "2026-07-18T00:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        let phrase = &query[query.find("within").unwrap()..];
        assert_eq!((filter.surface.as_str(), filter.comparison), (phrase, QueryComparisonOp::Range));
        assert_eq!(temporal.origin, Origin::Relative);
        assert!(temporal.start_inclusive);
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds));
    }
}

#[test]
fn next_and_past_business_day_ranges_require_whole_counts() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap();
    for query in ["next 1.5 business days", "past 1.5 business days"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            !plan.filters.iter().any(|filter| matches!(&filter.payload,
                StructuredFilterPayload::Temporal(t) if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some())),
            "{query}: {:?}", plan.filters
        );
    }
    for (query, start, end) in [
        ("next 2 business days", "2026-07-20T00:00", "2026-07-22T00:00"),
        ("past 6 business days", "2026-07-09T00:00", "2026-07-17T00:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!((filter.surface.as_str(), filter.comparison), (query, QueryComparisonOp::Range));
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds));
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds));
    }
}

#[test]
fn mixed_business_day_and_clock_within_ranges_emit_no_temporal_filter() {
    let reference = Date::new(2026, 7, 17).unwrap();
    let english = OnePassQueryAnalyzer::builder().with_reference_date(reference).build().unwrap();
    let dutch =
        OnePassQueryAnalyzer::builder().with_default_language("nl").with_reference_date(reference).build().unwrap();
    let spanish =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(reference).build().unwrap();

    for (analyzer, query) in [
        (&english, "within 2 business days and 1 hour"),
        (&english, "reports due within 2 business days and 1 hour"),
        (&english, "within the next 2 business days and 1 hour"),
        (&english, "within 2 working days and 1 hour"),
        (&english, "within 2 weekdays and 1 hour"),
        (&dutch, "binnen 2 werkdagen en 1 uur"),
        (&dutch, "binnen de komende 2 werkdagen en 1 uur"),
        (&dutch, "binnen 2 weekdagen en 1 uur"),
        (&spanish, "dentro de 1 habil y 1 hora"),
        (&spanish, "dentro de 1 hábil y 1 hora"),
        (&spanish, "dentro de 1 ha\u{0301}bil y 1 hora"),
        (&spanish, "dentro de proximo 1 habil y 1 hora"),
        (&spanish, "dentro de próximo 1 hábil y 1 hora"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(
            !plan.filters.iter().any(|filter| matches!(&filter.payload, StructuredFilterPayload::Temporal(_))),
            "{query}: {:?}",
            plan.filters
        );
    }

    for (analyzer, query, start, end) in [
        (&english, "within 2 business days", "2026-07-17T00:00", "2026-07-21T00:00"),
        (&english, "within 2 days and 1 hour", "2026-07-17T00:00", "2026-07-19T01:00"),
        (&dutch, "binnen 2 werkdagen", "2026-07-17T00:00", "2026-07-21T00:00"),
        (&dutch, "binnen 2 dagen en 1 uur", "2026-07-17T00:00", "2026-07-19T01:00"),
        (&spanish, "dentro de 1 habil", "2026-07-17T00:00", "2026-07-18T00:00"),
        (&spanish, "dentro de 1 hábil", "2026-07-17T00:00", "2026-07-18T00:00"),
        (&spanish, "dentro de 1 ha\u{0301}bil", "2026-07-17T00:00", "2026-07-18T00:00"),
        (&spanish, "dentro de 2 días y 1 hora", "2026-07-17T00:00", "2026-07-19T01:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(filter.span.range(), 0..query.len(), "{query}");
        assert_eq!((filter.surface.as_str(), filter.comparison), (query, QueryComparisonOp::Range), "{query}");
        assert_eq!(temporal.start_epoch_seconds, DateTime::parse(start).map(DateTime::local_seconds), "{query}");
        assert_eq!(temporal.end_epoch_seconds, DateTime::parse(end).map(DateTime::local_seconds), "{query}");
    }
}

#[test]
fn following_working_day_filters_are_relative() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap();
    let monday = DateTime::parse("2026-07-20T00:00").map(DateTime::local_seconds);
    let tuesday = DateTime::parse("2026-07-21T00:00").map(DateTime::local_seconds);
    for (query, comparison, start, end) in [
        ("the following working day", QueryComparisonOp::Range, monday, tuesday),
        ("before the following working day", QueryComparisonOp::Lt, None, monday),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(temporal) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!((filter.surface.as_str(), filter.comparison), (query, comparison));
        assert_eq!((temporal.start_epoch_seconds, temporal.end_epoch_seconds), (start, end));
        assert_eq!(temporal.origin, Origin::Relative, "{query}");
    }
}

fn temporal_filters(language: &str, query: &str) -> Vec<TemporalRow> {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 17).unwrap())
        .build()
        .unwrap();
    analyzer
        .analyze(query)
        .unwrap()
        .filters
        .into_iter()
        .filter_map(|filter| match filter.payload {
            StructuredFilterPayload::Temporal(temporal) => {
                Some((filter.span.range(), filter.surface, temporal.start_epoch_seconds, temporal.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn within_clock_first_working_day_conjunctions_do_not_become_filters() {
    let end_days = DateTime::parse("2026-07-19T01:00").map(DateTime::local_seconds);
    let start = DateTime::parse("2026-07-17T00:00").map(DateTime::local_seconds);
    let hour_end = DateTime::parse("2026-07-17T01:00").map(DateTime::local_seconds);
    for (language, mixed, control) in [
        ("en", "within one hour and two business days", "within 2 days and 1 hour"),
        ("nl", "binnen een uur en twee werkdagen", "binnen 2 dagen en 1 uur"),
        ("es", "dentro de una hora y 2 días hábiles", "dentro de 2 días y 1 hora"),
        ("es", "dentro de una hora y 2 días laborables", "dentro de 2 días y 1 hora"),
        ("es", "dentro de una hora y 1 hábil", "dentro de 2 días y 1 hora"),
        ("es", "dentro de una hora y un día hábil", "dentro de 2 días y 1 hora"),
        ("es", "dentro de una hora y un dia habil", "dentro de 2 días y 1 hora"),
        ("es", "dentro de una hora y 1 habil", "dentro de 2 días y 1 hora"),
        ("es", "dentro de una hora y dos días hábiles", "dentro de 2 días y 1 hora"),
    ] {
        assert_eq!(temporal_filters(language, mixed), [], "{mixed}");
        let filters = temporal_filters(language, control);
        let [(span, surface, got_start, got_end)] = filters.as_slice() else { panic!("{control}: {filters:?}") };
        assert_eq!(span, &(0..control.len()), "{control}");
        assert_eq!(surface, control);
        assert_eq!(*got_start, start, "{control}");
        assert_eq!(*got_end, end_days, "{control}");
    }

    let hour = temporal_filters("en", "within one hour");
    assert_eq!(hour, [(0..15, "within one hour".into(), start, hour_end)]);
    assert_eq!(
        temporal_filters("en", "within 30 minutes"),
        [(0..17, "within 30 minutes".into(), start, DateTime::parse("2026-07-17T00:30").map(DateTime::local_seconds),)]
    );
    assert_eq!(
        temporal_filters("nl", "binnen twee werkdagen"),
        [(
            0..21,
            "binnen twee werkdagen".into(),
            start,
            DateTime::parse("2026-07-21T00:00").map(DateTime::local_seconds),
        )]
    );

    for (language, query) in [
        ("en", "within one hour, two business days"),
        ("en", "within 30 minutes and 2 business days"),
        ("en", "within 1 hour and 30 minutes and 2 seconds and 2 business days"),
        ("nl", "binnen een uur, twee werkdagen"),
        ("nl", "binnen een uur en een werkdag"),
        ("es", "dentro de una hora, 2 días hábiles"),
        ("es", "dentro de una hora y 1 día laborable"),
        ("es", "dentro de una hora y 2 dias laborales"),
        ("es", "dentro de 1 hora y 2 dias habiles"),
        ("es", "dentro de una hora y 1 ha\u{0301}bil"),
        ("es", "dentro de una hora y 2 días ha\u{0301}biles"),
    ] {
        assert_eq!(temporal_filters(language, query), [], "{query}");
    }

    let or_filters = temporal_filters("en", "within one hour or two business days");
    assert!(
        or_filters.iter().any(|(span, surface, s, e)| {
            surface == "within one hour" && span == &(0..15) && *s == start && *e == hour_end
        }),
        "{or_filters:?}"
    );
    assert!(or_filters.iter().all(|(span, _, _, _)| span.end <= 15 || span.start >= 19), "{or_filters:?}");

    let adjective = temporal_filters("es", "dentro de una hora y un hábil");
    assert_eq!(adjective, [(0..18, "dentro de una hora".into(), start, hour_end)]);
    let neighbor = "within one hour and two business days. Call Friday.";
    let friday = neighbor.rfind("Friday").unwrap();
    let alone = temporal_filters("en", "Friday");
    let with_neighbor = temporal_filters("en", neighbor);
    assert_eq!(with_neighbor.len(), 1, "{with_neighbor:?}");
    assert_eq!(with_neighbor[0].0, friday..friday + "Friday".len());
    assert_eq!(with_neighbor[0].1, "Friday");
    assert_eq!((with_neighbor[0].2, with_neighbor[0].3), (alone[0].2, alone[0].3));

    let calendar = "within 2 days and 1 hour. Within one hour and two business days stays out.";
    let kept = temporal_filters("en", calendar);
    assert_eq!(kept.len(), 1, "{kept:?}");
    assert_eq!(kept[0].0, 0.."within 2 days and 1 hour".len());
    assert_eq!(kept[0].1, "within 2 days and 1 hour");
    assert_eq!((kept[0].2, kept[0].3), (start, end_days));
}

#[test]
fn bare_weekday_ends_resolve_from_the_next_business_day() {
    let analyzer =
        OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 17).unwrap()).build().unwrap();
    for phrase in ["from next business day until Friday", "from next Monday until Friday"] {
        let text = format!("café {phrase}");
        let plan = analyzer.analyze(&text).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{text}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!((&text[filter.span.range()], filter.comparison), (phrase, QueryComparisonOp::Range));
        assert_eq!(t.start_epoch_seconds, DateTime::parse("2026-07-20T00:00").map(DateTime::local_seconds));
        assert_eq!(t.value_text, "(2026-07-20,2026-07-24,P4D)");
        // Query ranges include the final named day, up to the next midnight.
        assert_eq!(t.end_epoch_seconds, DateTime::parse("2026-07-25T00:00").map(DateTime::local_seconds));
        assert!(t.start_inclusive && !t.end_inclusive);
    }
}
