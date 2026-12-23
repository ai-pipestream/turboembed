use turbo_analysis_layers::{Origin, Relation};
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

/// Both the two-letter and the three-letter code turn the Dutch grammar on.
#[test]
fn dutch_end_of_tomorrow_selects_its_last_second() {
    for lang in ["nl", "nld"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(lang)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let start = DateTime::parse("2026-07-15T23:59:59").unwrap().local_seconds();
        for query in ["einde van morgen", "aan het einde van morgen"] {
            let plan = analyzer.analyze(query).unwrap();
            let [filter] = plan.filters.as_slice() else { panic!("{lang} {query}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
            assert_eq!(filter.surface, query);
            assert_eq!(filter.comparison, QueryComparisonOp::Range);
            assert_eq!(time.start_epoch_seconds, Some(start));
            assert_eq!(time.end_epoch_seconds, Some(start + 1));
            assert_eq!(time.duration_ms, Some(1_000));
        }
    }
}

#[test]
fn dutch_relative_expressions_keep_their_origin() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let queries = [
        "nu",
        "vandaag",
        "vanavond",
        "vanmiddag",
        "overmorgen",
        "deze week",
        "de komende drie dagen",
        "afgelopen zondag",
        "vorig jaar",
    ];
    for query in queries {
        let plan = analyzer.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        assert_eq!(time.origin, Origin::Relative, "{query}");
    }
}

#[test]
fn dutch_numeric_dates_prefer_day_month_year() {
    for lang in ["nl", "nld"] {
        let analyzer = OnePassQueryAnalyzer::builder().with_default_language(lang).build().unwrap();
        let plan = analyzer.analyze("12-03-1985").unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
        let march_12 = DateTime::parse("1985-03-12T00:00:00").unwrap().local_seconds();
        assert_eq!(filter.surface, "12-03-1985");
        assert_eq!(time.start_epoch_seconds, Some(march_12), "{lang}");
        assert_eq!(time.end_epoch_seconds, Some(march_12 + 86_400));
        assert_eq!(time.origin, Origin::Absolute);
    }
}

#[test]
fn dutch_reference_relative_filters_follow_the_reference() {
    let phrases = ["gister", "aankomende vrijdag", "aan het einde van de dag", "aan het einde van de week"];
    for lang in ["nl", "nld"] {
        let starts = [14, 23].map(|day| {
            let analyzer = OnePassQueryAnalyzer::builder()
                .with_default_language(lang)
                .with_reference_date(Date::new(2026, 7, day).unwrap())
                .build()
                .unwrap();
            phrases.map(|query| {
                let plan = analyzer.analyze(query).unwrap();
                let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
                let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
                assert_eq!(time.origin, Origin::Relative, "{lang}: {query}");
                time.start_epoch_seconds.unwrap()
            })
        });
        for (before, after) in starts[0].into_iter().zip(starts[1]) {
            assert!(before < after);
        }
    }
}

fn bounds(lang: &str, query: &str) -> (Option<i64>, Option<i64>) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{lang} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    (time.start_epoch_seconds, time.end_epoch_seconds)
}

/// A Dutch day range takes in its last named day, as the English one does.
#[test]
fn dutch_day_ranges_end_where_english_ones_do() {
    for (dutch, english) in [
        ("van maandag tot vrijdag", "monday to friday"),
        ("tussen 1 en 3 juli", "between july 1 and july 3"),
        ("van 1 juli 2026 tot 3 juli 2026", "from july 1 2026 to july 3 2026"),
        ("van 12-03-1985 tot 15-03-1985", "from march 12 1985 to march 15 1985"),
    ] {
        for lang in ["nl", "nld"] {
            assert_eq!(bounds(lang, dutch), bounds("en", english), "{lang} {dutch}");
        }
    }
}

/// A Dutch numeric date keeps its day-month-year reading when a clock
/// follows it, with or without `om`.
#[test]
fn dutch_numeric_dates_with_a_clock_prefer_day_month_year() {
    for (query, at) in [
        ("12-03-1985 14:00", "1985-03-12T14:00:00"),
        ("12/03/1985 10:00", "1985-03-12T10:00:00"),
        ("12-03-1985 om 14:00", "1985-03-12T14:00:00"),
    ] {
        let at = DateTime::parse(at).unwrap().local_seconds();
        for lang in ["nl", "nld"] {
            assert_eq!(bounds(lang, query).0, Some(at), "{lang} {query}");
        }
    }
}

fn single_temporal(lang: &str, query: &str) -> (String, String, QueryComparisonOp, turbo_query::TemporalFilter) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{lang} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    (filter.surface.clone(), plan.free_text, filter.comparison, time.clone())
}

#[test]
fn dutch_vanaf_dates_weekdays_and_clocks_match_english_since() {
    for (dutch, english) in [
        ("vanaf 1 juli", "since july 1"),
        ("vanaf 1 juli 2026", "since july 1 2026"),
        ("vanaf maandag", "from monday"),
        ("vanaf maandag", "since monday"),
        ("vanaf 15:00", "since 15:00"),
    ] {
        let (_, _, en_op, en_time) = single_temporal("en", english);
        for lang in ["nl", "nld"] {
            let (surface, free_text, op, time) = single_temporal(lang, dutch);
            assert_eq!(surface, dutch, "{lang} {dutch}");
            assert_eq!(free_text, "", "{lang} {dutch}");
            assert_eq!(op, QueryComparisonOp::Gte, "{lang} {dutch}");
            assert_eq!(op, en_op, "{lang} {dutch}");
            assert_eq!(time.modifier.relation, Relation::Since, "{lang} {dutch}");
            assert_eq!(time.start_epoch_seconds, en_time.start_epoch_seconds, "{lang} {dutch}");
            assert_eq!(time.end_epoch_seconds, en_time.end_epoch_seconds, "{lang} {dutch}");
            if english.starts_with("since ") {
                assert_eq!(time.kind, en_time.kind, "{lang} {dutch}");
            }
        }
    }
    let july_20 = DateTime::parse("2026-07-20T00:00:00").unwrap().local_seconds();
    assert_eq!(bounds("nl", "vanaf maandag"), (Some(july_20), None));
    let july_1_2026 = DateTime::parse("2026-07-01T00:00:00").unwrap().local_seconds();
    assert_eq!(bounds("nl", "vanaf 1 juli 2026"), (Some(july_1_2026), None));
    assert_eq!(bounds("nl", "vanaf 15:00"), (Some(54_000), None));
}

#[test]
fn dutch_niet_later_dan_keeps_the_named_day_and_clock_in() {
    let july_18 = DateTime::parse("2026-07-18T00:00:00").unwrap().local_seconds();
    let (_, _, en_op, en_fri) = single_temporal("en", "no later than friday");
    assert_eq!(en_op, QueryComparisonOp::Lt);
    assert_eq!(en_fri.end_epoch_seconds, Some(july_18));
    for lang in ["nl", "nld"] {
        let (surface, _, op, time) = single_temporal(lang, "niet later dan vrijdag");
        assert_eq!(surface, "niet later dan vrijdag", "{lang}");
        assert_eq!(op, QueryComparisonOp::Lt, "{lang}");
        assert_eq!(time.start_epoch_seconds, None, "{lang}");
        assert_eq!(time.end_epoch_seconds, Some(july_18), "{lang}");

        let (_, _, clock_op, clock_time) = single_temporal(lang, "niet later dan 15:00");
        assert_eq!(clock_op, QueryComparisonOp::Lte, "{lang}");
        assert_eq!(clock_time.start_epoch_seconds, None, "{lang}");
        assert_eq!(clock_time.end_epoch_seconds, Some(54_000), "{lang}");
        assert!(clock_time.end_inclusive, "{lang}");

        let (_, _, year_op, year_time) = single_temporal(lang, "niet later dan 2026");
        let jan_2027 = DateTime::parse("2027-01-01T00:00:00").unwrap().local_seconds();
        assert_eq!(year_op, QueryComparisonOp::Lt, "{lang}");
        assert_eq!(year_time.end_epoch_seconds, Some(jan_2027), "{lang}");
    }
}

#[test]
fn dutch_in_de_morgen_reads_as_morning_and_bare_morgen_as_tomorrow() {
    let (_, _, en_op, en_morning) = single_temporal("en", "in the morning");
    let july_15 = DateTime::parse("2026-07-15T00:00:00").unwrap().local_seconds();
    for lang in ["nl", "nld"] {
        for phrase in ["in de morgen", "in de ochtend", "'s morgens"] {
            let (surface, _, op, time) = single_temporal(lang, phrase);
            assert_eq!(surface, phrase, "{lang} {phrase}");
            assert_eq!(op, en_op, "{lang} {phrase}");
            assert_eq!(time.value_text, "TMO", "{lang} {phrase}");
            assert_eq!(time.start_epoch_seconds, en_morning.start_epoch_seconds, "{lang} {phrase}");
            assert_eq!(time.end_epoch_seconds, en_morning.end_epoch_seconds, "{lang} {phrase}");
        }
        let (surface, _, op, tomorrow) = single_temporal(lang, "morgen");
        assert_eq!(surface, "morgen", "{lang}");
        assert_eq!(op, QueryComparisonOp::Range, "{lang}");
        assert_eq!(tomorrow.start_epoch_seconds, Some(july_15), "{lang}");
        assert_eq!(tomorrow.end_epoch_seconds, Some(july_15 + 86_400), "{lang}");
        assert_eq!(tomorrow.origin, Origin::Relative, "{lang}");
    }
}

#[test]
fn dutch_voor_de_nacht_takes_no_before_relation_while_dated_voor_does() {
    let (_, _, en_op, en_night) = single_temporal("en", "room for the night");
    let july_17 = DateTime::parse("2026-07-17T00:00:00").unwrap().local_seconds();
    for lang in ["nl", "nld"] {
        let (surface, _, op, time) = single_temporal(lang, "kamer voor de nacht");
        assert_eq!(surface, "de nacht", "{lang}");
        assert_eq!(op, en_op, "{lang}");
        assert_eq!(time.modifier.relation, Relation::None, "{lang}");
        assert_eq!(time.start_epoch_seconds, en_night.start_epoch_seconds, "{lang}");
        assert_eq!(time.end_epoch_seconds, en_night.end_epoch_seconds, "{lang}");

        let (_, _, fri_op, fri_time) = single_temporal(lang, "voor vrijdag");
        assert_eq!(fri_op, QueryComparisonOp::Lt, "{lang}");
        assert_eq!(fri_time.modifier.relation, Relation::Before, "{lang}");
        assert_eq!(fri_time.end_epoch_seconds, Some(july_17), "{lang}");

        let (_, _, clk_op, clk_time) = single_temporal(lang, "voor 15:00");
        assert_eq!(clk_op, QueryComparisonOp::Lt, "{lang}");
        assert_eq!(clk_time.modifier.relation, Relation::Before, "{lang}");
        assert_eq!(clk_time.end_epoch_seconds, Some(54_000), "{lang}");

        let (_, _, en_jul_op, en_jul) = single_temporal("en", "before july 1");
        let (_, _, jul_op, jul_time) = single_temporal(lang, "voor 1 juli");
        assert_eq!(jul_op, en_jul_op, "{lang}");
        assert_eq!(jul_time.modifier.relation, Relation::Before, "{lang}");
        assert_eq!(jul_time.start_epoch_seconds, en_jul.start_epoch_seconds, "{lang}");
        assert_eq!(jul_time.end_epoch_seconds, en_jul.end_epoch_seconds, "{lang}");
    }
}

#[test]
fn dutch_vanaf_accepts_an_opening_hour_or_an_hour_range() {
    for lang in ["nl", "nld"] {
        let (surface, free_text, op, time) = single_temporal(lang, "open vanaf 10");
        assert_eq!((surface.as_str(), free_text.as_str()), ("vanaf 10", "open"));
        assert_eq!((op, time.modifier.relation), (QueryComparisonOp::Gte, Relation::Since));
        assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (Some(36_000), None));
        let (surface, free_text, op, time) = single_temporal(lang, "vanaf 10 tot 12");
        assert_eq!((surface.as_str(), free_text.as_str()), ("vanaf 10 tot 12", ""));
        assert_eq!(op, QueryComparisonOp::Range);
        assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), (Some(36_000), Some(43_200)));
        assert_eq!(time.duration_ms, Some(7_200_000));
    }
}

/// A glyph glued to a priced whole before a Dutch unit reads as the bare
/// glued form does: the whole 5.5-unit shift, in both query APIs. A
/// spaced glyph after a price keeps its split reading instead.
#[test]
fn dutch_glued_fraction_after_a_price_sign_reads_the_whole_shift() {
    use turbo_query::{FilterKind, QueryAnalysisProfile};
    let reference = Date::new(2026, 7, 14).unwrap();
    let plan_api =
        OnePassQueryAnalyzer::builder().with_default_language("nl").with_reference_date(reference).build().unwrap();
    let profile_api =
        QueryAnalysisProfile::builder().with_default_language("nl").with_reference_date(reference).build().unwrap();
    let local = |s: &str| DateTime::parse(s).unwrap().local_seconds();
    let uur = (Some(local("2026-07-13T18:30:00")), Some(local("2026-07-13T19:30:00")));
    let dag = (Some(local("2026-07-08T12:00:00")), Some(local("2026-07-08T13:00:00")));
    for (query, surface, value, bounds) in [
        ("5½ uur geleden", "5½ uur geleden", "2026-07-13T18:30:00", uur),
        ("€5½ uur geleden", "5½ uur geleden", "2026-07-13T18:30:00", uur),
        ("$5½ uur geleden", "5½ uur geleden", "2026-07-13T18:30:00", uur),
        ("5½ dag geleden", "5½ dag geleden", "2026-07-08T12:00:00", dag),
        ("€5½ dag geleden", "5½ dag geleden", "2026-07-08T12:00:00", dag),
        ("€5½ dagen geleden", "5½ dagen geleden", "2026-07-08T12:00:00", dag),
        (
            "€5½ minuten geleden",
            "5½ minuten geleden",
            "2026-07-13T23:54:30",
            (Some(local("2026-07-13T23:54:30")), Some(local("2026-07-13T23:55:30"))),
        ),
        (
            "5½ weken geleden",
            "5½ weken geleden",
            "2026-06-05T12:00:00",
            (Some(local("2026-06-05T12:00:00")), Some(local("2026-06-05T13:00:00"))),
        ),
        (
            "$5½ weken geleden",
            "5½ weken geleden",
            "2026-06-05T12:00:00",
            (Some(local("2026-06-05T12:00:00")), Some(local("2026-06-05T13:00:00"))),
        ),
    ] {
        let plan = plan_api.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("plan {query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("plan {query}: {filter:?}") };
        assert_eq!(filter.surface, surface, "plan {query}");
        assert_eq!(time.value_text, value, "plan {query}");
        assert_eq!((time.start_epoch_seconds, time.end_epoch_seconds), bounds, "plan {query}");
        assert_eq!(plan.free_text, "", "plan {query}");
        let analysis = profile_api.analyze(query).unwrap();
        let [filter] = analysis.filters.as_slice() else { panic!("profile {query}: {:?}", analysis.filters) };
        let FilterKind::Temporal(time) = &filter.kind else { panic!("profile {query}: {filter:?}") };
        assert_eq!((filter.surface.as_str(), time.value_text.as_str()), (surface, value), "profile {query}");
        assert_eq!(analysis.free_text, "", "profile {query}");
    }
    for query in ["5½ uur", "€5½ uur"] {
        let plan = plan_api.analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("plan {query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("plan {query}: {filter:?}") };
        assert_eq!((filter.surface.as_str(), time.value_text.as_str()), ("5½ uur", "PT5.5H"), "plan {query}");
        assert_eq!(time.duration_ms, Some(19_800_000), "plan {query}");
        let analysis = profile_api.analyze(query).unwrap();
        let [filter] = analysis.filters.as_slice() else { panic!("profile {query}: {:?}", analysis.filters) };
        let FilterKind::Temporal(time) = &filter.kind else { panic!("profile {query}: {filter:?}") };
        assert_eq!((filter.surface.as_str(), time.value_text.as_str()), ("5½ uur", "PT5.5H"), "profile {query}");
    }
    // Spaced controls: the price is closed before a separate fraction.
    for (query, surface, value) in [
        ("€5 ½ uur geleden", "½ uur geleden", "2026-07-13T23:30:00"),
        ("€5 ½ dag geleden", "½ dag geleden", "2026-07-13T12:00:00"),
    ] {
        let plan = plan_api.analyze(query).unwrap();
        let [price, shift] = plan.filters.as_slice() else { panic!("plan {query}: {:?}", plan.filters) };
        assert!(matches!(price.payload, StructuredFilterPayload::Money { amount_f64: 5.0, .. }), "plan {query}");
        let StructuredFilterPayload::Temporal(time) = &shift.payload else { panic!("plan {query}: {shift:?}") };
        assert_eq!((shift.surface.as_str(), time.value_text.as_str()), (surface, value), "plan {query}");
        assert_eq!(plan.free_text, "", "plan {query}");
        let analysis = profile_api.analyze(query).unwrap();
        assert_eq!(analysis.filters.len(), 2, "profile {query}: {:?}", analysis.filters);
        assert!(matches!(analysis.filters[0].kind, FilterKind::Money(_)), "profile {query}");
        assert_eq!(analysis.free_text, "", "profile {query}");
    }
}
