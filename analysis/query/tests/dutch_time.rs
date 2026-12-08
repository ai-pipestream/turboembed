use turbo_analysis_layers::Origin;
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
