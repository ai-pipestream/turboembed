//! A query filter's origin follows the grammar's dependence on the reference date.
use turbo_analysis_layers::Origin;
use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn analyzer(language: &str, month: u8, day: u8) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, month, day).unwrap())
        .build()
        .unwrap()
}

fn bounds(analyzer: &OnePassQueryAnalyzer, query: &str, expected: Origin) -> (i64, i64) {
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert_eq!(t.origin, expected, "{query}");
    (t.start_epoch_seconds.unwrap(), t.end_epoch_seconds.unwrap())
}

#[test]
fn relative_periods_and_weekdays_follow_the_reference() {
    for (language, queries) in [
        ("en", &["previous week", "following friday", "upcoming friday", "friday", "today", "tomorrow"][..]),
        ("es", &["el viernes", "la semana anterior", "dentro de 3 días", "mañana"]),
    ] {
        let first = analyzer(language, 7, 14);
        let second = analyzer(language, 7, 23);
        for query in queries {
            let (start, end) = bounds(&first, query, Origin::Relative);
            let (later_start, later_end) = bounds(&second, query, Origin::Relative);
            assert!(start < later_start && end < later_end, "{language} {query}");
        }
    }
}

#[test]
fn month_and_year_qualifiers_distinguish_relative_from_fixed_periods() {
    let first = analyzer("en", 7, 14);
    let second = analyzer("en", 8, 14);
    for query in ["prior month", "current month"] {
        let (start, end) = bounds(&first, query, Origin::Relative);
        let (later_start, later_end) = bounds(&second, query, Origin::Relative);
        assert!(start < later_start && end < later_end, "{query}");
    }
    for query in ["2026-03-12", "en 2025"] {
        let a = analyzer("es", 7, 14);
        let b = analyzer("es", 8, 14);
        assert_eq!(bounds(&a, query, Origin::Absolute), bounds(&b, query, Origin::Absolute), "{query}");
    }
    for query in ["2026-03-12", "in 2025", "12/03/1985", "2026-07-14T15:00"] {
        assert_eq!(bounds(&first, query, Origin::Absolute), bounds(&second, query, Origin::Absolute), "{query}");
    }
}

#[test]
fn each_window_marks_only_its_own_relative_mentions_without_an_anchor() {
    use turbo_analysis::Key;
    use turbo_analysis_layers::Times;
    use turbo_query::QueryAnalysisProfile;

    let profile = QueryAnalysisProfile::new();
    for (language, text, expected) in [
        ("", "café <tomorrow/release/2016>", "tomorrow"),
        ("", "café <td>friday</td> 2019", "friday"),
        ("es", "fecha <el lunes> 2026-07-14T15:00", "lunes"),
        ("es", "café mañana", "mañana"),
        ("es", r#"<td class="c 5">el lunes</td>"#, "lunes"),
        ("", r#"<td class="c 5">friday</td>"#, "friday"),
    ] {
        let (doc, _) = profile.analyze_document(text).unwrap();
        let times = doc.get_key(&Key::<Times>::named(language)).unwrap();
        assert_eq!(times.flags.iter().filter(|f| f.relative).count(), 1, "{text}");
        let mut found = false;
        for (ix, span) in times.spans.iter() {
            let marked = times.get(ix).relative;
            assert_eq!(marked, &text[span.range()] == expected, "{text}");
            if marked {
                assert_eq!(times.get(ix).start, None, "{text}");
                found = true;
            }
        }
        assert!(found, "{text}");
    }
}

#[test]
fn a_tagged_weekday_and_fixed_year_keep_distinct_origins_and_offsets() {
    let query = "café <td>friday</td> 2019";
    let plan = analyzer("en", 7, 14).analyze(query).unwrap();
    let rows: Vec<_> = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
            assert_eq!(&query[filter.span.range()], filter.surface);
            (filter.span.range(), t.origin)
        })
        .collect();
    assert_eq!(rows, [(10..16, Origin::Relative), (22..26, Origin::Absolute)]);
}
