//! Spanish `en punto` must stay in the query time window so a following part
//! of the day (`de la tarde`) or an `entre ... y ...` clock range reaches the
//! grammar with the same reading as whole-text analysis.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{Date, DateTime};
use turbo_grammar::TimeAnnotator;
use turbo_query::{OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn filters(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn en_punto_keeps_part_of_day_and_clock_ranges_in_the_window() {
    let ref_date = Date::new(2026, 7, 14).unwrap();
    let reference = DateTime::midnight(ref_date);
    let grammar = TimeAnnotator::spanish().with_inclusive_end_day().with_reference(reference);
    let analyzer =
        OnePassQueryAnalyzer::builder().with_default_language("es").with_reference_date(ref_date).build().unwrap();

    for query in [
        "lunes a las 3 en punto de la tarde",
        "lunes desde las 3 en punto de la tarde",
        "lunes hasta las 3 en punto de la tarde",
        "vuelos del lunes a las 3 en punto de la tarde a Madrid",
        "entre las 3 en punto y las 5 en punto del lunes",
        "lunes a las tres en punto de la tarde",
        "a las 3 en punto de la tarde",
    ] {
        let found = grammar.find(query, ViewId::SOURCE, Some(reference));
        let expected_surfaces: Vec<&str> = found.spans.iter().map(|(_, s)| &query[s.range()]).collect();
        assert!(!expected_surfaces.is_empty(), "grammar should match {query}");
        let rows = filters(&analyzer, query);
        let actual_surfaces: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(actual_surfaces, expected_surfaces, "{query}: {rows:?}");
    }

    assert_eq!(
        filters(&analyzer, "lunes a las 3 en punto de la tarde"),
        vec![(
            "lunes a las 3 en punto de la tarde".into(),
            QueryComparisonOp::Range,
            local("2026-07-20T15:00"),
            local("2026-07-20T16:00"),
        )]
    );
    assert_eq!(
        filters(&analyzer, "lunes desde las 3 en punto de la tarde"),
        vec![(
            "lunes desde las 3 en punto de la tarde".into(),
            QueryComparisonOp::Gte,
            local("2026-07-20T15:00"),
            None,
        )]
    );
    assert_eq!(
        filters(&analyzer, "lunes hasta las 3 en punto de la tarde"),
        vec![
            ("lunes hasta las 3 en punto de la tarde".into(), QueryComparisonOp::Lt, None, local("2026-07-20T15:00"),)
        ]
    );
    assert_eq!(
        filters(&analyzer, "vuelos del lunes a las 3 en punto de la tarde a Madrid"),
        vec![(
            "lunes a las 3 en punto de la tarde".into(),
            QueryComparisonOp::Range,
            local("2026-07-20T15:00"),
            local("2026-07-20T16:00"),
        )]
    );
    assert_eq!(
        filters(&analyzer, "entre las 3 en punto y las 5 en punto del lunes"),
        vec![(
            "entre las 3 en punto y las 5 en punto del lunes".into(),
            QueryComparisonOp::Range,
            local("2026-07-20T03:00"),
            local("2026-07-20T05:00"),
        )]
    );
}

#[test]
fn non_clock_punto_phrases_produce_no_temporal_filter() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    for query in ["punto de vista", "en punto de mira", "puesta en punto", "3 puntos"] {
        assert!(filters(&analyzer, query).is_empty(), "{query}");
    }
}
