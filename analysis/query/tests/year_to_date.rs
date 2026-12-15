//! `year to date` reads as one filter from January 1 to the reference
//! date in the query path, as the grammar annotator reads it, with or
//! without its article. A length starting from either form starts on
//! January 1 and covers the whole phrase, with nothing left in free
//! text. Reference: Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, OnePassQueryPlan, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("en")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>);

fn temporal(plan: &OnePassQueryPlan, query: &str) -> Vec<Row> {
    plan.filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
            assert_eq!(&query[f.span.range()], f.surface, "{query}");
            (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
        })
        .collect()
}

#[test]
fn year_to_date_is_one_filter_from_january_first() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let (start, end) = (local("2026-01-01T00:00"), local("2026-07-15T00:00"));
    for (query, surface) in [("year to date", "year to date"), ("the year to date", "year to date")] {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(
            temporal(&plan, query),
            vec![(surface.to_owned(), Range, Some(start), Some(end), Some((end - start) * 1_000))],
            "{query}: {:?}",
            plan.filters
        );
        assert_eq!(plan.free_text, "", "{query}");
    }
}

#[test]
fn a_length_starting_year_to_date_starts_on_january_first() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let query = "2 weeks starting year to date";
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(
        temporal(&plan, query),
        vec![(
            query.to_owned(),
            Range,
            Some(local("2026-01-01T00:00")),
            Some(local("2026-01-15T00:00")),
            Some(14 * 24 * 3_600 * 1_000),
        )],
        "{:?}",
        plan.filters
    );
    assert_eq!(plan.free_text, "", "{:?}", plan.filters);
}

#[test]
fn a_length_starting_the_year_to_date_keeps_the_phrase() {
    use QueryComparisonOp::{Lt, Range};
    let analyzer = analyzer();
    let query = "2 weeks starting the year to date";
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(
        temporal(&plan, query),
        vec![
            (
                "2 weeks starting the year".to_owned(),
                Range,
                Some(local("2026-01-01T00:00")),
                Some(local("2026-01-15T00:00")),
                Some(14 * 24 * 3_600 * 1_000),
            ),
            ("to date".to_owned(), Lt, None, Some(local("2026-07-14T00:00")), None),
        ],
        "{query}: {:?}",
        plan.filters
    );
    assert_eq!(plan.free_text, "", "{query}: {:?}", plan.filters);
}
