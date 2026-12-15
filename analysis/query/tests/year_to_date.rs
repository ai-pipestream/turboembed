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

/// After its article the length starts on the year, and the bare `to
/// date` behind it adds no bound: it stays free text.
#[test]
fn a_length_starting_the_year_leaves_a_bare_to_date_in_free_text() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let query = "2 weeks starting the year to date";
    let plan = analyzer.analyze(query).unwrap();
    assert_eq!(
        temporal(&plan, query),
        vec![(
            "2 weeks starting the year".to_owned(),
            Range,
            Some(local("2026-01-01T00:00")),
            Some(local("2026-01-15T00:00")),
            Some(14 * 24 * 3_600 * 1_000),
        )],
        "{query}: {:?}",
        plan.filters
    );
    assert_eq!(plan.free_text, "date", "{query}: {:?}", plan.filters);
}

/// A word that picks another year keeps its year: the query is that
/// year, never the reference year up to today.
#[test]
fn a_relative_year_before_to_date_keeps_its_year() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let last = (local("2025-01-01T00:00"), local("2026-01-01T00:00"));
    let next = (local("2027-01-01T00:00"), local("2028-01-01T00:00"));
    for (query, surface, (start, end), free) in [
        ("last year to date", "last year", last, "date"),
        ("prior year to date", "prior year", last, "date"),
        ("previous year to date", "previous year", last, "date"),
        ("sales last year to date", "last year", last, "sales date"),
        ("next year to date", "next year", next, "date"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(
            temporal(&plan, query),
            vec![(surface.to_owned(), Range, Some(start), Some(end), Some((end - start) * 1_000))],
            "{query}: {:?}",
            plan.filters
        );
        assert_eq!(plan.free_text, free, "{query}");
    }
    // With the kind of year between, the window hides the two words
    // from the grammar: the phrase reads nothing, as it did before.
    for query in ["last fiscal year to date", "next school year to date", "prior calendar year to date"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
    // Another period between the two is no kind of year: both read.
    let query = "last week year to date";
    let plan = analyzer.analyze(query).unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["last week", "year to date"], "{query}");
    // The reference year's own forms are the year to date.
    let (start, end) = (local("2026-01-01T00:00"), local("2026-07-15T00:00"));
    for query in ["this year to date", "fiscal year to date", "this fiscal year to date"] {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(
            temporal(&plan, query),
            vec![("year to date".to_owned(), Range, Some(start), Some(end), Some((end - start) * 1_000))],
            "{query}: {:?}",
            plan.filters
        );
    }
}

/// A bare `to date` closes no range in a query. After a month, a period
/// or a bound it adds no filter: the words before it read as they do
/// alone, and `date` stays free text.
#[test]
fn a_bare_to_date_adds_no_bound() {
    let analyzer = analyzer();
    for (query, alone) in [
        ("May to date", "May"),
        ("January to date", "January"),
        ("May till date", "May"),
        ("since May to date", "since May"),
        ("after 2024 to date", "after 2024"),
        ("2025 to date", "2025"),
        ("last month to date", "last month"),
        ("month to date", "month"),
        ("week to date sales", "week sales"),
        ("quarter to date revenue", "quarter revenue"),
        ("years to date", "years"),
    ] {
        let (plan, twin) = (analyzer.analyze(query).unwrap(), analyzer.analyze(alone).unwrap());
        assert_eq!(temporal(&plan, query), temporal(&twin, alone), "{query}");
        assert!(plan.free_text.split_whitespace().any(|w| w == "date"), "{query}: {:?}", plan.free_text);
    }
}

/// `to date` that closes a range with a start is the end of that range,
/// the reference day taken in.
#[test]
fn to_date_closes_a_range_that_has_a_start() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let end = local("2026-07-15T00:00");
    for (query, start) in [
        ("from January to date", "2026-01-01T00:00"),
        ("from May 5 to date", "2026-05-05T00:00"),
        ("from 2024 to date", "2024-01-01T00:00"),
        ("from last year to date", "2025-01-01T00:00"),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let start = local(start);
        assert_eq!(
            temporal(&plan, query),
            vec![(query.to_owned(), Range, Some(start), Some(end), Some((end - start) * 1_000))],
            "{query}: {:?}",
            plan.filters
        );
        assert_eq!(plan.free_text, "", "{query}");
    }
}
