//! `to date` ranges in the query path: a bare period (`month to date`),
//! a named one (`May to date`, `2025 to date`, `last month to date`)
//! and a lower bound (`since May to date`, `after 2024 to date`) all read
//! from the period's first day up to and including the reference day, as
//! `year to date` and `from May to date` do. A length starting on `the
//! year to date` covers the whole phrase, and one starting on a numbered
//! year starts on January 1. Reference: Tuesday 2026-07-14.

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

fn closed(query: &str, surface: &str, start: &str, free: &str) {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let plan = analyzer.analyze(query).unwrap();
    let (s, e) = (local(start), local("2026-07-15T00:00"));
    assert_eq!(
        temporal(&plan, query),
        vec![(surface.to_owned(), Range, Some(s), Some(e), Some((e - s) * 1_000))],
        "{query}: {:?}",
        plan.filters
    );
    assert_eq!(plan.free_text, free, "{query}");
}

#[test]
fn period_to_date_reads_from_the_period_first_day() {
    closed("year to date", "year to date", "2026-01-01T00:00", "");
    closed("the year to date", "year to date", "2026-01-01T00:00", "");
    closed("month to date", "month to date", "2026-07-01T00:00", "");
    closed("week to date sales", "week to date", "2026-07-13T00:00", "sales");
    closed("quarter to date revenue", "quarter to date", "2026-07-01T00:00", "revenue");
}

#[test]
fn named_period_to_date_reads_from_its_first_day() {
    closed("May to date", "May to date", "2026-05-01T00:00", "");
    closed("January to date", "January to date", "2026-01-01T00:00", "");
    closed("from May to date", "from May to date", "2026-05-01T00:00", "");
    closed("2025 to date", "2025 to date", "2025-01-01T00:00", "");
    closed("last month to date", "last month to date", "2026-06-01T00:00", "");
}

#[test]
fn lower_bound_to_date_closes_the_range() {
    closed("since May to date", "since May to date", "2026-05-01T00:00", "");
    closed("since 2024 to date", "since 2024 to date", "2024-01-01T00:00", "");
    closed("after 2024 to date", "after 2024 to date", "2025-01-01T00:00", "");
}

/// A month, or a day of one, that is still ahead in the reference year
/// starts the year before. A month that has begun and the reference
/// day itself stay in the reference year.
#[test]
fn a_month_still_ahead_starts_the_year_before() {
    closed("November to date", "November to date", "2025-11-01T00:00", "");
    closed("sales November to date", "November to date", "2025-11-01T00:00", "sales");
    closed("from November to date", "from November to date", "2025-11-01T00:00", "");
    closed("since December to date", "since December to date", "2025-12-01T00:00", "");
    closed("August 5 to date", "August 5 to date", "2025-08-05T00:00", "");
    closed("July 15 to date", "July 15 to date", "2025-07-15T00:00", "");
    closed("July 14 to date", "July 14 to date", "2026-07-14T00:00", "");
    closed("July to date", "July to date", "2026-07-01T00:00", "");
}

/// `date` is a time word only as the end of `to date`: a search for
/// the words `current date` or `due date` reads no day.
#[test]
fn date_after_another_word_stays_a_search_word() {
    for language in ["en", "es", "nl"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for query in [
            "current date",
            "current date format",
            "sql current date",
            "excel current date formula",
            "how to get current date in python",
            "what is the current date",
            "before current date",
            "due date",
            "the date",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            assert!(plan.filters.is_empty(), "{language} {query}: {:?}", plan.filters);
            assert!(plan.free_text.split_whitespace().any(|w| w == "date"), "{language} {query}: {:?}", plan.free_text);
        }
    }
    // `to` before `date` as a verb reads no bound either.
    let analyzer = analyzer();
    for query in ["how to date a fossil", "keep software up to date"] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
}

/// A bare `to date` still adds no filter: the words before it read as
/// they do alone, and `date` stays free text.
#[test]
fn a_bare_to_date_adds_no_bound() {
    let analyzer = analyzer();
    for (query, alone) in [("to date", ""), ("May till date", "May"), ("years to date", "years")] {
        let plan = analyzer.analyze(query).unwrap();
        if alone.is_empty() {
            assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
        } else {
            let twin = analyzer.analyze(alone).unwrap();
            assert_eq!(temporal(&plan, query), temporal(&twin, alone), "{query}");
        }
        assert!(plan.free_text.split_whitespace().any(|w| w == "date"), "{query}: {:?}", plan.free_text);
    }
}

/// A word that picks another year keeps its year, and another kind of
/// year reads nothing: the window hides the kind from the grammar, so
/// the `year to date` filter is dropped here.
#[test]
fn another_year_before_to_date_is_not_the_year_to_date() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    let last = (local("2025-01-01T00:00"), local("2026-01-01T00:00"));
    for (query, surface, (start, end), free) in [
        ("last year to date", "last year", last, "date"),
        ("next year to date", "next year", (local("2027-01-01T00:00"), local("2028-01-01T00:00")), "date"),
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
    for query in [
        "last fiscal year to date",
        "last financial year to date",
        "last tax year to date",
        "last academic year to date",
        "last school year to date",
        "prior calendar year to date",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert!(plan.filters.is_empty(), "{query}: {:?}", plan.filters);
    }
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
    // Another period between the two is no kind of year: both read.
    let query = "last week year to date";
    let plan = analyzer.analyze(query).unwrap();
    let surfaces: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
    assert_eq!(surfaces, ["last week", "year to date"], "{query}");
}

fn nl_analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// `vorig jaar tot op heden` is last year, never the reference year up
/// to today; the plain phrase takes the reference day in.
#[test]
fn dutch_other_year_before_tot_op_heden_keeps_its_year() {
    use QueryComparisonOp::Range;
    let analyzer = nl_analyzer();
    let query = "vorig jaar tot op heden";
    let plan = analyzer.analyze(query).unwrap();
    let (start, end) = (local("2025-01-01T00:00"), local("2026-01-01T00:00"));
    assert_eq!(
        temporal(&plan, query),
        vec![("vorig jaar".to_owned(), Range, Some(start), Some(end), Some((end - start) * 1_000))],
        "{query}: {:?}",
        plan.filters
    );
    let query = "het jaar tot op heden";
    let plan = analyzer.analyze(query).unwrap();
    let (start, end) = (local("2026-01-01T00:00"), local("2026-07-15T00:00"));
    assert_eq!(
        temporal(&plan, query),
        vec![("jaar tot op heden".to_owned(), Range, Some(start), Some(end), Some((end - start) * 1_000))],
        "{query}: {:?}",
        plan.filters
    );
    assert_eq!(plan.free_text, "", "{query}");
}

#[test]
fn a_length_starting_the_year_to_date_covers_the_phrase() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    for query in ["2 weeks starting year to date", "2 weeks starting the year to date"] {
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
            "{query}: {:?}",
            plan.filters
        );
        assert_eq!(plan.free_text, "", "{query}: {:?}", plan.filters);
    }
}

#[test]
fn a_length_starting_a_year_starts_on_january_first() {
    use QueryComparisonOp::Range;
    let analyzer = analyzer();
    // The duration is the nominal length (`P1M` is 30 days), as for any
    // length from a day.
    for (query, start, end, duration_ms) in [
        ("1 month starting 2025", "2025-01-01T00:00", "2025-02-01T00:00", 30 * 24 * 3_600 * 1_000),
        ("3 days starting next year", "2027-01-01T00:00", "2027-01-04T00:00", 3 * 24 * 3_600 * 1_000),
    ] {
        let plan = analyzer.analyze(query).unwrap();
        assert_eq!(
            temporal(&plan, query),
            vec![(query.to_owned(), Range, Some(local(start)), Some(local(end)), Some(duration_ms))],
            "{query}: {:?}",
            plan.filters
        );
        assert_eq!(plan.free_text, "", "{query}: {:?}", plan.filters);
    }
}
