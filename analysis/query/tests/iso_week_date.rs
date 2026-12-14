//! An ISO week date in a query filters on that week: a sign before it
//! binds at the week's edges, never at its year's.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer() -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder().with_reference_date(Date::new(2026, 7, 14).unwrap()).build().unwrap()
}

fn filter(query: &str) -> (String, QueryComparisonOp, Option<i64>, Option<i64>) {
    let plan = analyzer().analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
    assert!(plan.residual_terms.is_empty(), "{query}: {:?}", plan.residual_terms);
    (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
}

#[test]
fn iso_week_dates_filter_on_the_week() {
    for (query, op, start, end) in [
        ("2026-W29", QueryComparisonOp::Range, Some("2026-07-13T00:00"), Some("2026-07-20T00:00")),
        ("> 2026-W29", QueryComparisonOp::Gte, Some("2026-07-20T00:00"), None),
        (">= 2026-W29", QueryComparisonOp::Gte, Some("2026-07-13T00:00"), None),
        ("< 2026-W29", QueryComparisonOp::Lt, None, Some("2026-07-13T00:00")),
        ("<= 2026-W29", QueryComparisonOp::Lt, None, Some("2026-07-20T00:00")),
        ("2026-W29-2", QueryComparisonOp::Range, Some("2026-07-14T00:00"), Some("2026-07-15T00:00")),
        ("> 2026-W29-2", QueryComparisonOp::Gte, Some("2026-07-15T00:00"), None),
    ] {
        assert_eq!(filter(query), (query.to_owned(), op, start.map(local), end.map(local)), "{query}");
    }
}

#[test]
fn a_plain_year_still_filters_on_the_year() {
    assert_eq!(
        filter("2026"),
        ("2026".to_owned(), QueryComparisonOp::Range, Some(local("2026-01-01T00:00")), Some(local("2027-01-01T00:00")))
    );
    assert_eq!(filter("> 2026"), ("> 2026".to_owned(), QueryComparisonOp::Gte, Some(local("2027-01-01T00:00")), None));
}

#[test]
fn a_week_no_year_has_makes_no_filter() {
    for query in ["2026-W54", "> 2026-W54"] {
        let plan = analyzer().analyze(query).unwrap();
        assert_eq!(plan.filters.len(), 0, "{query}: {:?}", plan.filters);
    }
}

/// A glued weekday tail of any length belongs to the weekday form, so an
/// invalid one (`-02`) filters on no week.
#[test]
fn an_invalid_weekday_tail_filters_on_no_week() {
    for query in ["2026-W29-02", "> 2026-W29-02", "2026-W29-8"] {
        let plan = analyzer().analyze(query).unwrap();
        let weeks: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((f.surface.clone(), t.start_epoch_seconds)),
                _ => None,
            })
            .filter(|(_, start)| *start == Some(local("2026-07-13T00:00")) || *start == Some(local("2026-07-20T00:00")))
            .collect();
        assert!(weeks.is_empty(), "{query}: {weeks:?}");
    }
}

#[test]
fn a_dutch_iso_weekday_filter_has_absolute_origin() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let query = "2026-W29-2";
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, query);
    assert_eq!(time.origin, turbo_analysis_layers::Origin::Absolute);
    assert_eq!(time.start_epoch_seconds, Some(local("2026-07-14T00:00")));
    assert_eq!(time.end_epoch_seconds, Some(local("2026-07-15T00:00")));
}

#[test]
fn dutch_query_applies_the_sign_to_the_week() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("nl")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let query = "> 2026-W29";
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(time) = &filter.payload else { panic!("{filter:?}") };
    assert_eq!(filter.surface, query);
    assert_eq!(filter.comparison, QueryComparisonOp::Gte);
    assert_eq!(time.start_epoch_seconds, Some(local("2026-07-20T00:00")));
    assert_eq!(time.end_epoch_seconds, None);
}

/// A number counted by the unit after it is no week number: `end of the
/// week 3 days from today` filters on this week's end and on the day
/// three days on, with no ISO week 3 and nothing left over (#3893).
#[test]
fn a_counted_unit_after_the_week_is_no_week_number() {
    use QueryComparisonOp::Range;
    for query in ["end of the week 3 days from today", "the week 3 days from today"] {
        let plan = analyzer().analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        let week_start = if query.starts_with("end") { "2026-07-16T00:00" } else { "2026-07-13T00:00" };
        let week = &query[..query.find(" 3").unwrap()];
        assert_eq!(
            got,
            [
                (week, Range, Some(local(week_start)), Some(local("2026-07-20T00:00"))),
                ("3 days from today", Range, Some(local("2026-07-17T00:00")), Some(local("2026-07-18T00:00"))),
            ],
            "{query}"
        );
        assert_eq!(plan.free_text, "", "{query}");
    }
    let dutch = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("nl")
        .build()
        .unwrap();
    let plan = dutch.analyze("de week 3 dagen vanaf vandaag").unwrap();
    let got: Vec<_> = plan
        .filters
        .iter()
        .map(|f| {
            let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{f:?}") };
            (f.surface.as_str(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    assert_eq!(
        got,
        [
            ("de week", Range, Some(local("2026-07-13T00:00")), Some(local("2026-07-20T00:00"))),
            ("3 dagen vanaf vandaag", Range, Some(local("2026-07-17T00:00")), Some(local("2026-07-18T00:00"))),
        ]
    );
    assert_eq!(plan.free_text, "");
}

/// A unit with no move after it leaves the number to the week: the query
/// still filters on ISO week 3, and the words after it stay free text.
#[test]
fn a_unit_with_no_move_after_it_keeps_the_week_filter() {
    for (query, surface, free_text) in [
        ("week 3 day 2", "week 3", "day 2"),
        ("week 3 business report", "week 3", "business report"),
        ("week 3\n\ndays", "week 3", "days"),
    ] {
        let plan = analyzer().analyze(query).unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{query}: {:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
        assert_eq!(
            (filter.surface.as_str(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
            (surface, QueryComparisonOp::Range, Some(local("2026-01-12T00:00")), Some(local("2026-01-19T00:00"))),
            "{query}"
        );
        assert_eq!(plan.free_text, free_text, "{query}");
    }
}

/// A move after the unit that names no date leaves the number to the week:
/// the query still filters on ISO week 3, and the unit stays free text. A
/// moved date (`3 days from today`) still takes the number.
#[test]
fn a_move_that_names_no_date_keeps_the_week_filter() {
    let week_3 = (QueryComparisonOp::Range, Some(local("2026-01-12T00:00")), Some(local("2026-01-19T00:00")));
    for (language, query, surfaces, free_text) in [
        ("en", "week 3 days from the list", &["week 3"][..], "days list"),
        ("en", "week 3 days after the meeting", &["week 3"], "days meeting"),
        ("en", "week 3 days before lunch", &["week 3", "before lunch"], "days"),
        ("es", "semana 3 días desde la lista", &["semana 3"], "días lista"),
        ("en", "week 3 days from today", &["3 days from today"], "week"),
    ] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .with_default_language(language)
            .build()
            .unwrap();
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
        assert_eq!(got, surfaces, "{query}");
        assert_eq!(plan.free_text, free_text, "{query}");
        let StructuredFilterPayload::Temporal(t) = &plan.filters[0].payload else { panic!("{query}: {plan:?}") };
        let first = (plan.filters[0].comparison, t.start_epoch_seconds, t.end_epoch_seconds);
        if surfaces[0].contains("week") || surfaces[0].contains("semana") {
            assert_eq!(first, week_3, "{query}");
        } else {
            let day = (QueryComparisonOp::Range, Some(local("2026-07-17T00:00")), Some(local("2026-07-18T00:00")));
            assert_eq!(first, day, "{query}");
        }
    }
}
