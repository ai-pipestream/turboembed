//! `between the 1st and the 3rd in july` is one range of days, as
//! `between the 1st and the 3rd of july` and `from the 1st to the 3rd in
//! july` are: the month after `in` dates both days. It used to leave a
//! filter on the whole month and the two days as free text.

use turbo_analysis::ViewId;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload, TimeKind};

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each temporal filter as (surface, comparison, start, end), after
/// checking that no two filter spans overlap, with the free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    for (i, a) in plan.filters.iter().enumerate() {
        for b in &plan.filters[i + 1..] {
            assert!(a.span.end <= b.span.start || b.span.end <= a.span.start, "{query}: {a:?} overlaps {b:?}");
        }
    }
    let rows = plan
        .filters
        .iter()
        .filter_map(|f| match &f.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

/// The document grammar's mentions as (surface, kind, first day, last day).
fn mentions(text: &str) -> Vec<(String, TimeKind, Option<i64>, Option<i64>)> {
    let times = TimeAnnotator::english().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    times
        .spans
        .iter()
        .map(|(ix, span)| {
            let t = times.get(ix);
            (text[span.range()].to_owned(), t.kind, t.start, t.end)
        })
        .collect()
}

/// One range over the whole of `surface` in every query language, and
/// one document mention whose last day is the day before `end`.
fn one_range(query: &str, surface: &str, free: &str, start: &str, end: &str) {
    let row = (surface.to_owned(), QueryComparisonOp::Range, Some(day(start)), Some(day(end)));
    for language in ["en", "es", "nl"] {
        assert_eq!(rows(&analyzer(language), query), (vec![row.clone()], free.to_owned()), "{language} {query}");
    }
    assert_eq!(
        mentions(query),
        [(surface.to_owned(), TimeKind::DateRange, Some(day(start)), Some(day(end) - 86_400))],
        "{query}"
    );
}

#[test]
fn between_two_days_in_a_month_is_one_range() {
    for (query, start, end) in [
        ("between the 1st and the 3rd in july", "2026-07-01", "2026-07-04"),
        ("between 1st and 3rd in july", "2026-07-01", "2026-07-04"),
        ("between the 1st and 3rd in july", "2026-07-01", "2026-07-04"),
        ("between 1st and the 3rd in july", "2026-07-01", "2026-07-04"),
        ("between 1 and 3 in july", "2026-07-01", "2026-07-04"),
        ("between the first and the third in july", "2026-07-01", "2026-07-04"),
        ("between the 10th and the 15th in august", "2026-08-10", "2026-08-16"),
        ("between the 1st and the 31st in december", "2026-12-01", "2027-01-01"),
        ("between the 27th and the 28th in february", "2026-02-27", "2026-03-01"),
        ("between the 3rd and the 3rd in july", "2026-07-03", "2026-07-04"),
        ("Between The 1st And The 3rd In July", "2026-07-01", "2026-07-04"),
        ("BETWEEN THE 1ST AND THE 3RD IN JULY", "2026-07-01", "2026-07-04"),
        // A year or a relative month after `in` dates the days too.
        ("between the 1st and the 3rd in july 2027", "2027-07-01", "2027-07-04"),
        ("between the 1st and the 3rd in july, 2027", "2027-07-01", "2027-07-04"),
        ("between the 1st and the 3rd in next month", "2026-08-01", "2026-08-04"),
        ("between the 1st and the 3rd in jul", "2026-07-01", "2026-07-04"),
    ] {
        one_range(query, query, "", start, end);
    }
    one_range(
        "notes between the 1st and the 3rd in july please",
        "between the 1st and the 3rd in july",
        "notes please",
        "2026-07-01",
        "2026-07-04",
    );
}

#[test]
fn the_in_form_reads_as_the_of_form() {
    let english = analyzer("en");
    for (first, last, month) in [("1st", "3rd", "july"), ("2nd", "9th", "may"), ("20th", "30th", "november")] {
        let of = rows(&english, &format!("between the {first} and the {last} of {month}"));
        let within = rows(&english, &format!("between the {first} and the {last} in {month}"));
        assert_eq!(of.0.len(), 1, "{of:?}");
        assert_eq!((within.0[0].1, within.0[0].2, within.0[0].3), (of.0[0].1, of.0[0].2, of.0[0].3), "{month}");
        assert_eq!(within.1, of.1);
    }
}

#[test]
fn days_that_make_no_range_make_none_with_in() {
    let english = analyzer("en");
    // Descending days and a day the month lacks give no day range, as
    // with `of`.
    for query in ["between the 28th and the 3rd in july", "between the 1st and the 31st in june"] {
        let (found, _) = rows(&english, query);
        assert!(found.is_empty(), "{query}: {found:?}");
        assert_eq!(found, rows(&english, &query.replace(" in ", " of ")).0, "{query}");
    }
    // No month after `in`: the phrase is no day range.
    for (query, surface) in
        [("between the 1st and the 3rd in 2027", "in 2027"), ("between 2 and 4 people in july", "in july")]
    {
        let (found, _) = rows(&english, query);
        assert_eq!(found.len(), 1, "{query}: {found:?}");
        assert_eq!(found[0].0, surface, "{query}");
    }
    let (found, free) = rows(&english, "between the 1st and the 3rd in berlin");
    assert!(found.is_empty(), "{found:?}");
    assert_eq!(free, "1st 3rd");
    // A time after the range is its own filter.
    let (found, free) = rows(&english, "between the 1st and the 3rd in july at 9am");
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!(
        found[0],
        (
            "between the 1st and the 3rd in july".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2026-07-01")),
            Some(day("2026-07-04"))
        )
    );
    assert_eq!((found[1].0.as_str(), free.as_str()), ("9am", ""));
}
