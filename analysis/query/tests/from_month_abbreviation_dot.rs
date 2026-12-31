//! `from jul. 1 to 3` is one range over the whole phrase: a month
//! abbreviation keeps its dot after `from`, as it does without `from`
//! (`jul. 1 to 3`). The dotted form used to leave `from` outside the
//! range, and a query then read it as a lower bound with no end.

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

/// Each temporal filter as (surface, comparison, start, end), with the
/// free text.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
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
fn a_dotted_abbreviation_after_from_is_one_range() {
    for (query, start, end) in [
        ("from jul. 1 to 3", "2026-07-01", "2026-07-04"),
        ("from jul. 1 to 3 2027", "2027-07-01", "2027-07-04"),
        ("from jul. 1st to 3rd", "2026-07-01", "2026-07-04"),
        ("from jul. the 1st to the 3rd, 2027", "2027-07-01", "2027-07-04"),
        ("from Sept. 1 to 3", "2026-09-01", "2026-09-04"),
        ("from sep. 28-30", "2026-09-28", "2026-10-01"),
        ("from jan. 5 through 9 in 2027", "2027-01-05", "2027-01-10"),
        ("from dec. 1 until 5", "2026-12-01", "2026-12-06"),
        ("from feb. 28 to 29 2028", "2028-02-28", "2028-03-01"),
        ("from jul.1 to 3", "2026-07-01", "2026-07-04"),
        ("From Jul. 1 To 3", "2026-07-01", "2026-07-04"),
        ("FROM JUL. 1 TO 3 2027", "2027-07-01", "2027-07-04"),
    ] {
        one_range(query, query, "", start, end);
    }
    one_range("budget from aug. 4 to 9 report", "from aug. 4 to 9", "budget report", "2026-08-04", "2026-08-10");
    one_range("from jul. 1 to 3.", "from jul. 1 to 3", "", "2026-07-01", "2026-07-04");
}

/// Every abbreviation reads with its dot as it does without, apart from
/// the dot in the surface.
#[test]
fn the_dotted_form_reads_as_the_plain_form() {
    let english = analyzer("en");
    let months = ["jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"];
    for month in months {
        for tail in [
            "1 to 3",
            "1 to 3 2027",
            "1st to 3rd",
            "5-9",
            "1 to 3 10:30",
            "1 to 3 20 seats",
            "1 to 3 pm",
            "1 to 3 people",
            "3 to 1",
            "1 to 3 and 5",
        ] {
            let plain = rows(&english, &format!("from {month} {tail}"));
            let dotted = rows(&english, &format!("from {month}. {tail}"));
            let undot = |(found, free): (Vec<Row>, String)| {
                (found.into_iter().map(|r| (r.0.replace(". ", " "), r.1, r.2, r.3)).collect::<Vec<_>>(), free)
            };
            assert_eq!(undot(dotted), plain, "from {month}. {tail}");
        }
    }
}

#[test]
fn a_dot_after_a_full_name_or_another_word_ends_the_sentence() {
    let english = analyzer("en");
    // A full month name with a period is the end of a sentence: the days
    // after it are no range of that month, as without `from`.
    for (query, surface) in [
        ("from july. 1 to 3", "from july"),
        ("from july. 1 to 3 2027", "from july"),
        ("from march. 1st to 3rd", "from march"),
        ("from may. 1 to 3", "from may. 1"),
    ] {
        let (found, _) = rows(&english, query);
        assert_eq!((found[0].0.as_str(), found[0].1), (surface, QueryComparisonOp::Gte), "{query}: {found:?}");
        assert!(found.iter().all(|r| !r.0.contains(" to ")), "{query}: {found:?}");
    }
    // A split sentence and a bare point keep their readings.
    for (query, surface) in [("from oct. 3", "from oct. 3"), ("it ran from jul. He left 1 to 3", "from jul")] {
        let (found, _) = rows(&english, query);
        assert_eq!(found.len(), 1, "{query}: {found:?}");
        assert_eq!((found[0].0.as_str(), found[0].1), (surface, QueryComparisonOp::Gte), "{query}");
    }
    // Two months keep their own rule.
    assert_eq!(
        rows(&english, "from jul. 1 to aug. 3").0,
        [(
            "from jul. 1 to aug. 3".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2026-07-01")),
            Some(day("2026-08-04"))
        )]
    );
    // Days the month lacks give no filter, with or without the dot.
    assert!(rows(&english, "from feb. 30 to 31").0.is_empty());
}
