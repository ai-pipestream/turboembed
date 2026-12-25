//! `from july 1st to 3rd 2027` is one range in 2027: the year after the
//! second day dates both days, as it does without `from` (`july 1st to
//! 3rd 2027`). It used to read the days in the reference year and leave
//! the year as a filter of its own.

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
fn a_year_after_from_month_days_dates_the_range() {
    for (query, start, end) in [
        ("from july 1st to 3rd 2027", "2027-07-01", "2027-07-04"),
        ("from july 1st to 3rd, 2027", "2027-07-01", "2027-07-04"),
        ("from july 1st to 3rd in 2027", "2027-07-01", "2027-07-04"),
        ("from july 1 to 3 2027", "2027-07-01", "2027-07-04"),
        ("from jul 1 to 3 2027", "2027-07-01", "2027-07-04"),
        ("from july the 1st to the 3rd 2027", "2027-07-01", "2027-07-04"),
        ("from july 1st to the 3rd 2027", "2027-07-01", "2027-07-04"),
        ("from july 1st through 3rd 2027", "2027-07-01", "2027-07-04"),
        ("from july 1st until 3rd 2027", "2027-07-01", "2027-07-04"),
        ("from july 28th to 31st 1999", "1999-07-28", "1999-08-01"),
        ("from december 30th to 31st 2030", "2030-12-30", "2031-01-01"),
        ("from february 28th to 29th 2028", "2028-02-28", "2028-03-01"),
        ("from july 1st to 3rd 2026", "2026-07-01", "2026-07-04"),
        ("From July 1st To 3rd 2027", "2027-07-01", "2027-07-04"),
        ("FROM JULY 1ST TO 3RD 2027", "2027-07-01", "2027-07-04"),
    ] {
        one_range(query, query, "", start, end);
    }
    one_range(
        "budget from july 1st to 3rd 2027 report",
        "from july 1st to 3rd 2027",
        "budget report",
        "2027-07-01",
        "2027-07-04",
    );
}

#[test]
fn the_from_form_reads_as_the_form_without_it() {
    let english = analyzer("en");
    for tail in ["july 1st to 3rd 2027", "march 5th to 9th 2031", "october 10 to 20 2001", "july 1st to 3rd"] {
        let bare = rows(&english, tail);
        let from = rows(&english, &format!("from {tail}"));
        assert_eq!(bare.0.len(), 1, "{tail}: {bare:?}");
        assert_eq!(from.0.len(), 1, "{tail}: {from:?}");
        assert_eq!((from.0[0].1, from.0[0].2, from.0[0].3), (bare.0[0].1, bare.0[0].2, bare.0[0].3), "{tail}");
        assert_eq!(from.0[0].0, format!("from {tail}"));
        assert_eq!(from.1, "");
    }
}

#[test]
fn what_follows_the_days_is_a_year_only_when_it_is_one() {
    let english = analyzer("en");
    let july_2026 =
        ("from july 1st to 3rd".to_owned(), QueryComparisonOp::Range, Some(day("2026-07-01")), Some(day("2026-07-04")));
    // No year: the reference year, as before.
    assert_eq!(rows(&english, "from july 1st to 3rd"), (vec![july_2026.clone()], String::new()));
    // A full date or a clock after the days is its own filter.
    for (query, second) in [("from july 1st to 3rd 2027-08-01", "2027-08-01"), ("from july 1st to 3rd 9am", "9am")] {
        let (found, free) = rows(&english, query);
        assert_eq!(found.len(), 2, "{query}: {found:?}");
        assert_eq!(found[0], july_2026, "{query}");
        assert_eq!((found[1].0.as_str(), free.as_str()), (second, ""), "{query}");
    }
    // A second year after the dated range stands alone.
    let (found, _) = rows(&english, "from july 1st to 3rd 2027, 2028");
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!((found[0].0.as_str(), found[0].2), ("from july 1st to 3rd 2027", Some(day("2027-07-01"))));
    assert_eq!(found[1].0, "2028");
    // Descending days and a day the month lacks give no range in the
    // year, and the year is not left as a filter either.
    for query in ["from july 3rd to 1st 2027", "from february 28th to 30th 2027"] {
        let (found, _) = rows(&english, query);
        assert!(found.is_empty(), "{query}: {found:?}");
    }
    // Two months keep their own rule.
    assert_eq!(
        rows(&english, "from july 1st to august 3rd 2027").0,
        [(
            "from july 1st to august 3rd 2027".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2027-07-01")),
            Some(day("2027-08-04"))
        )]
    );
}

/// Two digits after the days are no year: they open a clock or a count,
/// so the days keep the reference year and the rest is read on its own.
/// They used to date the days (`from july 1st to 3rd 10:30` was 1 to 3
/// July 2010, and the clock was lost).
#[test]
fn two_digits_after_the_days_are_no_year() {
    let july_2026 = |surface: &str| {
        (surface.to_owned(), QueryComparisonOp::Range, Some(day("2026-07-01")), Some(day("2026-07-04")))
    };
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        // A clock keeps its hour: the second filter is the whole clock.
        for (query, range, clock) in [
            ("from july 1st to 3rd 10:30", "from july 1st to 3rd", "10:30"),
            ("from july 1st to 3rd, 10:30", "from july 1st to 3rd", "10:30"),
            ("from july 1st to 3rd 20:27", "from july 1st to 3rd", "20:27"),
            ("from july 1st to 3rd 20:27:15", "from july 1st to 3rd", "20:27:15"),
            ("from july 1st to 3rd 10 am", "from july 1st to 3rd", "10 am"),
            ("from july 1st to 3rd 12 noon", "from july 1st to 3rd", "12 noon"),
            ("from july the 1st to the 3rd 10:30", "from july the 1st to the 3rd", "10:30"),
            ("from july 1st through 3rd 15:00", "from july 1st through 3rd", "15:00"),
            ("from july 1-3 10:30", "from july 1-3", "10:30"),
            ("FROM JULY 1ST TO 3RD 10:30", "FROM JULY 1ST TO 3RD", "10:30"),
        ] {
            let (found, free) = rows(&analyzer, query);
            assert_eq!(found.len(), 2, "{language} {query}: {found:?}");
            assert_eq!(found[0], july_2026(range), "{language} {query}");
            assert_eq!((found[1].0.as_str(), free.as_str()), (clock, ""), "{language} {query}");
        }
        // A count keeps its number, and a bare pair of digits is left alone.
        for (query, range, free) in [
            ("from july 1 to 3 10 rooms", "from july 1 to 3", "10 rooms"),
            ("book from july 1st to 3rd 20 seats", "from july 1st to 3rd", "book 20 seats"),
            ("from july 1st to 3rd 20 people", "from july 1st to 3rd", "20 people"),
            ("from july 1st to 3rd 27", "from july 1st to 3rd", "27"),
            ("from july 1st to 3rd 05", "from july 1st to 3rd", "05"),
            ("from july 1st to 3rd, 99", "from july 1st to 3rd", "99"),
        ] {
            assert_eq!(rows(&analyzer, query), (vec![july_2026(range)], free.to_owned()), "{language} {query}");
        }
        // A price and a share keep their amount as a filter of their own.
        for (query, amount) in [("from july 1st to 3rd 20 usd", "20 usd"), ("from july 1st to 3rd 20%", "20%")] {
            let plan = analyzer.analyze(query).unwrap();
            let surfaces: Vec<&str> = plan.filters.iter().map(|f| f.surface.as_str()).collect();
            assert_eq!(surfaces, ["from july 1st to 3rd", amount], "{language} {query}");
            assert_eq!(rows(&analyzer, query), (vec![july_2026("from july 1st to 3rd")], String::new()), "{query}");
        }
    }
    // The document grammar reads the same mentions.
    let found = mentions("from july 1st to 3rd 10:30");
    let days =
        ("from july 1st to 3rd".to_owned(), TimeKind::DateRange, Some(day("2026-07-01")), Some(day("2026-07-03")));
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!(found[0], days);
    assert_eq!((found[1].0.as_str(), found[1].1, found[1].2), ("10:30", TimeKind::Time, Some(37_800)));
    assert_eq!(mentions("book from july 1st to 3rd 20 seats"), [days]);
    // Four digits and a year in words still date the days, also before a clock.
    one_range(
        "from july 1st to 3rd nineteen ninety nine",
        "from july 1st to 3rd nineteen ninety nine",
        "",
        "1999-07-01",
        "1999-07-04",
    );
    let (found, free) = rows(&analyzer("en"), "from july 1st to 3rd 2027 10:30");
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!(
        found[0],
        (
            "from july 1st to 3rd 2027".to_owned(),
            QueryComparisonOp::Range,
            Some(day("2027-07-01")),
            Some(day("2027-07-04"))
        )
    );
    assert_eq!((found[1].0.as_str(), free.as_str()), ("10:30", ""));
}
