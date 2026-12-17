//! `to date` ranges in the grammar: a bare period, a named period and
//! a lower bound read from the period's first day to the reference day,
//! which the query reading takes in. A length from a year period starts
//! on its first day, and another year before `to date` keeps its year.
//! Reference: Tuesday 2026-07-14.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

type Row = (String, Option<i64>, Option<i64>);

fn day(s: &str) -> Option<i64> {
    Some(DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds())
}

fn reference() -> DateTime {
    DateTime::parse("2026-07-14T00:00:00").unwrap()
}

/// Each mention's surface and bounds, read on `reference`.
fn rows(annotator: &TimeAnnotator, text: &str, reference: Option<DateTime>) -> Vec<Row> {
    let rows = annotator.find(text, ViewId::SOURCE, reference);
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.start, r.end)
        })
        .collect()
}

#[test]
fn to_date_ranges_end_on_the_reference_day() {
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    let end = day("2026-07-14");
    for annotator in [&en, &query] {
        for (text, surface, start) in [
            ("year to date", "year to date", "2026-01-01"),
            ("month to date", "month to date", "2026-07-01"),
            ("week to date", "week to date", "2026-07-13"),
            ("quarter to date", "quarter to date", "2026-07-01"),
            ("May to date", "May to date", "2026-05-01"),
            ("January to date", "January to date", "2026-01-01"),
            ("from May to date", "from May to date", "2026-05-01"),
            ("2025 to date", "2025 to date", "2025-01-01"),
            ("last month to date", "last month to date", "2026-06-01"),
            ("since May to date", "since May to date", "2026-05-01"),
            ("since 2024 to date", "since 2024 to date", "2024-01-01"),
            ("after 2024 to date", "after 2024 to date", "2025-01-01"),
        ] {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(surface.to_string(), day(start), end)],
                "{text}"
            );
        }
    }
}

#[test]
fn to_date_ranges_take_the_end_day_in_queries() {
    let inclusive = TimeAnnotator::english_for_queries().with_inclusive_end_day();
    let end = day("2026-07-15");
    for (text, surface, start) in [
        ("year to date", "year to date", "2026-01-01"),
        ("month to date", "month to date", "2026-07-01"),
        ("week to date", "week to date", "2026-07-13"),
        ("quarter to date", "quarter to date", "2026-07-01"),
        ("May to date", "May to date", "2026-05-01"),
        ("from May to date", "from May to date", "2026-05-01"),
        ("2025 to date", "2025 to date", "2025-01-01"),
        ("last month to date", "last month to date", "2026-06-01"),
        ("since May to date", "since May to date", "2026-05-01"),
        ("after 2024 to date", "after 2024 to date", "2025-01-01"),
    ] {
        assert_eq!(rows(&inclusive, text, Some(reference())), vec![(surface.to_string(), day(start), end)], "{text}");
    }
}

#[test]
fn a_length_from_a_year_period_starts_on_its_first_day() {
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    for annotator in [&en, &query] {
        for (text, start, end) in [
            ("2 weeks starting the year", "2026-01-01", "2026-01-15"),
            ("2 weeks starting year to date", "2026-01-01", "2026-01-15"),
            ("2 weeks starting the year to date", "2026-01-01", "2026-01-15"),
            ("1 month starting 2025", "2025-01-01", "2025-02-01"),
            ("3 days starting next year", "2027-01-01", "2027-01-04"),
        ] {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(text.to_string(), day(start), day(end))],
                "{text}"
            );
        }
    }
}

/// A word that picks another year keeps its year: `last year to date`
/// is last year and no year to date, and so is `last tax year to date`.
/// The bound `to date` then reads alone, as after any period.
#[test]
fn another_year_before_to_date_keeps_its_year() {
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    let to_date = || ("to date".to_string(), None, day("2026-07-14"));
    for annotator in [&en, &query] {
        for (text, year, start, end) in [
            ("last year to date", "last year", "2025-01-01", "2026-01-01"),
            ("prior year to date", "prior year", "2025-01-01", "2026-01-01"),
            ("previous year to date", "previous year", "2025-01-01", "2026-01-01"),
            ("past year to date", "past year", "2025-01-01", "2026-01-01"),
            ("next year to date", "next year", "2027-01-01", "2028-01-01"),
            ("coming year to date", "coming year", "2027-01-01", "2028-01-01"),
        ] {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(year.to_string(), day(start), day(end)), to_date()],
                "{text}"
            );
        }
        for (text, year) in
            [("last fiscal year to date", "last fiscal year"), ("next school year to date", "next school year")]
        {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(year.to_string(), None, None), to_date()],
                "{text}"
            );
        }
        // Kinds of year the grammar has no rule for leave the bound alone.
        for text in ["last tax year to date", "last financial year to date", "last academic year to date"] {
            assert_eq!(rows(annotator, text, Some(reference())), vec![to_date()], "{text}");
        }
        // The reference year's own forms are the year to date, and so is
        // the phrase after another sentence's year.
        let year_to_date = |surface: &str| (surface.to_string(), day("2026-01-01"), day("2026-07-14"));
        for text in ["this year to date", "current year to date", "fiscal year to date"] {
            assert_eq!(rows(annotator, text, Some(reference())), vec![year_to_date("year to date")], "{text}");
        }
        assert_eq!(
            rows(annotator, "Sales fell last year. Year to date they are up.", Some(reference())),
            vec![("last year".to_string(), day("2025-01-01"), day("2026-01-01")), year_to_date("Year to date")],
        );
        // Another period between the two is no kind of year.
        assert_eq!(
            rows(annotator, "last week year to date", Some(reference())),
            vec![("last week".to_string(), day("2026-07-06"), day("2026-07-13")), year_to_date("year to date")],
        );
    }
}

/// A month, or a day of one, that is still ahead in the reference year
/// starts the year before: `November to date` in July runs from last
/// November. A month that has begun and the reference day itself stay
/// in the reference year.
#[test]
fn a_month_still_ahead_starts_the_year_before() {
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    let end = day("2026-07-14");
    for annotator in [&en, &query] {
        for (text, surface, start) in [
            ("November to date", "November to date", "2025-11-01"),
            ("sales November to date", "November to date", "2025-11-01"),
            ("from November to date", "from November to date", "2025-11-01"),
            ("since December to date", "since December to date", "2025-12-01"),
            ("August 5 to date", "August 5 to date", "2025-08-05"),
            ("July 15 to date", "July 15 to date", "2025-07-15"),
            ("July 14 to date", "July 14 to date", "2026-07-14"),
            ("June 30 to date", "June 30 to date", "2026-06-30"),
            ("July to date", "July to date", "2026-07-01"),
            ("December 2025 to date", "December 2025 to date", "2025-12-01"),
        ] {
            assert_eq!(
                rows(annotator, text, Some(reference())),
                vec![(surface.to_string(), day(start), end)],
                "{text}"
            );
        }
    }
    // In January every other month is behind the reference day.
    let january = DateTime::parse("2026-01-10T00:00:00").unwrap();
    for (text, start) in [("February to date", "2025-02-01"), ("January to date", "2026-01-01")] {
        assert_eq!(rows(&en, text, Some(january)), vec![(text.to_string(), day(start), day("2026-01-10"))], "{text}");
    }
}

/// A word that picks another year refuses the year to date only from
/// the same paragraph: a heading `Year to date` under a paragraph that
/// ends on `last` is still the reference year up to the reference day.
#[test]
fn a_pick_word_in_another_paragraph_leaves_the_year_to_date() {
    let ytd = |surface: &str| vec![(surface.to_string(), day("2026-01-01"), day("2026-07-14"))];
    let (en, query) = (TimeAnnotator::english(), TimeAnnotator::english_for_queries());
    for annotator in [&en, &query] {
        for (text, surface) in [
            ("Growth vs last\n\nYear to date: 5%", "Year to date"),
            ("Sales fell in the prior\n\nYear to date they are up.", "Year to date"),
            ("next\n\nyear to date", "year to date"),
            ("last fiscal\n\nyear to date", "year to date"),
        ] {
            assert_eq!(rows(annotator, text, Some(reference())), ytd(surface), "{text}");
        }
        // The kind word's own pick word counts only beside it.
        assert_eq!(
            rows(annotator, "Compared to last\n\nFiscal year to date: 5%", Some(reference())),
            ytd("year to date"),
        );
    }
    let es = TimeAnnotator::spanish();
    for (text, surface) in [
        ("Frente al pasado\n\nAño hasta la fecha: 5%", "Año hasta la fecha"),
        ("el próximo\n\naño hasta la fecha", "año hasta la fecha"),
    ] {
        assert_eq!(rows(&es, text, Some(reference())), ytd(surface), "{text}");
    }
    let nl = TimeAnnotator::dutch();
    for (text, surface) in [
        ("Groei tegenover vorig\n\nJaar tot op heden: 5%", "Jaar tot op heden"),
        ("volgend\n\njaar tot op heden", "jaar tot op heden"),
    ] {
        assert_eq!(rows(&nl, text, Some(reference())), ytd(surface), "{text}");
    }
}

#[test]
fn spanish_and_dutch_other_years_keep_their_year() {
    let es = TimeAnnotator::spanish();
    assert_eq!(
        rows(&es, "el año hasta la fecha", Some(reference())),
        vec![("año hasta la fecha".to_string(), day("2026-01-01"), day("2026-07-14"))],
    );
    assert_eq!(
        rows(&es, "este año hasta la fecha", Some(reference())),
        vec![("año hasta la fecha".to_string(), day("2026-01-01"), day("2026-07-14"))],
    );
    assert_eq!(
        rows(&es, "el próximo año hasta la fecha", Some(reference())),
        vec![("el próximo año".to_string(), day("2027-01-01"), day("2028-01-01"))],
    );
    assert_eq!(
        rows(&es, "el año pasado hasta la fecha", Some(reference())),
        vec![("el año pasado".to_string(), day("2025-01-01"), day("2026-01-01"))],
    );
    let nl = TimeAnnotator::dutch();
    assert_eq!(
        rows(&nl, "het jaar tot op heden", Some(reference())),
        vec![("jaar tot op heden".to_string(), day("2026-01-01"), day("2026-07-14"))],
    );
    assert_eq!(
        rows(&nl, "dit jaar tot op heden", Some(reference())),
        vec![("jaar tot op heden".to_string(), day("2026-01-01"), day("2026-07-14"))],
    );
    assert_eq!(
        rows(&nl, "vorig jaar tot op heden", Some(reference())),
        vec![("vorig jaar".to_string(), day("2025-01-01"), day("2026-01-01"))],
    );
    assert_eq!(
        rows(&nl, "volgend jaar tot op heden", Some(reference())),
        vec![("volgend jaar".to_string(), day("2027-01-01"), day("2028-01-01"))],
    );
}
