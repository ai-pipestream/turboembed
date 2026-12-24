//! A digit fraction right before a length unit is the length's amount,
//! never a date, in every language profile: `1/2 días después de hoy`,
//! `hace 1/2 días` and `1/2 dag na vandaag` read as their `0,5` twins do,
//! as `1/2 days after today` already reads as `0.5 days after today`. A
//! fraction with no unit after it still reads as a day of the year.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect();
    (rows, plan.free_text)
}

/// Each `template` with the fraction in it reads as with the decimal: the
/// same comparisons and bounds, and either no filter or one over the
/// whole query.
fn check_like_decimal(languages: &[&str], templates: &[&str], amounts: &[(&str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for template in templates {
            for &(written, decimal) in amounts {
                let (query, twin) = (template.replace("{}", written), template.replace("{}", decimal));
                let (got, free) = rows(&analyzer, &query);
                let (want, _) = rows(&analyzer, &twin);
                let bounds = |r: &[Row]| r.iter().map(|&(_, op, s, e)| (op, s, e)).collect::<Vec<_>>();
                let whole = got.is_empty() || got.len() == 1 && got[0].0 == query && free.is_empty();
                if bounds(&got) != bounds(&want) || !whole {
                    failures.push(format!(
                        "{language} {query:?}:\n   got {got:?}, free {free:?}\n  want the bounds of {twin:?}: {want:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_fraction_before_a_spanish_unit_is_a_length() {
    check_like_decimal(
        &["en", "es", "nl"],
        &[
            "{} días después de hoy",
            "{} DÍAS DESPUÉS DE HOY",
            "hace {} días",
            "en {} días",
            "{} semanas después de hoy",
            "{} meses después de hoy",
            "{} días hábiles después de hoy",
            "menos de {} días después de hoy",
        ],
        &[("1/2", "0,5"), ("3/4", "0,75")],
    );
}

#[test]
fn a_fraction_before_a_dutch_unit_is_a_length() {
    check_like_decimal(
        &["en", "es", "nl"],
        &["{} dag na vandaag", "{} dag geleden", "over {} dag", "{} maand na vandaag"],
        &[("1/2", "0,5"), ("3/4", "0,75")],
    );
}

/// With no unit right after it, a fraction is still a day of the year.
#[test]
fn a_fraction_with_no_unit_after_it_is_still_a_date() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, date) in [("reunión el 1/2", "1/2"), ("1/2/2027 días", "1/2/2027"), ("1/2, días después", "1/2")]
        {
            let (got, _) = rows(&analyzer, query);
            assert!(
                got.iter().any(|r| r.0 == date && r.1 == QueryComparisonOp::Range),
                "{language} {query:?}: {got:?}"
            );
        }
    }
}

/// A full date before a unit is no fraction amount, so it keeps its
/// reading: a dotted or glued date, and the year a dotted date opens
/// with, are not dropped for the unit after them.
#[test]
fn a_full_date_before_a_unit_is_still_a_date() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, date) in
            [("02.01.2027 days", "02.01.2027"), ("20270102 days after today", "20270102"), ("2027.01.02 days", "2027")]
        {
            let (got, _) = rows(&analyzer, query);
            assert!(
                got.iter().any(|r| r.0 == date && r.1 == QueryComparisonOp::Range),
                "{language} {query:?}: {got:?}"
            );
        }
    }
}

/// A slash date or a Dutch clock time before `business` or `working`
/// keeps its reading unless `day` or `days` follows: `1/2 business
/// meeting`, `1/2 working lunch`. A Spanish day qualifier keeps the
/// date before it unless a day word comes first: `1/2 laboral`.
#[test]
fn a_date_before_a_word_that_only_qualifies_a_unit_is_still_a_date() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in [
            "1/2 business",
            "1/2 business meeting",
            "1/2 business report",
            "meeting on 1/2 business review",
            "on 1/2 business meeting",
            "1/2 working",
            "1/2 working from home",
            "1/2 working lunch",
            "1/2 working group",
            "3/4 business meeting",
            "3/4 working session",
            "3/2 business meeting",
            "1/2
business meeting",
            "$5 1/2 business meeting",
            "1/2 laboral",
            "reunión 1/2 laboral",
            "1/2 laborable",
            "1/2 laborales",
        ] {
            let (got, _) = rows(&analyzer, query);
            assert!(
                got.iter().any(|r| r.0.ends_with("1/2") || r.0.ends_with("3/4") || r.0.ends_with("3/2")),
                "{language} {query:?}: {got:?}"
            );
        }
    }
    let analyzer = analyzer("nl");
    for (query, clock) in [("02.01 business meeting", "02.01"), ("02.01 working from home", "02.01")] {
        let (got, _) = rows(&analyzer, query);
        assert!(got.iter().any(|r| r.0 == clock), "nl {query:?}: {got:?}");
    }
}

/// `business days`, `working days` and a Spanish day word with its
/// qualifier are still lengths, so a fraction before them is no date.
#[test]
fn a_fraction_before_business_or_working_days_is_still_a_length() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in [
            "1/2 business days",
            "1/2 business days after today",
            "1/2 working days after today",
            "1/2 business day",
            "1/2 días laborales después de hoy",
            "1/2 días hábiles después de hoy",
        ] {
            let (got, _) = rows(&analyzer, query);
            assert!(
                !got.iter().any(|r| r.0 == "1/2" && r.1 == QueryComparisonOp::Range),
                "{language} {query:?}: {got:?}"
            );
        }
    }
}

/// A slash fraction of a clock unit before `geleden` is the amount of
/// that length, so it is no day in any profile, as `1/3 hours ago` is
/// none: a third of an hour comes to no whole minute, so the whole
/// phrase stays free text.
#[test]
fn a_fraction_of_a_clock_unit_before_geleden_is_no_date() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, free) in [
            ("1/3 uur geleden", "1 3 uur geleden"),
            ("1/7 uur geleden", "1 7 uur geleden"),
            ("1/3 min geleden", "1 3 min geleden"),
            ("1/3 hours ago", "1 3 hours ago"),
        ] {
            assert_eq!(rows(&analyzer, query), (vec![], free.to_owned()), "{language} {query:?}");
        }
    }
}

/// A decimal before the same words keeps its reading: the Dutch profile
/// moves now by it, and elsewhere `1,5 min` is a length and `uur` is no
/// unit word.
#[test]
fn a_decimal_of_a_clock_unit_before_geleden_keeps_its_reading() {
    let at = |s: &str| Some(DateTime::parse(s).unwrap().local_seconds());
    let moved = |query: &str, start: &str, end: &str| {
        (vec![(query.to_owned(), QueryComparisonOp::Range, at(start), at(end))], String::new())
    };
    let dutch = analyzer("nl");
    let hours = rows(&dutch, "1,5 uur geleden");
    assert_eq!(hours, moved("1,5 uur geleden", "2026-07-13T22:30", "2026-07-13T23:30"));
    let minutes = rows(&dutch, "1,5 min geleden");
    assert_eq!(minutes, moved("1,5 min geleden", "2026-07-13T23:58:30", "2026-07-13T23:59:30"));
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        let length = vec![("1,5 min".to_owned(), QueryComparisonOp::Eq, None, None)];
        assert_eq!(rows(&analyzer, "1,5 min geleden"), (length, "geleden".to_owned()), "{language}");
        assert_eq!(rows(&analyzer, "1,5 uur geleden"), (vec![], "1,5 uur geleden".to_owned()), "{language}");
    }
}
