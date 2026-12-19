//! A digit fraction right before a length unit is the length's amount,
//! never a date, in every language profile: `1/2 días después de hoy`,
//! `hace 1/2 días` and `1/2 dag na vandaag` read as their `0,5` twins do,
//! as `1/2 days after today` already reads as `0.5 days after today`. A
//! fraction with no unit after it still reads as a day of the year.

use turbo_query::{Date, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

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
