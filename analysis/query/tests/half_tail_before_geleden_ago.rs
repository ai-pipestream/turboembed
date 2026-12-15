//! A length with a half after its unit (`1 week en een half`, `een
//! maand en een half`, `1 week and a half`, `a week and a half`, `1
//! week y medio`) before Dutch `geleden` or English `ago` reads as the
//! same length written as a decimal does (`1,5 weken geleden`, `1,5
//! maand geleden`, `1.5 weeks ago`): the grammar moves neither a day
//! nor the reference time by it, so the whole phrase stays free text.
//! No part of the phrase reads alone: neither the length before the
//! half as a duration or a quantity, nor a bare `ago` as a month. The
//! decimal twin of a week length uses `weken`: the singular `week` is
//! shared with English and reads apart from `geleden` on its own.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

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

/// Each query has no filter in any of `languages`, and its free text
/// keeps the unit of the length and the word it is moved from.
fn check_refused(languages: &[&str], want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for &(query, unit, day) in want {
            let (filters, free) = rows(&analyzer, query);
            if !filters.is_empty() || !free.contains(unit) || !free.contains(day) {
                failures.push(format!(
                    "{language} {query:?}:\n   got {filters:?}, free {free:?}\n  want no filter, free text with {unit:?} and {day:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each `template` with the written amount in it reads as with the
/// decimal amount: the same comparisons and bounds, and either no filter
/// or one over the whole query.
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

/// Each query reads as the filters and the free text given, in each of
/// `languages`.
fn check_filters_and_free(languages: &[&str], want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for (query, rows_want, free_want) in want {
            let got = rows(&analyzer, query);
            if got != (rows_want.clone(), (*free_want).to_owned()) {
                failures
                    .push(format!("{language} {query:?}:\n   got {got:?}\n  want {rows_want:?}, free {free_want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

#[test]
fn a_half_tail_before_geleden_is_refused() {
    check_refused(
        &LANGUAGES,
        &[
            ("1 week en een half geleden", "week", "geleden"),
            ("een week en een half geleden", "week", "geleden"),
            ("1 maand en een half geleden", "maand", "geleden"),
            ("een maand en een half geleden", "maand", "geleden"),
            ("1 week y medio geleden", "week", "geleden"),
            ("1 week y media geleden", "week", "geleden"),
            ("1 WEEK EN EEN HALF GELEDEN", "WEEK", "GELEDEN"),
        ],
    );
}

#[test]
fn a_half_tail_before_ago_is_refused() {
    check_refused(
        &LANGUAGES,
        &[
            ("1 week and a half ago", "week", "ago"),
            ("a week and a half ago", "week", "ago"),
            ("1 week y media ago", "week", "ago"),
            ("less than 1 week and a half ago", "week", "ago"),
        ],
    );
}

#[test]
fn a_half_tail_reads_as_its_decimal_twin() {
    check_like_decimal(
        &LANGUAGES,
        &["{} geleden"],
        &[
            ("1 week en een half", "1,5 weken"),
            ("een week en een half", "1,5 weken"),
            ("1 maand en een half", "1,5 maand"),
            ("een maand en een half", "1,5 maand"),
            ("1 week y medio", "1,5 weken"),
            ("1 week y media", "1,5 weken"),
        ],
    );
    check_like_decimal(
        &LANGUAGES,
        &["{} ago"],
        &[("1 week and a half", "1.5 weeks"), ("a week and a half", "1.5 weeks"), ("1 week y media", "1.5 weeks")],
    );
    check_like_decimal(&LANGUAGES, &["less than {} ago"], &[("1 week and a half", "1.5 weeks")]);
}

/// A whole length before `geleden` still moves the day or reads alone,
/// a length with no `geleden` or `ago` after its half still reads as a
/// duration or a quantity, a length on the line before `geleden` stays a
/// length, and a clock half length still moves the reference time. A
/// length with its half inside the duration before `geleden`, and a
/// quantity with a half before another relation, are unchanged too.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    check_filters_and_free(
        &["nl"],
        &[
            (
                "1 week geleden",
                vec![(
                    "1 week geleden".into(),
                    Range,
                    Some(local("2026-07-07T00:00")),
                    Some(local("2026-07-08T00:00")),
                )],
                "",
            ),
            ("1,5 week geleden", vec![length("1,5 week")], "geleden"),
            ("1 week and a half geleden", vec![length("1 week and a half")], "geleden"),
            (
                "een maand en een half na vandaag",
                vec![("een maand (not temporal)".into(), Eq, None, None)],
                "half vandaag",
            ),
            ("1 week en een half\ngeleden", vec![length("1 week")], "half geleden"),
            ("een week en een half", vec![length("een week en een half")], ""),
            (
                "1,5 uur geleden",
                vec![(
                    "1,5 uur geleden".into(),
                    Range,
                    Some(local("2026-07-13T22:30")),
                    Some(local("2026-07-13T23:30")),
                )],
                "",
            ),
            (
                "1 uur en een half geleden",
                vec![(
                    "1 uur en een half geleden".into(),
                    Range,
                    Some(local("2026-07-13T22:30")),
                    Some(local("2026-07-13T23:30")),
                )],
                "",
            ),
            ("3 meter en een half", vec![("3 meter (not temporal)".into(), Eq, None, None)], "half"),
        ],
    );
    check_filters_and_free(
        &["en"],
        &[
            ("1 week geleden", vec![length("1 week")], "geleden"),
            ("1,5 week geleden", vec![length("1,5 week")], "geleden"),
            ("a week and a half", vec![length("a week and a half")], ""),
            ("3 meter en een half", vec![("3 meter (not temporal)".into(), Eq, None, None)], "en een half"),
        ],
    );
    check_filters_and_free(
        &["es"],
        &[
            ("1 week geleden", vec![length("1 week")], "geleden"),
            ("1,5 week geleden", vec![length("1,5 week")], "geleden"),
            ("3 meter en een half", vec![("3 meter (not temporal)".into(), Eq, None, None)], "een half"),
        ],
    );
}
