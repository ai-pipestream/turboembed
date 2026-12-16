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
fn a_tailed_clock_length_before_ago_is_refused() {
    check_refused(
        &["es", "nl"],
        &[
            ("1 hour, and a half ago", "hour", "ago"),
            ("1 hour - and a half ago", "hour", "ago"),
            ("1 hour y media ago", "hour", "ago"),
            ("an hour, and a half ago", "hour", "ago"),
        ],
    );
}

#[test]
fn a_longer_tailed_length_is_refused_whole() {
    check_refused(
        &LANGUAGES,
        &[
            ("1 maand en 1 week en een half geleden", "maand", "geleden"),
            ("1 jaar en 1 maand en een half geleden", "jaar", "geleden"),
            ("2 weken en 1 dag en een half geleden", "weken", "geleden"),
        ],
    );
    check_like_decimal(
        &LANGUAGES,
        &["{} geleden"],
        &[
            ("1 maand en 1 week en een half", "1 maand en 1,5 weken"),
            ("1 jaar en 1 maand en een half", "1 jaar en 1,5 maand"),
            ("2 weken en 1 dag en een half", "2 weken en 1,5 dag"),
        ],
    );
    check_refused(&LANGUAGES, &[("1 month and 1 business day and a half ago", "month", "ago")]);
}

/// Words between a joining word and a later half-tailed length are no
/// part of that length: the earlier length and any filter between them
/// keep their readings, including across a sentence or line break.
#[test]
fn unrelated_words_after_join_are_not_swallowed_by_a_later_half_tail() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let day = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    let today = |s: &str| day(s, "2026-07-14T00:00", "2026-07-15T00:00");
    let tomorrow = |s: &str| day(s, "2026-07-15T00:00", "2026-07-16T00:00");
    let three_pm = || ("3pm".to_owned(), Range, Some(54_000), Some(57_600));
    check_filters_and_free(
        &["en"],
        &[
            ("1 week and today. 2 days and a half ago", vec![length("1 week"), today("today")], "2 days half ago"),
            ("1 week and today\n2 days and a half ago", vec![length("1 week"), today("today")], "2 days half ago"),
            ("1 week and 3pm 2 days and a half ago", vec![length("1 week"), three_pm()], "2 days half ago"),
            ("1 week and cat 2 days and a half ago", vec![length("1 week")], "cat 2 days half ago"),
        ],
    );
    check_filters_and_free(
        &["nl"],
        &[
            (
                "1 maand en vandaag. 2 weken en een half geleden",
                vec![length("1 maand"), today("vandaag")],
                "2 weken half geleden",
            ),
            (
                "1 maand en morgen\n2 weken en een half geleden",
                vec![length("1 maand"), tomorrow("morgen")],
                "2 weken half geleden",
            ),
            ("1 week and cat 2 days and a half ago", vec![length("1 week")], "and cat 2 days and a half ago"),
        ],
    );
}

/// A second length after the phrase is no part of the first one: the
/// half tail belongs to the unit right before it, so the first length
/// still reads nothing and only the second length reads.
#[test]
fn a_second_length_after_the_phrase_reads_alone() {
    use QueryComparisonOp::{Eq, Range};
    let day = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    let three_days_ago = |s: &str| day(s, "2026-07-11T00:00", "2026-07-12T00:00");
    let in_three_days = |s: &str| day(s, "2026-07-17T00:00", "2026-07-18T00:00");
    check_filters_and_free(
        &["nl"],
        &[
            (
                "1 week en een half geleden vs 3 dagen geleden",
                vec![three_days_ago("3 dagen geleden")],
                "1 week half geleden vs",
            ),
            (
                "1 week en een half geleden 3 dagen geleden",
                vec![three_days_ago("3 dagen geleden")],
                "1 week half geleden",
            ),
            (
                "een week en een half geleden 3 dagen geleden",
                vec![three_days_ago("3 dagen geleden")],
                "week half geleden",
            ),
            (
                "1 maand en een half geleden 2 weken geleden",
                vec![day("2 weken geleden", "2026-06-30T00:00", "2026-07-01T00:00")],
                "1 maand half geleden",
            ),
            ("1 week en een half geleden over 3 dagen", vec![in_three_days("over 3 dagen")], "1 week half geleden"),
            ("1 week en een half geleden 2 weken", vec![("2 weken".to_owned(), Eq, None, None)], "1 week half geleden"),
            ("1 week and a half ago in 3 days", vec![in_three_days("in 3 days")], "1 week and a half ago"),
            ("1 week and a half ago vs 3 days ago", vec![three_days_ago("3 days ago")], "1 week and a half ago vs"),
        ],
    );
    // In the other profiles the Dutch phrase stays free text whole.
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for query in [
            "1 week en een half geleden 3 dagen geleden",
            "1 week en een half geleden vs 3 dagen geleden",
            "1 week en een half geleden 2 weken",
        ] {
            let (filters, _) = rows(&analyzer, query);
            assert!(filters.is_empty(), "{language} {query:?}: {filters:?}");
        }
    }
}

#[test]
fn a_spelled_tailed_length_is_refused() {
    check_refused(
        &LANGUAGES,
        &[
            ("two weeks and a half ago", "weeks", "ago"),
            ("two days and a half ago", "days", "ago"),
            ("three months and a half ago", "months", "ago"),
            ("one week and a half ago", "week", "ago"),
            ("dos semanas and a half ago", "semanas", "ago"),
            ("twee weken and a half ago", "weken", "ago"),
            ("een week and a half ago", "week", "ago"),
        ],
    );
    check_like_decimal(
        &LANGUAGES,
        &["{} ago"],
        &[
            ("two weeks and a half", "2 weeks and a half"),
            ("two days and a half", "2 days and a half"),
            ("three months and a half", "3 months and a half"),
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

/// A tail split by a line or sentence break is no half of the length:
/// the length before it keeps its duration, and a bare `ago` after it
/// keeps its August reading.
#[test]
fn a_broken_tail_keeps_the_length_before_it() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let august = || ("ago".to_owned(), Range, Some(local("2026-08-01T00:00")), Some(local("2026-09-01T00:00")));
    check_filters_and_free(
        &["en"],
        &[
            ("1 week en\neen half geleden", vec![length("1 week")], "en een half geleden"),
            ("1 week en een\nhalf geleden", vec![length("1 week")], "en een half geleden"),
            ("1 week y\nmedia geleden", vec![length("1 week")], "y media geleden"),
            ("1 week en een. Half geleden", vec![length("1 week")], "en een Half geleden"),
            ("1 week and. A half ago", vec![length("1 week")], "half ago"),
            ("1 week and a. Half ago", vec![length("1 week")], "Half ago"),
            ("1 week y: media ago", vec![length("1 week")], "y media ago"),
            ("1 week. And a half ago", vec![length("1 week")], "half ago"),
            ("1 week; and a half ago", vec![length("1 week")], "half ago"),
            ("1 week: y media ago", vec![length("1 week")], "y media ago"),
        ],
    );
    check_filters_and_free(
        &["es"],
        &[
            ("1 week en\neen half geleden", vec![length("1 week")], "een half geleden"),
            ("1 week en een\nhalf geleden", vec![length("1 week")], "een half geleden"),
            ("1 week y\nmedia geleden", vec![length("1 week")], "media geleden"),
            ("1 week en een. Half geleden", vec![length("1 week")], "een Half geleden"),
            ("1 week and. A half ago", vec![length("1 week"), august()], "and half"),
            ("1 week and a. Half ago", vec![length("1 week"), august()], "and Half"),
            ("1 week y: media ago", vec![length("1 week"), august()], "media"),
            ("1 week. And a half ago", vec![length("1 week"), august()], "And half"),
            ("1 week; and a half ago", vec![length("1 week"), august()], "and half"),
            ("1 week: y media ago", vec![length("1 week"), august()], "media"),
        ],
    );
    check_filters_and_free(
        &["nl"],
        &[
            ("1 week en\neen half geleden", vec![length("1 week")], "half geleden"),
            ("1 week en een\nhalf geleden", vec![length("1 week")], "half geleden"),
            ("1 week y\nmedia geleden", vec![length("1 week")], "y media geleden"),
            ("1 week en een. Half geleden", vec![length("1 week")], "Half geleden"),
            ("1 week and. A half ago", vec![length("1 week"), august()], "and A half"),
            ("1 week and a. Half ago", vec![length("1 week"), august()], "and a Half"),
            ("1 week y: media ago", vec![length("1 week"), august()], "y media"),
            ("1 week. And a half ago", vec![length("1 week"), august()], "And a half"),
            ("1 week; and a half ago", vec![length("1 week"), august()], "and a half"),
            ("1 week: y media ago", vec![length("1 week"), august()], "y media"),
        ],
    );
}

/// `een` reads after `en` only, and `a` after `and` only: a tail that
/// mixes them is no half of the length, so the length before it keeps
/// its duration.
#[test]
fn a_mismatched_tail_keeps_the_length_before_it() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let august = || ("ago".to_owned(), Range, Some(local("2026-08-01T00:00")), Some(local("2026-09-01T00:00")));
    check_filters_and_free(
        &["en"],
        &[
            ("1 week and een half geleden", vec![length("1 week")], "een half geleden"),
            ("1 week en a half geleden", vec![length("1 week")], "en half geleden"),
            ("1 week and een half ago", vec![length("1 week")], "een half ago"),
            ("1 week en a half ago", vec![length("1 week")], "en half ago"),
        ],
    );
    check_filters_and_free(
        &["es"],
        &[
            ("1 week and een half geleden", vec![length("1 week")], "and een half geleden"),
            ("1 week en a half geleden", vec![length("1 week")], "half geleden"),
            ("1 week and een half ago", vec![length("1 week"), august()], "and een half"),
            ("1 week en a half ago", vec![length("1 week"), august()], "half"),
        ],
    );
    check_filters_and_free(
        &["nl"],
        &[
            ("1 week and een half geleden", vec![length("1 week")], "and half geleden"),
            ("1 week en a half geleden", vec![length("1 week")], "a half geleden"),
            ("1 week and een half ago", vec![length("1 week"), august()], "and half"),
            ("1 week en a half ago", vec![length("1 week"), august()], "a half"),
        ],
    );
}

/// A whole length before `geleden` still moves the day or reads alone,
/// a length with no `geleden` or `ago` after its half still reads as a
/// duration or a quantity, a length on the line before `geleden` stays a
/// length, and a clock half length still moves the reference time. A
/// length with its half inside the duration before `geleden` is
/// unchanged too, as is a duration that already holds the half before
/// `ago` and a clock length whose tail stands before `geleden` or has no
/// anchor. A half-tailed length that moves a day after another relation
/// (`een maand en een half na vandaag`) is refused whole by the pass
/// over refused lengths, so no quantity reads its first length back.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let august = || ("ago".to_owned(), Range, Some(local("2026-08-01T00:00")), Some(local("2026-09-01T00:00")));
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
            ("een maand en een half na vandaag", vec![], "maand half vandaag"),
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
            ("1 semana y media ago", vec![length("1 semana y media"), august()], ""),
            ("1 hour, and a half geleden", vec![length("1 hour")], "and a half geleden"),
        ],
    );
    check_filters_and_free(
        &["en"],
        &[
            ("1 week geleden", vec![length("1 week")], "geleden"),
            ("1,5 week geleden", vec![length("1,5 week")], "geleden"),
            ("a week and a half", vec![length("a week and a half")], ""),
            ("3 meter en een half", vec![("3 meter (not temporal)".into(), Eq, None, None)], "en een half"),
            ("1 semana y media ago", vec![length("1 semana y media")], "ago"),
            ("1 hour, and a half ago", vec![length("1 hour")], "half ago"),
            ("an hour, and a half ago", vec![length("an hour")], "half ago"),
            ("1 hour, and a half geleden", vec![length("1 hour")], "half geleden"),
        ],
    );
    check_filters_and_free(
        &["es"],
        &[
            ("1 week geleden", vec![length("1 week")], "geleden"),
            ("1,5 week geleden", vec![length("1,5 week")], "geleden"),
            ("3 meter en een half", vec![("3 meter (not temporal)".into(), Eq, None, None)], "een half"),
            ("1 semana y media ago", vec![length("1 semana y media"), august()], ""),
            ("1 hour, and a half geleden", vec![length("1 hour")], "and half geleden"),
        ],
    );
}
