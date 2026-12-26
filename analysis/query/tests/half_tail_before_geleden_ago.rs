//! A length with a half after its unit (`1 week en een half`, `een
//! maand en een half`, `1 week and a half`, `a week and a half`, `1
//! week y medio`) before Dutch `geleden` or English `ago` reads as the
//! same length written as a decimal does (`1,5 weken geleden`, `1,5
//! maand geleden`, `1.5 weeks ago`): the grammar moves a day or the
//! reference time by it when the length is exact, as a week or a day
//! is, and when it is not, as a month or a year is not, the whole
//! phrase stays free text. No part of the phrase reads alone: neither
//! the length before the half as a duration or a quantity, nor a bare
//! `ago` as a month. The decimal twin of a week length uses `weken`:
//! the singular `week` is shared with English.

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
    // A month is no exact length, so its half-tailed move stays free
    // text in every profile. So does a Spanish tail before `geleden`.
    check_refused(
        &LANGUAGES,
        &[
            ("1 maand en een half geleden", "maand", "geleden"),
            ("een maand en een half geleden", "maand", "geleden"),
            ("1 week y medio geleden", "week", "geleden"),
            ("1 week y media geleden", "week", "geleden"),
        ],
    );
    // A week is exact, so the Dutch profile reads it as its decimal
    // twin does. The other profiles read no part of it alone.
    check_refused(
        &["en", "es"],
        &[
            ("1 week en een half geleden", "week", "geleden"),
            ("een week en een half geleden", "week", "geleden"),
            ("1 WEEK EN EEN HALF GELEDEN", "WEEK", "GELEDEN"),
        ],
    );
    check_like_decimal(
        &["nl"],
        &["{} geleden"],
        &[
            ("1 week en een half", "1,5 weken"),
            ("een week en een half", "1,5 weken"),
            ("1 WEEK EN EEN HALF", "1,5 weken"),
        ],
    );
}

#[test]
fn a_half_tail_before_ago_is_refused() {
    // A Spanish tail before `ago` reads in no profile, and no part of
    // the phrase reads alone either.
    check_refused(&LANGUAGES, &[("1 week y media ago", "week", "ago")]);
    // A week is exact, so the English tail reads as its decimal twin
    // does in every profile.
    check_like_decimal(
        &LANGUAGES,
        &["{} ago", "less than {} ago"],
        &[("1 week and a half", "1.5 weeks"), ("a week and a half", "1.5 weeks")],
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

/// A comma or dash before the joining word keeps the half on the
/// length, as a space does: the whole day-unit phrase before `ago` or
/// `geleden` stays free text, with no length or bare month read alone.
#[test]
fn a_punctuated_half_tail_before_ago_or_geleden_is_refused() {
    check_refused(
        &LANGUAGES,
        &[
            ("1 month, and a half ago", "month", "ago"),
            ("1 month,\nand a half ago", "month", "ago"),
            ("1 month, and\na half ago", "month", "ago"),
            ("1 month, and a\nhalf ago", "month", "ago"),
            ("1 month, and a half\nago", "month", "ago"),
            ("1 week -\nand a half ago", "week", "ago"),
            ("1 week, and a half ago", "week", "ago"),
            ("1 week - and a half ago", "week", "ago"),
            ("1 month and 1 week, and a half ago", "month", "ago"),
            ("1 maand, en een half geleden", "maand", "geleden"),
            ("1 maand - en een half geleden", "maand", "geleden"),
        ],
    );
}

#[test]
fn a_longer_tailed_length_is_refused_whole() {
    // A longer length with a month or a year in it is no exact length,
    // so the whole move stays free text.
    check_refused(
        &LANGUAGES,
        &[
            ("1 maand en 1 week en een half geleden", "maand", "geleden"),
            ("1 jaar en 1 maand en een half geleden", "jaar", "geleden"),
        ],
    );
    // Weeks and days are exact, so the Dutch profile reads the longer
    // length whole, as its decimal twin below does.
    check_refused(&["en", "es"], &[("2 weken en 1 dag en een half geleden", "weken", "geleden")]);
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
    check_refused(&LANGUAGES, &[("1 month and 1 week and a half ago", "month", "ago")]);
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
    // In English the later length is exact, so it reads whole on its
    // own, without swallowing the words between the two lengths.
    let two_and_a_half_days_ago = |s: &str| day(s, "2026-07-11T12:00", "2026-07-11T13:00");
    check_filters_and_free(
        &["en"],
        &[
            (
                "1 week and today. 2 days and a half ago",
                vec![length("1 week"), today("today"), two_and_a_half_days_ago("2 days and a half ago")],
                "",
            ),
            (
                "1 week and today\n2 days and a half ago",
                vec![length("1 week"), today("today"), two_and_a_half_days_ago("2 days and a half ago")],
                "",
            ),
            (
                "1 week and 3pm 2 days and a half ago",
                vec![length("1 week"), three_pm(), two_and_a_half_days_ago("2 days and a half ago")],
                "",
            ),
            (
                "1 week and cat 2 days and a half ago",
                vec![length("1 week"), two_and_a_half_days_ago("2 days and a half ago")],
                "cat",
            ),
        ],
    );
    // The Dutch profile reads the later exact length whole too.
    let two_and_a_half_weeks_back = |s: &str| day(s, "2026-06-26T12:00", "2026-06-26T13:00");
    check_filters_and_free(
        &["nl"],
        &[
            (
                "1 maand en vandaag. 2 weken en een half geleden",
                vec![length("1 maand"), today("vandaag"), two_and_a_half_weeks_back("2 weken en een half geleden")],
                "",
            ),
            (
                "1 maand en morgen\n2 weken en een half geleden",
                vec![length("1 maand"), tomorrow("morgen"), two_and_a_half_weeks_back("2 weken en een half geleden")],
                "",
            ),
            (
                "1 week and cat 2 days and a half ago",
                vec![length("1 week"), two_and_a_half_days_ago("2 days and a half ago")],
                "and cat",
            ),
        ],
    );
}

/// A second length after the phrase is no part of the first one: the
/// half tail belongs to the unit right before it, so the first length
/// reads whole when it is exact, as a week is, or not at all when it
/// is not, as a month is not, and the second length reads alone.
#[test]
fn a_second_length_after_the_phrase_reads_alone() {
    use QueryComparisonOp::{Eq, Range};
    let day = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    let three_days_ago = |s: &str| day(s, "2026-07-11T00:00", "2026-07-12T00:00");
    let in_three_days = |s: &str| day(s, "2026-07-17T00:00", "2026-07-18T00:00");
    let week_and_a_half_back = |s: &str| day(s, "2026-07-03T12:00", "2026-07-03T13:00");
    check_filters_and_free(
        &["nl"],
        &[
            (
                "1 week en een half geleden vs 3 dagen geleden",
                vec![week_and_a_half_back("1 week en een half geleden"), three_days_ago("3 dagen geleden")],
                "vs",
            ),
            (
                "1 week en een half geleden 3 dagen geleden",
                vec![week_and_a_half_back("1 week en een half geleden"), three_days_ago("3 dagen geleden")],
                "",
            ),
            (
                "een week en een half geleden 3 dagen geleden",
                vec![week_and_a_half_back("een week en een half geleden"), three_days_ago("3 dagen geleden")],
                "",
            ),
            (
                "1 maand en een half geleden 2 weken geleden",
                vec![day("2 weken geleden", "2026-06-29T00:00", "2026-07-06T00:00")],
                "1 maand half geleden",
            ),
            (
                "1 week en een half geleden over 3 dagen",
                vec![week_and_a_half_back("1 week en een half geleden"), in_three_days("over 3 dagen")],
                "",
            ),
            (
                "1 week en een half geleden 2 weken",
                vec![week_and_a_half_back("1 week en een half geleden"), ("2 weken".to_owned(), Eq, None, None)],
                "",
            ),
            (
                "1 week and a half ago in 3 days",
                vec![week_and_a_half_back("1 week and a half ago"), in_three_days("in 3 days")],
                "",
            ),
            (
                "1 week and a half ago vs 3 days ago",
                vec![week_and_a_half_back("1 week and a half ago"), three_days_ago("3 days ago")],
                "vs",
            ),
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
    // A spelled amount of an inexact unit, or before a tail in another
    // language, reads in no profile.
    check_refused(
        &LANGUAGES,
        &[
            ("three months and a half ago", "months", "ago"),
            ("dos semanas and a half ago", "semanas", "ago"),
            ("twee weken and a half ago", "weken", "ago"),
            ("een week and a half ago", "week", "ago"),
        ],
    );
    // A spelled amount of an exact unit reads as its digits do.
    check_like_decimal(
        &LANGUAGES,
        &["{} ago"],
        &[
            ("two weeks and a half", "2 weeks and a half"),
            ("two days and a half", "2 days and a half"),
            ("three months and a half", "3 months and a half"),
            ("one week and a half", "1 week and a half"),
        ],
    );
}

#[test]
fn a_half_tail_reads_as_its_decimal_twin() {
    // Only a tail in the phrase's own language reads as the decimal
    // twin does; a Spanish tail before `geleden` or `ago` stays free
    // text whole, as the refused checks above hold.
    check_like_decimal(
        &LANGUAGES,
        &["{} geleden"],
        &[
            ("1 week en een half", "1,5 weken"),
            ("een week en een half", "1,5 weken"),
            ("1 week en half", "1,5 weken"),
            ("1 maand en een half", "1,5 maand"),
            ("een maand en een half", "1,5 maand"),
        ],
    );
    check_like_decimal(
        &LANGUAGES,
        &["{} ago"],
        &[("1 week and a half", "1.5 weeks"), ("a week and a half", "1.5 weeks")],
    );
    check_like_decimal(&LANGUAGES, &["less than {} ago"], &[("1 week and a half", "1.5 weeks")]);
}

/// One line break joins as a space does, as in a grammar mention, so a
/// tail split by one still reads or is refused with its length. A
/// sentence break inside the tail keeps the length before `geleden` or
/// in English before `ago`, while in `es` and `nl` a trailing half in
/// the same paragraph before `ago` still refuses the whole phrase so
/// bare `ago` is not read as August; a paragraph break or a sentence
/// break right before `Ago` keeps both filters.
#[test]
fn a_broken_tail_keeps_the_length_before_it() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let august = |s: &str| (s.to_owned(), Range, Some(local("2026-08-01T00:00")), Some(local("2026-09-01T00:00")));
    let week_and_a_half_back =
        |s: &str| (s.to_owned(), Range, Some(local("2026-07-03T12:00")), Some(local("2026-07-03T13:00")));
    check_filters_and_free(
        &["en"],
        &[
            ("1 week en\neen half geleden", vec![], "1 week en een half geleden"),
            ("1 week en een\nhalf geleden", vec![], "1 week en een half geleden"),
            ("1 week y\nmedia geleden", vec![], "1 week y media geleden"),
            ("1 maand. En een half geleden", vec![], "1 maand En een half geleden"),
            ("1 week en een. Half geleden", vec![length("1 week")], "en een Half geleden"),
            ("1 week and. A half ago", vec![length("1 week")], "half ago"),
            ("1 week and a. Half ago", vec![length("1 week")], "Half ago"),
            ("1 week y: media ago", vec![length("1 week")], "y media ago"),
            ("1 week. And a half ago", vec![length("1 week")], "half ago"),
            ("1 week! And a half ago", vec![length("1 week")], "half ago"),
            ("1 week? And a half ago", vec![length("1 week")], "half ago"),
            ("1 week; and a half ago", vec![length("1 week")], "half ago"),
            ("1 week: y media ago", vec![length("1 week")], "y media ago"),
            ("1 month. And a half ago", vec![length("1 month")], "half ago"),
            ("1 hour. And a half ago", vec![length("1 hour")], "half ago"),
        ],
    );
    check_refused(
        &["es", "nl"],
        &[
            ("1 week and. A half ago", "week", "ago"),
            ("1 week and a. Half ago", "week", "ago"),
            ("1 week y: media ago", "week", "ago"),
            ("1 week. And a half ago", "week", "ago"),
            ("1 week! And a half ago", "week", "ago"),
            ("1 week? And a half ago", "week", "ago"),
            ("1 week; and a half ago", "week", "ago"),
            ("1 week: y media ago", "week", "ago"),
            ("1 month. And a half ago", "month", "ago"),
            ("1 hour. And a half ago", "hour", "ago"),
        ],
    );
    check_filters_and_free(
        &["es"],
        &[
            ("1 week en\neen half geleden", vec![], "1 week een half geleden"),
            ("1 week en een\nhalf geleden", vec![], "1 week een half geleden"),
            ("1 week y\nmedia geleden", vec![], "1 week media geleden"),
            ("1 maand. En een half geleden", vec![], "1 maand een half geleden"),
            ("1 week en een. Half geleden", vec![length("1 week")], "een Half geleden"),
            ("1 week.\n\nAnd a half ago", vec![length("1 week"), august("ago")], "And half"),
            ("1 week and a half. Ago", vec![length("1 week and a half"), august("Ago")], ""),
        ],
    );
    check_filters_and_free(
        &["nl"],
        &[
            ("1 week en\neen half geleden", vec![week_and_a_half_back("1 week en\neen half geleden")], ""),
            ("1 week en een\nhalf geleden", vec![week_and_a_half_back("1 week en een\nhalf geleden")], ""),
            ("1 week y\nmedia geleden", vec![], "1 week y media geleden"),
            ("1 maand. En een half geleden", vec![length("1 maand")], "half geleden"),
            ("1 week en een. Half geleden", vec![length("1 week")], "Half geleden"),
            ("1 week.\n\nAnd a half ago", vec![length("1 week"), august("ago")], "And a half"),
            ("1 week and a half. Ago", vec![length("1 week and a half"), august("Ago")], ""),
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
/// duration, a length on the line before `geleden` reads across the
/// line break as it reads on one line, and a clock half length still
/// moves the reference time. A quantity with a half after it reads no
/// whole unit (`3 meter en een half`), a length in one language before
/// the other language's `ago` stays free text whole, and a clock
/// length whose tail stands before `geleden` keeps its duration. A
/// half-tailed length that moves a day after another relation (`een
/// maand en een half na vandaag`) is refused whole by the pass over
/// refused lengths, so no quantity reads its first length back.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Range};
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let range = |s: &str, start: &str, end: &str| (s.to_owned(), Range, Some(local(start)), Some(local(end)));
    check_filters_and_free(
        &["nl"],
        &[
            ("1 week geleden", vec![range("1 week geleden", "2026-07-06T00:00", "2026-07-13T00:00")], ""),
            ("1,5 week geleden", vec![range("1,5 week geleden", "2026-07-03T12:00", "2026-07-03T13:00")], ""),
            ("1 week and a half geleden", vec![length("1 week and a half")], "geleden"),
            ("een maand en een half na vandaag", vec![], "maand half vandaag"),
            (
                "1 week en een half\ngeleden",
                vec![range("1 week en een half\ngeleden", "2026-07-03T12:00", "2026-07-03T13:00")],
                "",
            ),
            ("een week en een half", vec![length("een week en een half")], ""),
            ("1,5 uur geleden", vec![range("1,5 uur geleden", "2026-07-13T22:30", "2026-07-13T23:30")], ""),
            (
                "1 uur en een half geleden",
                vec![range("1 uur en een half geleden", "2026-07-13T22:30", "2026-07-13T23:30")],
                "",
            ),
            ("3 meter en een half", vec![], "3 meter half"),
            ("1 semana y media ago", vec![], "1 semana y media ago"),
            ("1 hour, and a half geleden", vec![length("1 hour")], "and a half geleden"),
        ],
    );
    check_filters_and_free(
        &["en"],
        &[
            ("1 week geleden", vec![length("1 week")], "geleden"),
            ("1,5 week geleden", vec![length("1,5 week")], "geleden"),
            ("a week and a half", vec![length("a week and a half")], ""),
            ("3 meter en een half", vec![], "3 meter en een half"),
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
            ("3 meter en een half", vec![], "3 meter een half"),
            ("1 semana y media ago", vec![], "1 semana media ago"),
            ("1 hour, and a half geleden", vec![length("1 hour")], "and half geleden"),
        ],
    );
}
