//! A length the grammar cannot move a day by exactly, with no comparison
//! before it (`1.5 months after today`, `0.001 days after today`, `1.5
//! years ago`), is refused as a whole: the query keeps the phrase as free
//! text and reads no bound from the day after `after`, `before` or
//! `from`, nor an `ago` month. The refused lengths are a fraction of a
//! month, a year, a weekend or a working day. Days that come to no whole
//! second (`0.001 days after today`) move to the second they land in, as
//! a fraction of a second does. A whole length and a clock length next to
//! them still read as before.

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
/// keeps both the length and the word it is moved from.
fn check_refused(languages: &[&str], want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for &(query, length, day) in want {
            let (filters, free) = rows(&analyzer, query);
            if !filters.is_empty() || !free.contains(length) || !free.contains(day) {
                failures.push(format!(
                    "{language} {query:?}:\n   got {filters:?}, free {free:?}\n  want no filter, free text with {length:?} and {day:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_refused_length_moving_a_day_leaves_the_whole_phrase_as_free_text() {
    check_refused(
        &["en", "es"],
        &[
            ("1.5 months after today", "1.5 months", "today"),
            ("1.5 months before today", "1.5 months", "today"),
            ("1.5 months from today", "1.5 months", "today"),
            ("1.5 months after tomorrow", "1.5 months", "tomorrow"),
            ("1.5 months from tomorrow", "1.5 months", "tomorrow"),
            ("1.5 MONTHS AFTER TODAY", "1.5 MONTHS", "TODAY"),
            ("1.5 months after today.", "1.5 months", "today"),
            ("reports 1.5 months after today", "1.5 months", "today"),
            ("1.5 years after today", "1.5 years", "today"),
            ("1.5 years before today", "1.5 years", "today"),
            ("1.5 business days after today", "1.5 business days", "today"),
            ("1.5 working days after today", "1.5 working days", "today"),
            ("1.5 weekends after today", "1.5 weekends", "today"),
            // Free text splits a written date into its numbers.
            ("1.5 months after 2026-07-01", "1.5 months", "2026 07 01"),
            ("1.5 months before 2026-07-01", "1.5 months", "2026 07 01"),
            ("1.5 months after the 2026-07-01", "1.5 months", "2026 07 01"),
            ("1,5 meses después de hoy", "1,5 meses", "hoy"),
            ("1,5 meses antes de hoy", "1,5 meses", "hoy"),
            ("1,5 años antes de navidad", "1,5 años", "navidad"),
            ("1,5 meses después del 2026-07-01", "1,5 meses", "2026 07 01"),
            ("1,5 meses antes del 2026-07-01", "1,5 meses", "2026 07 01"),
            ("1,5 días hábiles después de hoy", "1,5 días hábiles", "hoy"),
            ("1 month and 1.5 years after today", "1 month", "today"),
        ],
    );
}

/// `ago` and `in` take the same lengths and refuse the same ones.
#[test]
fn a_refused_length_from_now_leaves_the_whole_phrase_as_free_text() {
    check_refused(
        &["en", "es"],
        &[
            ("1.5 months ago", "1.5 months", ""),
            ("1.5 years ago", "1.5 years", ""),
            ("1.5 business days ago", "1.5 business days", ""),
            ("in 1.5 months", "1.5 months", ""),
            ("in 1.5 years", "1.5 years", ""),
            ("in 1.5 business days", "1.5 business days", ""),
            ("1.5 months from now", "1.5 months", "now"),
            ("en 1,5 meses", "1,5 meses", ""),
            ("hace 1,5 años", "1,5 años", ""),
        ],
    );
}

/// The Dutch profile reads a length `na`, `voor` or `vanaf` a day, and
/// `geleden` or `over` one, and refuses the same lengths.
#[test]
fn a_refused_dutch_length_leaves_the_whole_phrase_as_free_text() {
    check_refused(
        &["nl"],
        &[
            ("1,5 maand na vandaag", "1,5 maand", "vandaag"),
            ("1,5 jaar voor vandaag", "1,5 jaar", "vandaag"),
            ("1,5 maand vanaf vandaag", "1,5 maand", "vandaag"),
            ("1,5 maand na 2026-07-01", "1,5 maand", "2026 07 01"),
            ("1,5 maand voor kerst", "1,5 maand", "kerst"),
            ("1,5 werkdag na vandaag", "1,5 werkdag", "vandaag"),
            ("1,5 maand geleden", "1,5 maand", ""),
            ("over 1,5 maand", "1,5 maand", ""),
        ],
    );
}

/// Days that come to no whole second move the day's 00:00, or now, to
/// the second the moved instant lands in: 0.001 days is 86.4 seconds, so
/// `0.001 days after today` is 00:01:26 and `0.001 days ago` is 23:58:33.
#[test]
fn days_that_come_to_no_whole_second_read_the_second_they_land_in() {
    use QueryComparisonOp::Range;
    let mut failures = Vec::new();
    for (languages, query, start) in [
        (&["en", "es"][..], "0.001 days after today", "2026-07-14T00:01:26"),
        (&["en", "es"], "0.001 days before today", "2026-07-13T23:58:33"),
        (&["en", "es"], "0,001 días después de hoy", "2026-07-14T00:01:26"),
        (&["en", "es"], "0.001 days ago", "2026-07-13T23:58:33"),
        (&["en", "es"], "in 0.001 days", "2026-07-14T00:01:26"),
        (&["en", "es"], "0.001 days after the day after tomorrow", "2026-07-16T00:01:26"),
        (&["nl"], "0,001 dag na vandaag", "2026-07-14T00:01:26"),
    ] {
        for language in languages {
            let row = (query.to_owned(), Range, Some(local(start)), Some(local(start) + 1));
            let got = rows(&analyzer(language), query);
            if got != (vec![row.clone()], String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want [{row:?}]"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole length still moves the day, a clock length moves the day's
/// 00:00, and a bare relation still bounds the query.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Gte, Range};
    let tomorrow = Some(local("2026-07-15T00:00"));
    let want: [(&str, Vec<Row>); 9] = [
        (
            "3 months after today",
            vec![(
                "3 months after today".into(),
                Range,
                Some(local("2026-10-14T00:00")),
                Some(local("2026-10-15T00:00")),
            )],
        ),
        (
            "3 months from today",
            vec![(
                "3 months from today".into(),
                Range,
                Some(local("2026-10-14T00:00")),
                Some(local("2026-10-15T00:00")),
            )],
        ),
        (
            "3 months before 2026-07-01",
            vec![(
                "3 months before 2026-07-01".into(),
                Range,
                Some(local("2026-04-01T00:00")),
                Some(local("2026-04-02T00:00")),
            )],
        ),
        (
            "1.5 fortnights after today",
            vec![(
                "1.5 fortnights after today".into(),
                Range,
                Some(local("2026-08-04T00:00")),
                Some(local("2026-08-05T00:00")),
            )],
        ),
        (
            "3 months ago",
            vec![("3 months ago".into(), Range, Some(local("2026-04-01T00:00")), Some(local("2026-05-01T00:00")))],
        ),
        (
            "3 meses después de hoy",
            vec![(
                "3 meses después de hoy".into(),
                Range,
                Some(local("2026-10-14T00:00")),
                Some(local("2026-10-15T00:00")),
            )],
        ),
        (
            "1.5 hours after today",
            vec![(
                "1.5 hours after today".into(),
                Range,
                Some(local("2026-07-14T01:30")),
                Some(local("2026-07-14T02:30")),
            )],
        ),
        (
            "36 hours after today",
            vec![(
                "36 hours after today".into(),
                Range,
                Some(local("2026-07-15T12:00")),
                Some(local("2026-07-15T13:00")),
            )],
        ),
        (
            "1.5 kg after today",
            vec![("1.5 kg (not temporal)".into(), Eq, None, None), ("after today".into(), Gte, tomorrow, None)],
        ),
    ];
    check_rows(&["en", "es"], &want);
}

/// The phrase may cross one line break, as a grammar mention may, and is
/// refused as on one line. A paragraph break ends it, so the day after it
/// still bounds the query.
#[test]
fn a_paragraph_break_ends_the_refused_phrase() {
    let after_today = ("after today".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-15T00:00")), None);
    for language in ["en", "es"] {
        let (filters, _) = rows(&analyzer(language), "1.5 months\nafter today");
        assert_eq!(filters, vec![], "{language}");
        let (filters, _) = rows(&analyzer(language), "1.5 months\n\nafter today");
        assert_eq!(filters.last(), Some(&after_today), "{language}");
    }
}

/// The Dutch whole lengths next to the refused ones.
#[test]
fn neighbouring_dutch_forms_keep_their_filters() {
    use QueryComparisonOp::Range;
    let want: [(&str, Vec<Row>); 2] = [
        (
            "3 maanden na vandaag",
            vec![(
                "3 maanden na vandaag".into(),
                Range,
                Some(local("2026-10-14T00:00")),
                Some(local("2026-10-15T00:00")),
            )],
        ),
        (
            "3 maanden na 2026-07-01",
            vec![(
                "3 maanden na 2026-07-01".into(),
                Range,
                Some(local("2026-10-01T00:00")),
                Some(local("2026-10-02T00:00")),
            )],
        ),
    ];
    check_rows(&["nl"], &want);
}

/// Only the length just before the relation, with the parts joined to it
/// by `and`, is refused with the day: a length or a comparison written
/// before it with no joining word is its own mention and keeps its
/// filter, and the refused length stays free text.
#[test]
fn an_earlier_mention_keeps_its_filter() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt};
    let want: [(&str, Row, &str); 6] = [
        ("2 days 1.5 months after today", ("2 days".into(), Eq, None, None), "1.5 months"),
        ("3 months 1.5 months after today", ("3 months".into(), Eq, None, None), "1.5 months"),
        ("reports from 2 days 1.5 years before today", ("from 2 days".into(), Gte, None, None), "1.5 years"),
        ("less than 3 days 1.5 months after today", ("less than 3 days".into(), Lt, None, None), "1.5 months"),
        ("more than 2 weeks 1.5 months after today", ("more than 2 weeks".into(), Gt, None, None), "1.5 months"),
        (
            "less than 3 kg 1.5 months after today",
            ("less than 3 kg (not temporal)".into(), Lt, None, None),
            "1.5 months",
        ),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for (query, row, length) in &want {
            let (filters, free) = rows(&analyzer, query);
            if filters != [row.clone()] || !free.contains(length) {
                failures.push(format!(
                    "{language} {query:?}:\n   got {filters:?}, free {free:?}\n  want [{row:?}], free text with {length:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each query reads as the filters given, with no free text, in each of
/// `languages`.
fn check_rows(languages: &[&str], want: &[(&str, Vec<Row>)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for (query, rows_want) in want {
            let got = rows(&analyzer, query);
            if got != (rows_want.clone(), String::new()) {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {rows_want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_sentence_break_keeps_both_filters() {
    use QueryComparisonOp::{Eq, Gte};
    let expected = vec![
        ("1.5 months".to_owned(), Eq, None, None),
        ("After today".to_owned(), Gte, Some(local("2026-07-15T00:00")), None),
    ];
    for separator in [". ", "! ", "? "] {
        let query = format!("1.5 months{separator}After today");
        check_rows(&["en", "es"], &[(&query, expected.clone())]);
    }
}

#[test]
fn a_compound_day_belongs_to_the_outer_relation() {
    check_refused(
        &["en", "es"],
        &[
            ("1.5 months after the day after tomorrow", "1.5 months", "tomorrow"),
            ("1.5 months before the day before yesterday", "1.5 months", "yesterday"),
            ("1.5 months, after today", "1.5 months", "today"),
        ],
    );
}

#[test]
fn an_exact_move_from_a_compound_day_keeps_its_range() {
    let query = "3 months after the day after tomorrow";
    check_rows(
        &["en", "es"],
        &[(
            query,
            vec![(
                query.into(),
                QueryComparisonOp::Range,
                Some(local("2026-10-16T00:00")),
                Some(local("2026-10-17T00:00")),
            )],
        )],
    );
}

#[test]
fn a_conjunction_cannot_join_lengths_across_sentences() {
    use QueryComparisonOp::{Eq, Gt};
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (query, expected, op) in [
            ("more than 2 days. And 1.5 months after today", "more than 2 days", Gt),
            // One line break joins as a space does (`moved_day_line_break`);
            // a paragraph break does not.
            ("2 days\n\nand 1.5 months after today", "2 days", Eq),
            ("2 days and\n\n1.5 months after today", "2 days", Eq),
            ("2 days! And 1.5 months after today", "2 days", Eq),
            ("2 days and. 1.5 months after today", "2 days", Eq),
            ("2 days\u{2029}and 1.5 months after today", "2 days", Eq),
        ] {
            let plan = analyzer.analyze(query).unwrap();
            let [filter] = plan.filters.as_slice() else {
                panic!("{language} {query:?}: {:?}", rows(&analyzer, query))
            };
            assert_eq!(filter.surface, expected, "{language} {query:?}");
            assert_eq!(filter.comparison, op, "{language} {query:?}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query:?}") };
            assert_eq!(t.duration_ms, Some(172_800_000));
            assert!(plan.free_text.contains("1.5 months") && plan.free_text.contains("today"), "{language} {query:?}");
        }
    }
}

#[test]
fn lengths_joined_within_the_phrase_stay_together() {
    check_refused(
        &["en", "es"],
        &[
            ("2 days and 1.5 months after today", "2 days", "today"),
            ("2 days, and 1.5 months after today", "2 days", "today"),
            ("2 days and\u{a0}1.5 months after today", "2 days", "today"),
        ],
    );
}

/// A sentence break inside a part ends the length: an amount closing one
/// sentence and a unit opening the next are no length, so the day after
/// the relation still bounds the query.
#[test]
fn a_sentence_break_between_amount_and_unit_keeps_the_day() {
    let after = |day: &str| (QueryComparisonOp::Gte, Some(local(day)), None);
    let mut failures = Vec::new();
    for (language, query, day, want) in [
        ("en", "version 1.5. Months after today", "after today", after("2026-07-15T00:00")),
        ("en", "score 1.5! months after today", "after today", after("2026-07-15T00:00")),
        ("en", "release 2.5. weeks after 2026-07-01", "after 2026-07-01", after("2026-07-02T00:00")),
        ("en", "1.5 business. days after today", "after today", after("2026-07-15T00:00")),
        ("en", "version 1.5.\nmonths after today", "after today", after("2026-07-15T00:00")),
        ("es", "versión 1,5. meses después de hoy", "después de hoy", after("2026-07-15T00:00")),
        ("nl", "versie 1,5. maanden na vandaag", "na vandaag", after("2026-07-15T00:00")),
    ] {
        let (filters, free) = rows(&analyzer(language), query);
        let found = filters.iter().any(|(surface, op, start, end)| surface == day && (*op, *start, *end) == want);
        if !found {
            failures.push(format!("{language} {query:?}:\n   got {filters:?}, free {free:?}\n  want {day:?} {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
