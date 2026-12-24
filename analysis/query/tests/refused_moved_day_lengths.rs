//! `less than` or `more than` a length the grammar cannot move a day by
//! exactly (`less than 1.5 months after today`, a fraction of a month, a
//! year or a working day) is refused as a whole: the query keeps the
//! phrase as free text and reads no bound from the day after `after` or
//! `before`. So is `less than` days that come to no whole second, a
//! window with no end inside a second, while `more than` them bounds the
//! second the moved instant lands in. Both default profiles read it the
//! same way, and the whole lengths next to it still read.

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
/// keeps both the length and the day.
fn check_refused(languages: &[&str], want: &[(&str, &str, &str)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for &(query, length, day) in want {
            let (filters, free) = rows(&analyzer, query);
            if !filters.is_empty() || !free.contains(length) || !free.ends_with(day) {
                failures.push(format!(
                    "{language} {query:?}:\n   got {filters:?}, free {free:?}\n  want no filter, free text with {length:?} ending in {day:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_refused_length_leaves_the_whole_phrase_as_free_text() {
    check_refused(
        &["en", "es"],
        &[
            ("less than 1.5 months after today", "1.5 months", "today"),
            ("more than 1.5 months after today", "1.5 months", "today"),
            ("less than 1.5 months after tomorrow", "1.5 months", "tomorrow"),
            ("Less Than 1.5 Months After Today", "1.5 Months", "Today"),
            ("less than 1.5 months after today.", "1.5 months", "today"),
            ("less than 1.5 years after today", "1.5 years", "today"),
            ("more than 1.5 years before today", "1.5 years", "today"),
            ("less than 1.5 business days after today", "1.5 business days", "today"),
            ("less than 1 month and 1.5 years after today", "1 month", "today"),
            ("less than 0.001 days after today", "0.001 days", "today"),
            // Free text splits a written date into its numbers.
            ("less than 1.5 months after 2026-07-01", "1.5 months", "2026 07 01"),
            ("less than 1.5 months after the 2026-07-01", "1.5 months", "2026 07 01"),
            ("reports less than 1.5 months after today", "1.5 months", "today"),
            ("menos de 1,5 meses después de hoy", "1,5 meses", "hoy"),
            ("más de 1,5 meses después de hoy", "1,5 meses", "hoy"),
            ("menos de 1,5 días hábiles después de hoy", "1,5 días hábiles", "hoy"),
            ("less than 1.5 quarters after today", "1.5 quarters", "today"),
            ("more than 1.5 quarters after today", "1.5 quarters", "today"),
            ("less than three and a half months after today", "half months", "today"),
            ("menos de 1,5 días laborables después de hoy", "1,5 días laborables", "hoy"),
            ("más de 1,5 días laborables después de hoy", "1,5 días laborables", "hoy"),
            ("menos de 1,5 trimestres después de hoy", "1,5 trimestres", "hoy"),
            ("no less than 1.5 months after today", "1.5 months", "today"),
            ("not less than 1.5 months after today", "1.5 months", "today"),
            ("no menos de 1,5 meses después de hoy", "1,5 meses", "hoy"),
            ("less than 1.5 months before today", "1.5 months", "today"),
            ("less than 1.5 months from today", "1.5 months", "today"),
            ("menos de 1,5 meses antes de hoy", "1,5 meses", "hoy"),
            ("menos de un mes y cuarto después de hoy", "cuarto", "hoy"),
            ("menos de dos meses y cuarto después de hoy", "meses", "hoy"),
            ("más de un mes y cuarto después de hoy", "cuarto", "hoy"),
            ("menos de 1,5 meses y cuarto después de hoy", "1,5 meses", "hoy"),
            ("menos de un mes y medio después de hoy", "medio", "hoy"),
            ("less than 3 months and a quarter after today", "3 months", "today"),
            ("less than a month and a quarter after today", "month", "today"),
            ("less than 3 months and a half after today", "3 months", "today"),
            ("less than 1.5 months and 2 days and 3 hours after today", "1.5 months", "today"),
            ("more than 1.5 months and 2 days and 3 hours before today", "1.5 months", "today"),
            ("menos de 1,5 meses y 2 días y 3 horas después de hoy", "1,5 meses", "hoy"),
            ("less than .5 months after today", "5 months", "today"),
            ("less than .5 years after today", "5 years", "today"),
            ("menos de ,5 meses después de hoy", "5 meses", "hoy"),
            ("less than 1.5 months after the day after tomorrow", "1.5 months", "tomorrow"),
            ("more than 1.5 months before the day before yesterday", "1.5 months", "yesterday"),
            ("less than 1.5 months after tomorrow morning", "1.5 months", "morning"),
            ("less than 1.5 months after tomorrow evening", "1.5 months", "evening"),
            ("less than 1.5 months after today morning", "1.5 months", "morning"),
            ("less than 1.5 months after friday morning", "1.5 months", "morning"),
            ("less than 1.5 months after christmas morning", "1.5 months", "morning"),
            ("less than 1.5 months after now", "1.5 months", "now"),
            ("less than 1.5 hours after now", "1.5 hours", "now"),
            ("no less than 1.5 months after now", "1.5 months", "now"),
        ],
    );
}

/// The Dutch profile reads `minder dan` and `meer dan` a length `na` or
/// `voor` a day with the same rule, and refuses the same lengths.
#[test]
fn a_refused_dutch_length_leaves_the_whole_phrase_as_free_text() {
    check_refused(
        &["nl"],
        &[
            ("minder dan 1,5 maand na vandaag", "1,5 maand", "vandaag"),
            ("meer dan 1,5 maand na vandaag", "1,5 maand", "vandaag"),
            ("meer dan 1,5 jaar voor vandaag", "1,5 jaar", "vandaag"),
            ("minder dan 1,5 kwartaal na vandaag", "1,5 kwartaal", "vandaag"),
            ("minder dan 1,5 weekdag na vandaag", "1,5 weekdag", "vandaag"),
            ("minder dan 1,5 weekdagen na vandaag", "1,5 weekdagen", "vandaag"),
            ("minder dan 1,5 weekenden na vandaag", "1,5 weekenden", "vandaag"),
            ("niet minder dan 1,5 maand na vandaag", "1,5 maand", "vandaag"),
            ("minder dan 1,5 maand voor vandaag", "1,5 maand", "vandaag"),
            ("minder dan anderhalve maand na vandaag", "anderhalve maand", "vandaag"),
            ("niet minder dan anderhalve maand na vandaag", "anderhalve maand", "vandaag"),
            ("minder dan een maand en een kwart na vandaag", "kwart", "vandaag"),
            ("minder dan een maand en een half na vandaag", "half", "vandaag"),
            ("minder dan 1,5 maand en 2 dagen en 3 uur na vandaag", "1,5 maand", "vandaag"),
            ("minder dan ,5 maand na vandaag", "5 maand", "vandaag"),
        ],
    );
}

/// A whole length still moves the day, a bare relation still bounds it,
/// a comparison that is no length of time keeps its own filter, and
/// `more than` days that come to no whole second bound the second the
/// moved instant lands in, 86.4 seconds on for 0.001 days.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    let tomorrow = Some(local("2026-07-15T00:00"));
    let want: [(&str, Vec<Row>); 8] = [
        (
            "more than 0.001 days after today",
            vec![("more than 0.001 days after today".into(), Gt, Some(local("2026-07-14T00:01:26")), None)],
        ),
        (
            "less than 3 months after today",
            vec![("less than 3 months after today".into(), Range, tomorrow, Some(local("2026-10-14T00:00")))],
        ),
        (
            "more than 3 months before today",
            vec![("more than 3 months before today".into(), Lt, None, Some(local("2026-04-14T00:00")))],
        ),
        (
            "menos de 3 meses después de hoy",
            vec![("menos de 3 meses después de hoy".into(), Range, tomorrow, Some(local("2026-10-14T00:00")))],
        ),
        ("after today", vec![("after today".into(), Gte, tomorrow, None)]),
        // A fraction of an hour is exact; the grammar refuses the mix of a
        // month and hours for another reason, and each part reads alone.
        (
            "less than 1 month and 2.5 hours after christmas",
            vec![
                ("less than 1 month and 2.5 hours".into(), Lt, None, None),
                ("after christmas".into(), Gte, Some(local("2026-12-26T00:00")), None),
            ],
        ),
        // A fraction of a day is that many hours, so a month and a fraction
        // of a day is one window from the start of the day.
        (
            "less than 1 month and 1.5 days after christmas",
            vec![(
                "less than 1 month and 1.5 days after christmas".into(),
                Range,
                Some(local("2026-12-25T00:00")),
                Some(local("2027-01-26T12:00")),
            )],
        ),
        (
            "less than 5 dollars after today",
            vec![
                ("less than 5 dollars (not temporal)".into(), Lt, None, None),
                ("after today".into(), Gte, tomorrow, None),
            ],
        ),
    ];
    check_rows(&["en", "es"], &want);
}

/// A comparison whose words before the relation are no length of time,
/// though the last is a unit word, keeps the filters it has without the
/// comparison, including the day after `after`.
#[test]
fn a_comparison_of_no_length_keeps_its_filters() {
    let analyzer = analyzer("en");
    for query in ["less than 5 reports on weekends after today", "less than 5 reports on weekend after today"] {
        let (filters, _) = rows(&analyzer, query);
        let (without, _) = rows(&analyzer, query.trim_start_matches("less than "));
        assert_eq!(filters, without, "{query:?}");
        let after_today = ("after today".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-15T00:00")), None);
        assert!(filters.contains(&after_today), "{query:?}: {filters:?}");
    }
}

/// The phrase may cross one line break, as a grammar mention may, and is
/// refused as on one line. A paragraph break ends it, so the day after it
/// still bounds the query.
#[test]
fn a_paragraph_break_ends_the_refused_phrase() {
    let after_today = ("after today".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-15T00:00")), None);
    for language in ["en", "es"] {
        let (filters, _) = rows(&analyzer(language), "less than 1.5 months\nafter today");
        assert_eq!(filters, vec![], "{language}");
        let (filters, _) = rows(&analyzer(language), "less than 1.5 months\n\nafter today");
        assert_eq!(filters.last(), Some(&after_today), "{language}");
    }
}

/// The Dutch whole lengths and bare relation next to the refused ones.
#[test]
fn neighbouring_dutch_forms_keep_their_filters() {
    use QueryComparisonOp::{Gte, Range};
    let want: [(&str, Vec<Row>); 2] = [
        (
            "minder dan 3 maanden na vandaag",
            vec![(
                "minder dan 3 maanden na vandaag".into(),
                Range,
                Some(local("2026-07-15T00:00")),
                Some(local("2026-10-14T00:00")),
            )],
        ),
        ("na vandaag", vec![("na vandaag".into(), Gte, Some(local("2026-07-15T00:00")), None)]),
    ];
    check_rows(&["nl"], &want);
}

/// A fraction of days that is whole seconds is exact however long it
/// is, so the comparison keeps its reading past the 24.85 days that one
/// count of thousandths of a second can hold: 30.01 days is 720 hours,
/// 14 minutes and 24 seconds.
#[test]
fn a_long_exact_fraction_of_days_keeps_its_reading() {
    use QueryComparisonOp::{Gt, Lt, Range};
    let today = Some(local("2026-07-14T00:00"));
    let want: [(&str, Vec<Row>); 4] = [
        (
            "less than 30.01 days after today",
            vec![("less than 30.01 days after today".into(), Range, today, Some(local("2026-08-13T00:14:24")))],
        ),
        (
            "less than 24.86 days after today",
            vec![("less than 24.86 days after today".into(), Range, today, Some(local("2026-08-07T20:38:24")))],
        ),
        (
            "more than 30.01 days after today",
            vec![("more than 30.01 days after today".into(), Gt, Some(local("2026-08-13T00:14:24")), None)],
        ),
        (
            "more than 30.01 days before today",
            vec![("more than 30.01 days before today".into(), Lt, None, Some(local("2026-06-13T23:45:36")))],
        ),
    ];
    check_rows(&["en", "es", "nl"], &want);
}

/// A modified day (`end of the day`, `start of tomorrow`, `late tomorrow`)
/// is never joined to a moved length by the grammar, so a fractional
/// length before it keeps both its duration filter and the day bound.
#[test]
fn a_fractional_length_before_a_modified_day_keeps_both_filters() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let tomorrow = Some(local("2026-07-15T00:00"));
    let want: [(&str, Vec<Row>); 6] = [
        (
            "less than 1.5 days after the end of the day",
            vec![
                ("less than 1.5 days".into(), Lt, None, None),
                ("after the end of the day".into(), Gte, tomorrow, None),
            ],
        ),
        (
            "more than 1.5 days after the end of the day",
            vec![
                ("more than 1.5 days".into(), Gt, None, None),
                ("after the end of the day".into(), Gte, tomorrow, None),
            ],
        ),
        (
            "less than 1.5 months after the end of the day",
            vec![
                ("less than 1.5 months".into(), Lt, None, None),
                ("after the end of the day".into(), Gte, tomorrow, None),
            ],
        ),
        (
            "more than 1.5 months after the end of today",
            vec![
                ("more than 1.5 months".into(), Gt, None, None),
                ("after the end of today".into(), Gte, tomorrow, None),
            ],
        ),
        (
            "less than 1.5 days after the start of tomorrow",
            vec![
                ("less than 1.5 days".into(), Lt, None, None),
                ("after the start of tomorrow".into(), Gt, tomorrow, None),
            ],
        ),
        (
            "more than 1.5 months after late tomorrow",
            vec![
                ("more than 1.5 months".into(), Gt, None, None),
                ("after late tomorrow".into(), Gte, Some(local("2026-07-16T00:00")), None),
            ],
        ),
    ];
    check_rows(&["en", "es"], &want);
}

/// A possessive day (`today's meeting`, `tomorrow's meeting`) is never
/// joined to a moved length by the grammar, so both the duration filter
/// and the day bound stay.
#[test]
fn a_possessive_day_keeps_both_filters() {
    use QueryComparisonOp::{Gt, Gte, Lt, Range};
    let tomorrow = Some(local("2026-07-15T00:00"));
    let day_after = Some(local("2026-07-16T00:00"));
    let morning = ("morning".to_owned(), Range, Some(8 * 3_600), Some(12 * 3_600));
    let cases: [(&str, Vec<Row>, &str); 5] = [
        (
            "less than 1.5 days after today's meeting",
            vec![("less than 1.5 days".into(), Lt, None, None), ("after today".into(), Gte, tomorrow, None)],
            "meeting",
        ),
        (
            "more than 1.5 days after today's meeting",
            vec![("more than 1.5 days".into(), Gt, None, None), ("after today".into(), Gte, tomorrow, None)],
            "meeting",
        ),
        (
            "less than 1.5 weeks after today's meeting",
            vec![("less than 1.5 weeks".into(), Lt, None, None), ("after today".into(), Gte, tomorrow, None)],
            "meeting",
        ),
        (
            "less than 1.5 days after tomorrow's meeting",
            vec![("less than 1.5 days".into(), Lt, None, None), ("after tomorrow".into(), Gte, day_after, None)],
            "meeting",
        ),
        (
            "less than 1.5 months after tomorrow's morning meeting",
            vec![
                ("less than 1.5 months".into(), Lt, None, None),
                ("after tomorrow".into(), Gte, day_after, None),
                morning,
            ],
            "meeting",
        ),
    ];
    for language in ["en", "es"] {
        let a = analyzer(language);
        for (query, want_rows, want_free) in &cases {
            let (got_rows, got_free) = rows(&a, query);
            assert_eq!(&got_rows, want_rows, "{language} {query:?}");
            assert!(got_free.contains(want_free), "{language} {query:?}: free {got_free:?}");
        }
    }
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

/// The grammar does not move the end of a day by a length, so a length
/// before it reads apart from it, whole or not: the length is a duration
/// and the day bounds the query.
#[test]
fn a_length_before_the_end_of_a_day_keeps_its_filters() {
    use QueryComparisonOp::{Gt, Gte, Lt};
    let end_of_today = ("after the end of the day".to_owned(), Gte, Some(local("2026-07-15T00:00")), None);
    let want: [(&str, Vec<Row>); 3] = [
        (
            "more than 3 days after the end of the day",
            vec![("more than 3 days".into(), Gt, None, None), end_of_today.clone()],
        ),
        (
            "less than 3 days after the end of the day",
            vec![("less than 3 days".into(), Lt, None, None), end_of_today.clone()],
        ),
        (
            "more than 1.5 days after the end of the day",
            vec![("more than 1.5 days".into(), Gt, None, None), end_of_today],
        ),
    ];
    check_rows(&["en", "es", "nl"], &want);
}

/// The grammar moves a day already moved by whole days as it moves any
/// day: `more than 3 days after 2 days ago` is from 2026-07-16 on. A
/// length it cannot move that day by exactly is refused as a whole.
#[test]
fn a_length_after_a_moved_day_moves_it_or_is_refused() {
    let after_moved = |query: &str| (query.to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-16T00:00")), None);
    let want = [
        ("more than 3 days after 2 days ago", vec![after_moved("more than 3 days after 2 days ago")]),
        // The same span in hours bounds the moved instant, where whole days keep the day.
        (
            "more than 72 hours after 2 days ago",
            vec![(
                "more than 72 hours after 2 days ago".to_owned(),
                QueryComparisonOp::Gt,
                Some(local("2026-07-15T00:00")),
                None,
            )],
        ),
        ("más de 3 días después de hace 2 días", vec![after_moved("más de 3 días después de hace 2 días")]),
    ];
    check_rows(&["en", "es", "nl"], &want);
    check_refused(&["en", "es", "nl"], &[("1.5 months after 2 days ago", "1.5 months", "2 days ago")]);
}

/// A comparison of something other than a length (`less than 5 dollars
/// per day`) leaves the day after it alone: `after today` keeps its
/// filter.
#[test]
fn a_comparison_of_an_amount_keeps_the_day_after_it() {
    for (query, day) in [
        ("hotels less than 5 dollars per day after today", "after today"),
        ("less than 3 rooms per day after christmas", "after christmas"),
    ] {
        let plan = analyzer("en").analyze(query).unwrap();
        assert!(plan.filters.iter().any(|f| f.surface == day), "{query}: {:?}", plan.filters);
    }
}

/// An exact fractional day or week bound that the grammar already moved a
/// day by keeps both its moved window and a trailing day-part filter.
#[test]
fn an_exact_moved_day_before_a_day_part_keeps_both_filters() {
    use QueryComparisonOp::{Gte, Lte, Range};
    let morning = ("morning".to_owned(), Range, Some(8 * 3_600), Some(12 * 3_600));
    let afternoon = ("afternoon".to_owned(), Range, Some(12 * 3_600), Some(16 * 3_600));
    let want: [(&str, Vec<Row>); 6] = [
        (
            "at most 1.5 days after tomorrow morning",
            vec![
                ("at most 1.5 days after tomorrow".into(), Lte, None, Some(local("2026-07-16T12:00"))),
                morning.clone(),
            ],
        ),
        (
            "no more than 1.5 days after tomorrow morning",
            vec![
                ("no more than 1.5 days after tomorrow".into(), Lte, None, Some(local("2026-07-16T12:00"))),
                morning.clone(),
            ],
        ),
        (
            "at most 1.5 days after today afternoon",
            vec![("at most 1.5 days after today".into(), Lte, None, Some(local("2026-07-15T12:00"))), afternoon],
        ),
        (
            "at most 1.5 weeks after tomorrow morning",
            vec![
                ("at most 1.5 weeks after tomorrow".into(), Lte, None, Some(local("2026-07-25T12:00"))),
                morning.clone(),
            ],
        ),
        (
            "at most 0.5 days before tomorrow morning",
            vec![
                ("at most 0.5 days before tomorrow".into(), Gte, Some(local("2026-07-14T12:00")), None),
                morning.clone(),
            ],
        ),
        (
            "at most 1.5 days after friday morning",
            vec![("at most 1.5 days after friday".into(), Lte, None, Some(local("2026-07-18T12:00"))), morning.clone()],
        ),
    ];
    check_rows(&["en", "es"], &want);
    check_rows(
        &["en"],
        &[(
            "at most 1.5 days after tomorrow morning and after friday",
            vec![
                ("at most 1.5 days after tomorrow".into(), Lte, None, Some(local("2026-07-16T12:00"))),
                morning,
                ("after friday".into(), Gte, Some(local("2026-07-18T00:00")), None),
            ],
        )],
    );
}

/// Whole-valued slash fractions (`4/2`, `2/2`, `4/4`) are whole numbers, so
/// they keep both their duration reading and the day bound after them.
#[test]
fn a_whole_slash_amount_of_quarters_keeps_its_filters() {
    use QueryComparisonOp::{Eq, Gte, Lt};
    let after_hoy = ("después de hoy".to_owned(), Gte, Some(local("2026-07-15T00:00")), None);
    let cases = [
        ("4/2 quarters después de hoy", "4/2 quarters", Eq, "P6M", 15_552_000_000),
        ("2/2 quarters después de hoy", "2/2 quarters", Eq, "P3M", 7_776_000_000),
        ("4/4 quarters después de hoy", "4/4 quarters", Eq, "P3M", 7_776_000_000),
        ("less than 4/2 quarters después de hoy", "less than 4/2 quarters", Lt, "P6M", 15_552_000_000),
    ];
    for language in ["en", "es"] {
        let a = analyzer(language);
        for (query, surface, op, timex, ms) in cases {
            let plan = a.analyze(query).unwrap();
            assert!(plan.free_text.is_empty(), "{language} {query:?}: free {:?}", plan.free_text);
            let [first, _] = plan.filters.as_slice() else { panic!("{language} {query:?}: {:?}", plan.filters) };
            let StructuredFilterPayload::Temporal(t) = &first.payload else { panic!("{language} {query:?}") };
            assert_eq!((t.value_text.as_str(), t.duration_ms), (timex, Some(ms)), "{language} {query:?}");
            assert_eq!(rows(&a, query).0, vec![(surface.into(), op, None, None), after_hoy.clone()]);
        }
    }
}
