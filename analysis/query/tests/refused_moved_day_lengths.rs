//! `less than` or `more than` a length the grammar cannot move a day by
//! exactly (`less than 1.5 months after today`, a fraction of a month, a
//! year or a working day, or days that come to no whole second) is
//! refused as a whole: the query keeps the phrase as free text and reads
//! no bound from the day after `after` or `before`. Both default profiles
//! read it the same way, and the whole lengths next to it still read.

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
            ("more than 0.001 days after today", "0.001 days", "today"),
            // Free text splits a written date into its numbers.
            ("less than 1.5 months after 2026-07-01", "1.5 months", "2026 07 01"),
            ("less than 1.5 months after the 2026-07-01", "1.5 months", "2026 07 01"),
            ("reports less than 1.5 months after today", "1.5 months", "today"),
            ("menos de 1,5 meses después de hoy", "1,5 meses", "hoy"),
            ("más de 1,5 meses después de hoy", "1,5 meses", "hoy"),
            ("menos de 1,5 días hábiles después de hoy", "1,5 días hábiles", "hoy"),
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
        ],
    );
}

/// A whole length still moves the day, a bare relation still bounds it,
/// and a comparison that is no length of time keeps its own filter.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Gte, Lt, Range};
    let tomorrow = Some(local("2026-07-15T00:00"));
    let want: [(&str, Vec<Row>); 6] = [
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

/// The grammar moves only a whole day by a length, so a length before the
/// end of a day or before a day moved by its own length reads apart from
/// it, whole or not: the length is a duration and the day bounds the
/// query, as `more than 3 days after the end of the day` reads.
#[test]
fn a_length_before_a_day_the_grammar_does_not_move_keeps_its_filters() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt, Range};
    let end_of_today = ("after the end of the day".to_owned(), Gte, Some(local("2026-07-15T00:00")), None);
    let after_two_days_ago = ("after 2 days ago".to_owned(), Gte, Some(local("2026-07-13T00:00")), None);
    let want: [(&str, Vec<Row>); 5] = [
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
        (
            "more than 3 days after 2 days ago",
            vec![("more than 3 days".into(), Gt, None, None), after_two_days_ago.clone()],
        ),
        ("1.5 months after 2 days ago", vec![("1.5 months".into(), Eq, None, None), after_two_days_ago]),
    ];
    check_rows(&["en", "es", "nl"], &want);
    let spanish = [(
        "más de 3 días después de hace 2 días",
        vec![
            ("más de 3 días después".into(), Gte, Some(local("2026-07-18T00:00")), None),
            ("hace 2 días".into(), Range, Some(local("2026-07-12T00:00")), Some(local("2026-07-13T00:00"))),
        ],
    )];
    check_rows(&["es", "nl"], &spanish);
}
