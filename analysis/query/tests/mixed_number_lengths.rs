//! A length written as a mixed number or a written fraction (`1 1/2
//! months`, `2 3/4 hours`, `1/2 day`, `1½ months`, `1 and a half
//! months`, `1 y medio meses`) reads as the same length written as a
//! decimal does: the grammar moves a day by it when it is exact, and
//! when it is not the whole phrase stays free text. No part of the
//! amount reads alone, so the day after the relation never bounds the
//! query by itself and `1 1/2 months ago` is not `2 months ago`. A
//! fraction that is no number (`1 1/0`) or a whole number before an
//! improper fraction (`1 3/2`) is refused the same way.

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

#[test]
fn a_mixed_number_of_months_or_years_moving_a_day_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("1 1/2 months after today", "months", "today"),
            ("1 1/2 months before today", "months", "today"),
            ("1 1/2 months from today", "months", "today"),
            ("1 1/2 months after tomorrow", "months", "tomorrow"),
            ("1 1/2 MONTHS AFTER TODAY", "MONTHS", "TODAY"),
            ("reports 1 1/2 months after today.", "months", "today"),
            ("3 1/2 months after today", "months", "today"),
            ("1 1/2 months before 2026-07-01", "months", "2026 07 01"),
            ("1 1/2 years before today", "years", "today"),
            ("1 1/2 business days after today", "business days", "today"),
            ("1 1/2 weekends after today", "weekends", "today"),
            ("1/2 months after today", "months", "today"),
            ("1½ months after today", "months", "today"),
            ("1 ½ months after today", "months", "today"),
            ("1 and a half months after today", "months", "today"),
            ("1 1/2 meses después de hoy", "meses", "hoy"),
            ("1 1/2 meses antes de hoy", "meses", "hoy"),
            ("1 1/2 meses después del 2026-07-01", "meses", "2026 07 01"),
            ("1 y medio meses después de hoy", "meses", "hoy"),
            ("1 y medio años antes de hoy", "años", "hoy"),
        ],
    );
}

/// `ago` and `in` take the same lengths and refuse the same ones; the
/// fraction's last number does not read as a length of its own.
#[test]
fn a_mixed_number_of_months_from_now_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("1 1/2 months ago", "months", ""),
            ("1 1/2 years ago", "years", ""),
            ("1/2 months ago", "months", ""),
            ("1½ months ago", "months", ""),
            ("in 1 1/2 months", "months", ""),
            ("1 1/2 months from now", "months", "now"),
            ("hace 1 1/2 meses", "meses", ""),
            ("en 1 1/2 meses", "meses", ""),
        ],
    );
}

#[test]
fn a_comparison_by_a_mixed_number_of_months_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("less than 1 1/2 months after today", "months", "today"),
            ("more than 1 1/2 months after today", "months", "today"),
            ("more than 1 1/2 years before today", "years", "today"),
            ("más de 1 1/2 meses después de hoy", "meses", "hoy"),
        ],
    );
}

/// A fraction that is no number, or an improper fraction after a whole
/// number, is no length, so nothing of the phrase reads.
#[test]
fn a_malformed_fraction_is_refused() {
    check_refused(
        &["en", "es"],
        &[
            ("1 1/0 days after today", "days", "today"),
            ("1 3/2 days after today", "days", "today"),
            ("1 3/2 days ago", "days", ""),
            ("1 3/2 months ago", "months", ""),
            ("1/0 days ago", "days", ""),
            ("in 1 1/0 days", "days", ""),
            ("1 1/0 meses después de hoy", "meses", "hoy"),
        ],
    );
}

#[test]
fn a_dutch_mixed_number_is_refused_or_read_as_its_decimal() {
    check_refused(
        &["nl"],
        &[
            ("1 1/2 maand na vandaag", "maand", "vandaag"),
            ("1 1/2 maand voor vandaag", "maand", "vandaag"),
            ("1 1/2 jaar geleden", "jaar", ""),
            ("over 1 1/2 maand", "maand", ""),
            ("meer dan 1 1/2 maand na vandaag", "maand", "vandaag"),
            ("1 1/0 dag na vandaag", "dag", "vandaag"),
        ],
    );
    check_like_decimal(
        &["nl"],
        &["{} dag na vandaag", "{} dag geleden", "over {} dag", "minder dan {} dag na vandaag"],
        &[("1 1/2", "1,5")],
    );
}

/// A mixed number of days, weeks or clock units reads as its decimal
/// does, whether that moves the day or is refused.
#[test]
fn a_mixed_number_of_days_reads_as_its_decimal() {
    check_like_decimal(
        &["en", "es"],
        &[
            "{} days after today",
            "{} days before today",
            "{} days from today",
            "{} days after tomorrow",
            "{} days before christmas",
            "{} days ago",
            "in {} days",
            "{} days from now",
            "{} weeks after today",
            "in {} weeks",
            "less than {} days after today",
            "more than {} days after today",
            "more than {} days before today",
            "less than {} weeks after today",
            "in {} hours",
            "{} hours ago",
        ],
        &[("1 1/2", "1.5"), ("2 1/4", "2.25"), ("1/2", "0.5"), ("1½", "1.5")],
    );
    check_like_decimal(
        &["en", "es"],
        &["{} days after today", "{} days before today", "{} days ago", "{} weeks from today", "in {} days"],
        &[("1 and a half", "1.5")],
    );
    check_like_decimal(
        &["en", "es"],
        &["{} días después de hoy", "{} días antes de hoy", "hace {} días", "en {} días", "{} semanas después de hoy"],
        &[("1 1/2", "1,5")],
    );
    check_like_decimal(&["en", "es"], &["{} semanas después de hoy", "en {} semanas"], &[("1 y media", "1,5")]);
}

/// The forms whose reading does not wait on a resolver change, with
/// their bounds: a comparison by a mixed number of days or weeks, and a
/// mixed number of hours from now.
#[test]
fn a_mixed_number_reads_with_these_bounds() {
    use QueryComparisonOp::{Lt, Range};
    let want: [(&str, Vec<Row>); 5] = [
        (
            "less than 1 1/2 days after today",
            vec![(
                "less than 1 1/2 days after today".into(),
                Range,
                Some(local("2026-07-14T00:00")),
                Some(local("2026-07-15T12:00")),
            )],
        ),
        (
            "less than 1 1/2 weeks after today",
            vec![(
                "less than 1 1/2 weeks after today".into(),
                Range,
                Some(local("2026-07-14T00:00")),
                Some(local("2026-07-24T12:00")),
            )],
        ),
        (
            "more than 1 1/2 days before today",
            vec![("more than 1 1/2 days before today".into(), Lt, None, Some(local("2026-07-12T12:00")))],
        ),
        (
            "in 2 3/4 hours",
            vec![("in 2 3/4 hours".into(), Range, Some(local("2026-07-14T02:45")), Some(local("2026-07-14T03:45")))],
        ),
        (
            "2 3/4 hours ago",
            vec![("2 3/4 hours ago".into(), Range, Some(local("2026-07-13T21:15")), Some(local("2026-07-13T22:15")))],
        ),
    ];
    check_rows(&["en", "es"], &want);
    let dutch = [(
        "minder dan 1 1/2 dag na vandaag",
        vec![(
            "minder dan 1 1/2 dag na vandaag".into(),
            Range,
            Some(local("2026-07-14T00:00")),
            Some(local("2026-07-15T12:00")),
        )],
    )];
    check_rows(&["nl"], &dutch);
}

/// A date before a whole length is no fraction of it, and a line break
/// ends the phrase.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Gte, Range};
    let want: [(&str, Vec<Row>); 2] = [
        (
            "07/01 3 days after today",
            vec![
                ("07/01".into(), Range, Some(local("2027-07-01T00:00")), Some(local("2027-07-02T00:00"))),
                ("3 days after today".into(), Range, Some(local("2026-07-17T00:00")), Some(local("2026-07-18T00:00"))),
            ],
        ),
        (
            "3 days after today",
            vec![(
                "3 days after today".into(),
                Range,
                Some(local("2026-07-17T00:00")),
                Some(local("2026-07-18T00:00")),
            )],
        ),
    ];
    check_rows(&["en"], &want);
    // One line break is inside the phrase, as for a grammar mention; a
    // paragraph break ends it.
    let after_today = ("after today".to_owned(), Gte, Some(local("2026-07-15T00:00")), None);
    for language in ["en", "es"] {
        let (filters, _) = rows(&analyzer(language), "1 1/2 months\nafter today");
        assert_eq!(filters, vec![], "{language}");
        let (filters, _) = rows(&analyzer(language), "1 1/2 months\n\nafter today");
        assert_eq!(filters.last(), Some(&after_today), "{language}");
    }
}

#[test]
fn a_fraction_alone_does_not_leave_a_date_or_recurrence() {
    check_refused(
        &["en", "es"],
        &[
            ("½ months from now", "months", "now"),
            ("½ years from now", "years", "now"),
            ("⅓ weekends ago", "weekends", ""),
            ("(⅓ months from now)", "months", "now"),
            ("½ weekends ago", "weekends", ""),
            ("½ months after today", "months", "today"),
            ("⅓ hours ago", "hours", ""),
            ("⅓ hours from now", "hours", "now"),
            ("1 month and ½ years after today", "years", "today"),
        ],
    );
}

#[test]
fn no_quantity_is_cut_from_a_duration_outside_the_supported_precision_or_range() {
    check_refused(
        &["en", "es"],
        &[
            ("1 1/3 hours ago", "hours", ""),
            ("in 5/6 hours", "hours", ""),
            ("3000000 1/2 hours ago", "hours", ""),
            ("1/0 hours ago", "hours", ""),
            ("1 1/3 hours from now", "hours", "now"),
        ],
    );
}

#[test]
fn the_time_window_includes_the_leading_fraction() {
    use QueryComparisonOp::{Eq, Range};
    check_rows(
        &["en", "es"],
        &[
            (
                "½ hours ago",
                vec![("½ hours ago".into(), Range, Some(local("2026-07-13T23:30")), Some(local("2026-07-14T00:30")))],
            ),
            (
                "½ hours from now",
                vec![(
                    "½ hours from now".into(),
                    Range,
                    Some(local("2026-07-14T00:30")),
                    Some(local("2026-07-14T01:30")),
                )],
            ),
            ("½ hours", vec![("½ hours".into(), Eq, None, None)]),
            ("½ weekends", vec![("½ weekends".into(), Eq, None, None)]),
        ],
    );
    check_like_decimal(
        &["en", "es"],
        &["{} days from now", "{} weeks from now", "{} minutes ago", "{} hours ago", "in {} hours"],
        &[("½", "0.5"), ("¾", "0.75")],
    );
}

#[test]
fn a_separate_duration_or_quantity_keeps_its_filter() {
    for language in ["en", "es"] {
        let analyzer = analyzer(language);
        for (q, surface) in [
            ("2 days 1 1/2 months after today", "2 days"),
            ("1/3 hours ago and 4 kg", "4 kg"),
            ("3000000.5 hours ago", "3000000.5 hours"),
        ] {
            let plan = analyzer.analyze(q).unwrap();
            assert_eq!(
                plan.filters.iter().map(|f| f.surface.as_str()).collect::<Vec<_>>(),
                [surface],
                "{language} {q}"
            );
        }
    }
}

#[test]
fn a_date_or_clock_cannot_supply_the_whole_part_of_a_fraction() {
    let analyzer = analyzer("en");
    for prior in ["2026-07-01", "12:30", "07/01", "2026-07-01,"] {
        for duration in ["1/2 hour ago", "1/2 hour"] {
            let query = format!("{prior} {duration}");
            let plan = analyzer.analyze(&query).unwrap();
            let [date, length] = plan.filters.as_slice() else { panic!("{query}: {:?}", rows(&analyzer, &query)) };
            assert_eq!(date.surface, prior.trim_end_matches(','));
            assert_eq!(length.surface, duration);
            assert!(plan.free_text.is_empty());
            let StructuredFilterPayload::Temporal(t) = &length.payload else { panic!("{query}") };
            if duration.ends_with("ago") {
                assert_eq!(t.start_epoch_seconds, Some(local("2026-07-13T23:30")));
                assert_eq!(t.end_epoch_seconds, Some(local("2026-07-14T00:30")));
            } else {
                assert_eq!(t.duration_ms, Some(1_800_000));
            }
        }
    }
    for prior in ["2026-07-01", "07-01-2026", "07/01/2026", "07/01", "12:30"] {
        let expected = rows(&analyzer, prior).0;
        assert_eq!(expected.len(), 1, "{prior}");
        assert_eq!(expected[0].0, prior);
        for duration in
            ["1/2 months ago", "1 3/2 hours ago", "½ months ago", "1/2 to 3 months ago", "½ to 3 months ago"]
        {
            let query = format!("{prior} {duration}");
            assert_eq!(rows(&analyzer, &query).0, expected, "{query}");
        }
    }
    let dotted = rows(&analyzer, "07.01.2026").0;
    assert_eq!(dotted[0].0, "07.01.2026");
    assert_eq!(rows(&analyzer, "07.01.2026 1 3/2 hours ago").0, dotted);
    check_refused(&["en", "es"], &[("1 3/2 hours ago", "hours", "")]);
}

/// What is wrong when `prior duration` does not read as a filter with
/// the surface `prior`, then the half hour `duration`, and no free text.
fn prior_and_half_hour(analyzer: &OnePassQueryAnalyzer, prior: &str, duration: &str) -> Option<String> {
    let query = format!("{prior} {duration}");
    let plan = analyzer.analyze(&query).unwrap();
    let got = || format!("{query:?}: got {:?}", rows(analyzer, &query));
    let [first, length] = plan.filters.as_slice() else { return Some(got()) };
    let StructuredFilterPayload::Temporal(t) = &length.payload else { return Some(got()) };
    let half_hour = if duration.ends_with("ago") {
        (t.start_epoch_seconds, t.end_epoch_seconds)
            == (Some(local("2026-07-13T23:30")), Some(local("2026-07-14T00:30")))
    } else {
        t.duration_ms == Some(1_800_000)
    };
    let surfaces = (first.surface.as_str(), length.surface.as_str(), plan.free_text.as_str());
    (surfaces != (prior, duration, "") || !half_hour).then(got)
}

#[test]
fn a_fraction_symbol_after_a_whole_number_leaves_no_cut_filter() {
    // `3000000 1/2 hours ago` is past the range and reads nothing. Its
    // twin with a fraction symbol must not keep `½ hours ago` alone.
    check_refused(
        &["en", "es"],
        &[
            ("3000000 ½ hours ago", "hours", ""),
            ("3000000½ hours ago", "hours", ""),
            ("3000000 ½ hours from now", "hours", "now"),
            ("3000000½ hours from now", "hours", "now"),
            ("3000000 ½ hours", "hours", ""),
            ("3000000½ hours", "hours", ""),
            // Only `$` makes a price of the number: behind any other
            // sign it is still the whole part.
            ("(3000000 ½ hours ago)", "hours", ""),
            ("#3000000 1/2 hours ago", "hours", ""),
            ("~3000000 ½ hours ago", "hours", ""),
            (">3000000 1/2 hours ago", "hours", ""),
        ],
    );
    check_refused(&["nl"], &[("3000000 ½ uur geleden", "uur", "geleden"), ("3000000½ uur geleden", "uur", "geleden")]);
    // A date or a clock before the symbol is no whole part of it.
    let analyzer = analyzer("en");
    let failures: Vec<String> = ["2026-07-01", "12:30"]
        .into_iter()
        .flat_map(|prior| ["½ hours ago", "½ hour"].map(|duration| prior_and_half_hour(&analyzer, prior, duration)))
        .flatten()
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_price_cannot_supply_the_whole_part_of_a_fraction() {
    // The time window never takes a number right after `$`, so the
    // length after a price starts at its own fraction.
    let analyzer = analyzer("en");
    let mut failures = Vec::new();
    for price in ["$5", "US$5", "$3000000"] {
        for duration in ["1/2 hour ago", "½ hour ago", "1/2 hour", "½ hour"] {
            failures.extend(prior_and_half_hour(&analyzer, price, duration));
            let plan = analyzer.analyze(&format!("{price} {duration}")).unwrap();
            if !matches!(plan.filters.first().map(|f| &f.payload), Some(StructuredFilterPayload::Money { .. })) {
                failures.push(format!("{price} {duration}: {price} is no price"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
