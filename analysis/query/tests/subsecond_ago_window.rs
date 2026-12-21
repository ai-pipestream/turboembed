//! A subsecond past shift (`0.5 seconds ago`, #4493) must never read as
//! the future window [now, now + 1s): bounds are whole seconds, so the
//! shift is refused and stays free text. The invariant pinned here is
//! that any window a shift does emit contains the instant it names, at
//! a midnight reference and at a mid-day one, in English, Spanish and
//! Dutch, through both query analyzers.

use turbo_query::{
    DateTime, FilterKind, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

const MIDNIGHT: &str = "2026-07-14T00:00:00";
const MIDDAY: &str = "2026-07-14T12:00:30";

fn one_pass(language: &str, reference: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_datetime(DateTime::parse(reference).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .filter_map(|filter| match &filter.payload {
            StructuredFilterPayload::Temporal(t) => {
                Some((filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds))
            }
            _ => None,
        })
        .collect();
    (rows, plan.free_text)
}

/// The exact row of #4493: at reference 2026-07-14T00:00 (epoch
/// 1783987200) `0.5 seconds ago` once read as the future range
/// [1783987200, 1783987201), which excludes the instant it names.
#[test]
fn half_a_second_ago_is_no_future_window() {
    for reference in [MIDNIGHT, MIDDAY] {
        let now = DateTime::parse(reference).unwrap().local_seconds();
        for language in ["en", "es", "nl"] {
            let analyzer = one_pass(language, reference);
            let (got, free) = rows(&analyzer, "0.5 seconds ago");
            assert!(
                !got.iter().any(|(_, _, start, end)| *start == Some(now) && *end == Some(now + 1)),
                "{language} at {reference}: future window in {got:?}"
            );
            assert!(got.is_empty(), "{language} at {reference}: got {got:?}, want the shift refused");
            assert_eq!(free, "0.5 seconds ago", "{language} at {reference}");
        }
    }
}

/// The profile analyzer refuses the same row: no temporal filter of it
/// carries the [now, now + 1s) window or any bound at all.
#[test]
fn half_a_second_ago_is_refused_by_the_profile_too() {
    for reference in [MIDNIGHT, MIDDAY] {
        let now = DateTime::parse(reference).unwrap().local_seconds();
        let profile = QueryAnalysisProfile::builder()
            .with_reference_datetime(DateTime::parse(reference).unwrap())
            .build()
            .unwrap();
        for query in ["0.5 seconds ago", "1.5 seconds ago", "less than 0.5 seconds ago", "more than 0.5 seconds ago"] {
            let analysis = profile.analyze(query).unwrap();
            for filter in &analysis.filters {
                let FilterKind::Temporal(t) = &filter.kind else { continue };
                assert!(
                    !(t.start_epoch_seconds == Some(now) && t.end_epoch_seconds == Some(now + 1)),
                    "{query} at {reference}: future window in {filter:?}"
                );
                assert!(
                    !filter.surface.contains("seconds"),
                    "{query} at {reference}: subsecond shift read as {filter:?}"
                );
            }
        }
    }
}

/// No subsecond shift reads in any direction or comparison, at either
/// reference, in the three languages' own spellings.
#[test]
fn subsecond_shifts_are_refused_in_every_direction() {
    let cases: &[(&str, &str, &str)] = &[
        ("en", "0.1 seconds ago", "0.1 seconds"),
        ("en", "0.25 seconds ago", "0.25 seconds"),
        ("en", "0.9 seconds ago", "0.9 seconds"),
        ("en", "1.5 seconds ago", "1.5 seconds"),
        ("en", "2.5 seconds ago", "2.5 seconds"),
        ("en", "90.5 seconds ago", "90.5 seconds"),
        ("en", "0.5 second ago", "0.5 second"),
        ("en", "half a second ago", "second"),
        ("en", "in 0.5 seconds", "0.5 seconds"),
        ("en", "0.5 seconds from now", "0.5 seconds"),
        ("en", "0.5 seconds later", "0.5 seconds"),
        ("en", "less than 0.5 seconds ago", "0.5 seconds"),
        ("en", "more than 1.5 seconds ago", "1.5 seconds"),
        ("en", "no more than 0.5 seconds ago", "0.5 seconds"),
        ("en", "at least 0.5 seconds ago", "0.5 seconds"),
        ("en", "within 0.5 seconds", "0.5 seconds"),
        ("en", "0.001 minutes ago", "0.001 minutes"),
        ("en", "0.01 minutes ago", "0.01 minutes"),
        ("en", "1 minute and 0.5 seconds ago", "0.5 seconds"),
        ("es", "hace 0,5 segundos", "0,5 segundos"),
        ("es", "hace 1,5 segundos", "1,5 segundos"),
        ("es", "hace menos de 0,5 segundos", "0,5 segundos"),
        ("es", "hace más de 1,5 segundos", "1,5 segundos"),
        ("es", "en 0,5 segundos", "0,5 segundos"),
        ("nl", "0,5 seconde geleden", "0,5 seconde"),
        ("nl", "1,5 seconden geleden", "1,5 seconden"),
        ("nl", "over 0,5 seconden", "0,5 seconden"),
        ("nl", "minder dan 0,5 seconde geleden", "0,5 seconde"),
        ("nl", "meer dan 1,5 seconden geleden", "1,5 seconden"),
    ];
    let mut failures = Vec::new();
    for reference in [MIDNIGHT, MIDDAY] {
        for &(language, query, length) in cases {
            let analyzer = one_pass(language, reference);
            let (got, _) = rows(&analyzer, query);
            if got.iter().any(|(surface, ..)| surface.contains(length)) {
                failures.push(format!("{language} {query:?} at {reference}: read as {got:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every shift that does read names an instant inside its own window:
/// whole seconds, fractions of larger units that come to whole
/// seconds, and a mixed length whose parts are fractional but whose
/// total is whole. `shift` is signed: negative is into the past.
#[test]
fn every_emitted_window_contains_its_instant() {
    let cases: &[(&str, i64)] = &[
        ("0 seconds ago", 0),
        ("1 second ago", -1),
        ("2 seconds ago", -2),
        ("5 seconds ago", -5),
        ("in 1 second", 1),
        ("in 2 seconds", 2),
        ("2 seconds from now", 2),
        ("0.5 minutes ago", -30),
        ("1.5 minutes ago", -90),
        ("in 0.25 minutes", 15),
        ("in 2.5 minutes", 150),
        ("1.5 hours ago", -5_400),
        ("in 0.5 hours", 1_800),
        ("1.01 minutes and 1.4 seconds ago", -62),
        ("in 1.01 minutes and 1.4 seconds", 62),
    ];
    let mut failures = Vec::new();
    for reference in [MIDNIGHT, MIDDAY] {
        let now = DateTime::parse(reference).unwrap().local_seconds();
        let analyzer = one_pass("en", reference);
        for &(query, shift) in cases {
            let plan = analyzer.analyze(query).unwrap();
            let temporal: Vec<_> = plan
                .filters
                .iter()
                .filter_map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => Some((f, t)),
                    _ => None,
                })
                .collect();
            let instant = now + shift;
            let contained = temporal.iter().any(|(_, t)| {
                let after_start =
                    t.start_epoch_seconds.is_some_and(|s| s < instant || (s == instant && t.start_inclusive));
                let before_end = t.end_epoch_seconds.is_some_and(|e| instant < e || (instant == e && t.end_inclusive));
                after_start && before_end
            });
            if temporal.len() != 1 || !contained {
                failures.push(format!(
                    "{query:?} at {reference}: instant {instant} outside {:?}",
                    rows(&analyzer, query).0
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The whole-second neighbours keep their exact windows, so the
/// refusal above is about the fraction and nothing wider.
#[test]
fn whole_second_neighbours_keep_exact_windows() {
    use QueryComparisonOp::Range;
    let analyzer = one_pass("en", MIDNIGHT);
    let now = DateTime::parse(MIDNIGHT).unwrap().local_seconds();
    for (query, start, end) in [
        ("1 second ago", now - 1, now),
        ("2 seconds ago", now - 2, now - 1),
        ("0 seconds ago", now, now + 1),
        ("in 1 second", now + 1, now + 2),
        ("in 2 seconds", now + 2, now + 3),
    ] {
        assert_eq!(
            rows(&analyzer, query),
            (vec![(query.to_owned(), Range, Some(start), Some(end))], String::new()),
            "{query}"
        );
    }
}
