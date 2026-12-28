//! A subsecond past shift (`0.5 seconds ago`, #4493) must never read as
//! the future window [now, now + 1s): bounds are whole seconds, so the
//! shift reads the second that holds the instant it names, [now - 1s,
//! now). The invariant pinned here is that any window a shift emits
//! contains that instant, at a midnight reference and at a mid-day one,
//! in English, Spanish and Dutch, through both query analyzers. A window
//! of a fraction of a second has no end inside a second and reads
//! nothing.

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
/// [1783987200, 1783987201), which excludes the instant it names. It
/// reads the second before now, which holds that instant.
#[test]
fn half_a_second_ago_is_no_future_window() {
    use QueryComparisonOp::Range;
    for reference in [MIDNIGHT, MIDDAY] {
        let now = DateTime::parse(reference).unwrap().local_seconds();
        for language in ["en", "es", "nl"] {
            let analyzer = one_pass(language, reference);
            let (got, free) = rows(&analyzer, "0.5 seconds ago");
            assert!(
                !got.iter().any(|(_, _, start, end)| *start == Some(now) && *end == Some(now + 1)),
                "{language} at {reference}: future window in {got:?}"
            );
            let want = vec![("0.5 seconds ago".to_owned(), Range, Some(now - 1), Some(now))];
            assert_eq!((got, free), (want, String::new()), "{language} at {reference}");
        }
    }
}

/// The profile analyzer reads the same second: no temporal filter of it
/// carries the [now, now + 1s) window, a bound on the moved instant
/// bounds the second that holds it, and a window of a fraction of a
/// second reads nothing.
#[test]
fn half_a_second_ago_reads_the_same_second_in_the_profile() {
    for reference in [MIDNIGHT, MIDDAY] {
        let now = DateTime::parse(reference).unwrap().local_seconds();
        let profile = QueryAnalysisProfile::builder()
            .with_reference_datetime(DateTime::parse(reference).unwrap())
            .build()
            .unwrap();
        for (query, want) in [
            ("0.5 seconds ago", vec![(Some(now - 1), Some(now))]),
            ("1.5 seconds ago", vec![(Some(now - 2), Some(now - 1))]),
            ("more than 0.5 seconds ago", vec![(None, Some(now - 1))]),
            ("less than 0.5 seconds ago", vec![]),
        ] {
            let analysis = profile.analyze(query).unwrap();
            let read: Vec<_> = analysis
                .filters
                .iter()
                .filter_map(|filter| match &filter.kind {
                    FilterKind::Temporal(t) if filter.surface.contains("seconds") => {
                        Some((t.start_epoch_seconds, t.end_epoch_seconds))
                    }
                    _ => None,
                })
                .collect();
            assert!(!read.contains(&(Some(now), Some(now + 1))), "{query} at {reference}: future window in {read:?}");
            assert_eq!(read, want, "{query} at {reference}");
        }
    }
}

/// A window of a fraction of a second reads in no direction, at either
/// reference, in the three languages' own spellings.
#[test]
fn subsecond_windows_are_refused_in_every_language() {
    let cases: &[(&str, &str, &str)] = &[
        ("en", "less than 0.5 seconds ago", "0.5 seconds"),
        ("en", "within 0.5 seconds", "0.5 seconds"),
        ("en", "next 0.5 seconds", "0.5 seconds"),
        ("es", "hace menos de 0,5 segundos", "0,5 segundos"),
        ("nl", "minder dan 0,5 seconde geleden", "0,5 seconde"),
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

/// An open bound on a subsecond shift bounds the second that holds the
/// moved instant, so it reads as the whole shift that lands in the same
/// second: `more than 1.5 seconds ago` as `more than 2 seconds ago`.
#[test]
fn a_subsecond_bound_reads_as_its_whole_twin() {
    let cases: &[(&str, &str, &str)] = &[
        ("en", "more than 1.5 seconds ago", "more than 2 seconds ago"),
        ("en", "no more than 0.5 seconds ago", "no more than 1 second ago"),
        ("en", "at least 0.5 seconds ago", "at least 1 second ago"),
        ("en", "in more than 1.5 seconds", "in more than 1 second"),
        ("es", "hace más de 1,5 segundos", "hace más de 2 segundos"),
        ("nl", "meer dan 1,5 seconden geleden", "meer dan 2 seconden geleden"),
    ];
    let mut failures = Vec::new();
    for reference in [MIDNIGHT, MIDDAY] {
        for &(language, query, twin) in cases {
            let analyzer = one_pass(language, reference);
            let bounds = |query| {
                let (got, free) = rows(&analyzer, query);
                (got.into_iter().map(|(_, op, start, end)| (op, start, end)).collect::<Vec<_>>(), free.is_empty())
            };
            let (got, read) = (bounds(query), bounds(twin));
            if got != read || got.0.len() != 1 || !got.1 {
                failures.push(format!("{language} {query:?} at {reference}: {got:?}, twin {twin:?} {read:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Every shift that does read names an instant inside its own window:
/// whole seconds, fractions of larger units that come to whole seconds,
/// a mixed length whose parts are fractional but whose total is whole,
/// and a fraction of a second, which reads the second that holds the
/// instant. `shift` is signed thousandths of a second: negative is into
/// the past.
#[test]
fn every_emitted_window_contains_its_instant() {
    let cases: &[(&str, &str, i64)] = &[
        ("en", "0 seconds ago", 0),
        ("en", "1 second ago", -1_000),
        ("en", "2 seconds ago", -2_000),
        ("en", "5 seconds ago", -5_000),
        ("en", "in 1 second", 1_000),
        ("en", "in 2 seconds", 2_000),
        ("en", "2 seconds from now", 2_000),
        ("en", "0.5 minutes ago", -30_000),
        ("en", "1.5 minutes ago", -90_000),
        ("en", "in 0.25 minutes", 15_000),
        ("en", "in 2.5 minutes", 150_000),
        ("en", "1.5 hours ago", -5_400_000),
        ("en", "in 0.5 hours", 1_800_000),
        ("en", "1.01 minutes and 1.4 seconds ago", -62_000),
        ("en", "in 1.01 minutes and 1.4 seconds", 62_000),
        ("en", "0.1 seconds ago", -100),
        ("en", "0.25 seconds ago", -250),
        ("en", "0.9 seconds ago", -900),
        ("en", "1.5 seconds ago", -1_500),
        ("en", "2.5 seconds ago", -2_500),
        ("en", "90.5 seconds ago", -90_500),
        ("en", "0.5 second ago", -500),
        ("en", "half a second ago", -500),
        ("en", "in 0.5 seconds", 500),
        ("en", "0.5 seconds from now", 500),
        ("en", "0.5 seconds later", 500),
        ("en", "0.001 minutes ago", -60),
        ("en", "0.01 minutes ago", -600),
        ("en", "1 minute and 0.5 seconds ago", -60_500),
        ("es", "hace 0,5 segundos", -500),
        ("es", "hace 1,5 segundos", -1_500),
        ("es", "en 0,5 segundos", 500),
        ("nl", "0,5 seconde geleden", -500),
        ("nl", "1,5 seconden geleden", -1_500),
        ("nl", "over 0,5 seconden", 500),
    ];
    let mut failures = Vec::new();
    for reference in [MIDNIGHT, MIDDAY] {
        let now = DateTime::parse(reference).unwrap().local_seconds();
        for &(language, query, shift) in cases {
            let analyzer = one_pass(language, reference);
            let plan = analyzer.analyze(query).unwrap();
            let temporal: Vec<_> = plan
                .filters
                .iter()
                .filter_map(|f| match &f.payload {
                    StructuredFilterPayload::Temporal(t) => Some((f, t)),
                    _ => None,
                })
                .collect();
            let instant = now * 1000 + shift;
            let contained = temporal.iter().any(|(_, t)| {
                let (start, end) = (t.start_epoch_seconds.map(|s| s * 1000), t.end_epoch_seconds.map(|e| e * 1000));
                let after_start = start.is_some_and(|s| s < instant || (s == instant && t.start_inclusive));
                let before_end = end.is_some_and(|e| instant < e || (instant == e && t.end_inclusive));
                after_start && before_end
            });
            if temporal.len() != 1 || !contained {
                failures.push(format!(
                    "{language} {query:?} at {reference}: instant {instant} ms outside {:?}",
                    rows(&analyzer, query).0
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The whole-second neighbours keep their exact windows: a fraction of a
/// second lands in one of them and widens none.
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
