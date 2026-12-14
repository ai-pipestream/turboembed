//! `through`, `thru` and `up to` before a period named from the reference,
//! and Dutch `tot en met`, are an open upper bound that takes in the whole
//! period, as `until` and `tot` are under the range-end rule (#4191):
//! `through next week` is before 2026-07-27. A bare `to` with no range
//! start before it is a goal (`move the meeting to next week`), not a
//! bound. Before a named date these cues keep their reading, and a range
//! keeps its own. Reference: Tuesday 2026-07-14, ISO weeks from Monday.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Lt, Range};

type Want = (&'static str, &'static str, QueryComparisonOp, Option<&'static str>, Option<&'static str>);

fn day(s: &str) -> i64 {
    DateTime::parse(&format!("{s}T00:00")).unwrap().local_seconds()
}

fn analyzer(lang: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(lang)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Every row that does not read as the one wanted filter.
fn misses(lang: &str, rows: &[Want]) -> Vec<String> {
    let analyzer = analyzer(lang);
    let mut misses = Vec::new();
    for &(query, surface, op, start, end) in rows {
        let plan = analyzer.analyze(query).unwrap();
        let got: Vec<_> = plan
            .filters
            .iter()
            .map(|f| {
                let StructuredFilterPayload::Temporal(t) = &f.payload else { panic!("{query}: {f:?}") };
                (f.surface.clone(), f.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
            })
            .collect();
        let want = vec![(surface.to_owned(), op, start.map(day), end.map(day))];
        if got != want {
            misses.push(format!("{lang} {query}: got {got:?}, want {want:?}"));
        }
    }
    misses
}

#[test]
fn a_through_cue_before_a_relative_period_takes_it_in() {
    let rows: &[Want] = &[
        ("through next week", "through next week", Lt, None, Some("2026-07-27")),
        ("Through Next Week", "Through Next Week", Lt, None, Some("2026-07-27")),
        ("up to next week", "up to next week", Lt, None, Some("2026-07-27")),
        ("through next month", "through next month", Lt, None, Some("2026-09-01")),
        ("through tomorrow", "through tomorrow", Lt, None, Some("2026-07-16")),
        ("reports through next week", "through next week", Lt, None, Some("2026-07-27")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses(
        "nl",
        &[
            ("tot en met volgende week", "tot en met volgende week", Lt, None, Some("2026-07-27")),
            ("tot en met morgen", "tot en met morgen", Lt, None, Some("2026-07-16")),
        ],
    ));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn a_named_date_and_a_range_keep_their_reading() {
    let rows: &[Want] = &[
        ("through july 20", "july 20", Range, Some("2026-07-20"), Some("2026-07-21")),
        ("to july 20", "july 20", Range, Some("2026-07-20"), Some("2026-07-21")),
        ("until next week", "until next week", Lt, None, Some("2026-07-27")),
        ("from today to next week", "from today to next week", Range, Some("2026-07-14"), Some("2026-07-27")),
        ("next week to next month", "next week to next month", Range, Some("2026-07-20"), Some("2026-09-01")),
        (
            "from july 1 through next week",
            "from july 1 through next week",
            Range,
            Some("2026-07-01"),
            Some("2026-07-27"),
        ),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    wrong.extend(misses(
        "nl",
        &[
            ("tot volgende week", "tot volgende week", Lt, None, Some("2026-07-27")),
            ("tot en met 20 juli", "20 juli", Range, Some("2026-07-20"), Some("2026-07-21")),
            (
                "van vandaag tot en met volgende week",
                "van vandaag tot en met volgende week",
                Range,
                Some("2026-07-14"),
                Some("2026-07-27"),
            ),
        ],
    ));
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}

/// A bare `to` before a period is a goal, not the end of a range, so the
/// period reads alone as it does with no cue.
#[test]
fn a_bare_to_before_a_period_is_no_bound() {
    let rows: &[Want] = &[
        ("to next week", "next week", Range, Some("2026-07-20"), Some("2026-07-27")),
        ("To Next Week", "Next Week", Range, Some("2026-07-20"), Some("2026-07-27")),
        ("move the meeting to next week", "next week", Range, Some("2026-07-20"), Some("2026-07-27")),
        ("move it to tomorrow", "tomorrow", Range, Some("2026-07-15"), Some("2026-07-16")),
        ("push the deadline to next month", "next month", Range, Some("2026-08-01"), Some("2026-09-01")),
        ("move the meeting\nto next week", "next week", Range, Some("2026-07-20"), Some("2026-07-27")),
    ];
    let mut wrong = Vec::new();
    for lang in ["en", "es"] {
        wrong.extend(misses(lang, rows));
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.join("\n"));
}
