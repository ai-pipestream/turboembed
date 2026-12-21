//! Hyphenated `night-time` is one part of the day in the document
//! grammar (a NightTime mention, as `nighttime` is), so the query lane
//! reads it whole too: `tomorrow night-time` is one filter over the
//! whole query with the `nighttime` bounds and no `time` left free.
//! The spaced twin `night time` keeps the grammar's reading, `night`
//! with `time` as free text.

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

fn check(languages: &[&str], want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        for language in languages {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), free.to_string());
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn range(surface: &str, start: i64, end: i64) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(start), Some(end))
}

/// The issue row and its hyphen spellings read whole with the
/// `nighttime` bounds, in every default profile.
#[test]
fn hyphenated_night_time_reads_whole_as_nighttime_does() {
    let (start, end) = (local("2026-07-15T00:00"), local("2026-07-15T08:00"));
    let whole = |q: &'static str| (q, vec![range(q, start, end)], "");
    check(
        &["en", "es", "nl"],
        &[
            whole("tomorrow night-time"),
            whole("tomorrow Night-Time"),
            whole("tomorrow NIGHT-TIME"),
            whole("tomorrow night- time"),
            whole("tomorrow night -time"),
            whole("tomorrow nighttime"),
        ],
    );
}

/// Bare `night-time` is the NightTime part of the day, as `nighttime`
/// is, not `night` with `time` left over.
#[test]
fn bare_night_time_reads_as_nighttime_does() {
    let whole = |q: &'static str| (q, vec![range(q, 0, 28_800)], "");
    check(&["en", "es"], &[whole("night-time"), whole("Night-Time"), whole("nighttime")]);
}

/// The spaced twin keeps the document grammar's reading: `night` is
/// the part of the day and `time` stays free text.
#[test]
fn spaced_night_time_keeps_the_grammar_reading() {
    check(
        &["en", "es"],
        &[
            (
                "tomorrow night time",
                vec![range("tomorrow night", local("2026-07-15T20:00"), local("2026-07-16T00:00"))],
                "time",
            ),
            ("night time", vec![range("night", 72_000, 86_400)], "time"),
        ],
    );
}

/// A `time` that does not follow `night` is no part of a day: it builds
/// no filter and stays free text, and the joined parts of the day keep
/// their readings.
#[test]
fn time_after_other_words_and_joined_parts_are_unchanged() {
    check(
        &["en", "es"],
        &[
            ("time", Vec::new(), "time"),
            ("tomorrow time", vec![range("tomorrow", local("2026-07-15T00:00"), local("2026-07-16T00:00"))], "time"),
            ("daytime", vec![range("daytime", 28_800, 64_800)], ""),
            (
                "tomorrow daytime",
                vec![range("tomorrow daytime", local("2026-07-15T08:00"), local("2026-07-15T18:00"))],
                "",
            ),
            ("lunchtime", vec![range("lunchtime", 39_600, 46_800)], ""),
            ("dinnertime", vec![range("dinnertime", 57_600, 72_000)], ""),
        ],
    );
}

/// No two filters of these share a word.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in ["tomorrow night-time", "tomorrow night -time", "night-time"] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}
