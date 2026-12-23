//! A present phrase (`at present`, `at this time`, `at the moment`) is
//! the reference instant only where it stands as one. A time right
//! before it qualifies it as a time right after does (`tomorrow at this
//! time` is tomorrow), a recurrence on either side makes it that hour
//! of each day, and a noun its last word belongs to makes it no time
//! at all (`at present value`, `at this time zone`), as a `when` clause
//! it heads does (`at the moment when it broke`). Through both public
//! query APIs.

use turbo_query::{DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, StructuredFilterPayload};

const REFERENCE: &str = "2026-07-14T17:51:43";

fn local(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

type Row = (String, Option<i64>, Option<i64>);

fn row(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), local(start), local(end))
}

fn now(surface: &str) -> Row {
    row(surface, REFERENCE, "2026-07-14T17:51:44")
}

/// A filter with no bounds of its own: a recurrence or a bare length.
fn unbounded(surface: &str) -> Row {
    (surface.to_owned(), None, None)
}

/// Each query yields exactly these temporal filters in the one-pass
/// analyzer and in the profile, collecting every mismatch.
fn check(cases: &[(&str, Vec<Row>)]) {
    let reference = DateTime::parse(REFERENCE).unwrap();
    let one = OnePassQueryAnalyzer::builder().with_reference_datetime(reference).build().unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(reference);
    let mut failures = Vec::new();
    for (query, want) in cases {
        let one_rows: Vec<Row> = one
            .analyze(query)
            .unwrap()
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => {
                    Some((f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
                }
                _ => None,
            })
            .collect();
        let profile_result = profile.analyze(query).unwrap();
        let profile_rows: Vec<Row> = profile_result
            .temporal_filters()
            .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        for (api, got) in [("one-pass", one_rows), ("profile", profile_rows)] {
            if &got != want {
                failures.push(format!("{api} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn free_text(query: &str) -> String {
    let reference = DateTime::parse(REFERENCE).unwrap();
    OnePassQueryAnalyzer::builder()
        .with_reference_datetime(reference)
        .build()
        .unwrap()
        .analyze(query)
        .unwrap()
        .free_text
}

/// A time that closes right before the phrase names the moment, as one
/// right after it does: no second filter for the reference instant
/// contradicts it. A comma or a paragraph break keeps the two apart in
/// either order, and a number that is no time qualifies nothing.
#[test]
fn a_time_before_the_phrase_qualifies_it() {
    let tomorrow = || row("tomorrow", "2026-07-15T00:00", "2026-07-16T00:00");
    check(&[
        ("tomorrow at this time", vec![tomorrow()]),
        ("tomorrow at the moment", vec![tomorrow()]),
        ("last year at this time", vec![row("last year", "2025-01-01T00:00", "2026-01-01T00:00")]),
        ("Friday at this time", vec![row("Friday", "2026-07-17T00:00", "2026-07-18T00:00")]),
        ("yesterday at present", vec![row("yesterday", "2026-07-13T00:00", "2026-07-14T00:00")]),
        ("at this time tomorrow", vec![tomorrow()]),
        ("tomorrow, at this time", vec![tomorrow(), now("at this time")]),
        ("tomorrow\n\nat this time", vec![tomorrow(), now("at this time")]),
        ("top 5 at the moment", vec![now("at the moment")]),
        ("flights at this time", vec![now("at this time")]),
    ]);
    assert_eq!(free_text("tomorrow at this time"), "time");
}

/// A recurrence on either side makes `this time` that hour of each
/// day, not the reference instant.
#[test]
fn a_recurrence_beside_the_phrase_qualifies_it() {
    check(&[
        ("at this time every day", vec![unbounded("every day")]),
        ("at this time each week", vec![unbounded("each week")]),
        ("at the moment every day", vec![unbounded("every day")]),
        ("every day at this time", vec![unbounded("every day")]),
    ]);
}

/// `present` before a noun is its adjective and `time` before `zone`
/// or `slot` heads a compound: neither is a time, and the words stay
/// free text.
#[test]
fn a_noun_the_last_word_belongs_to_is_no_present() {
    check(&[
        ("at present value", Vec::new()),
        ("net present value at present rates", Vec::new()),
        ("look at present options", Vec::new()),
        ("at present interest rates", Vec::new()),
        ("at present-day prices", Vec::new()),
        ("At Present Value", Vec::new()),
        ("at this time zone", Vec::new()),
        ("at the present time slot", Vec::new()),
        ("2 hours starting at present value", vec![unbounded("2 hours")]),
    ]);
    assert_eq!(free_text("at present value"), "present value");
    assert_eq!(free_text("at this time zone"), "time zone");
}

/// A present phrase that heads a `when` clause names the time of that
/// clause, not the reference instant. Without the `when` it is the
/// present.
#[test]
fn the_head_of_a_when_clause_is_no_present() {
    check(&[
        ("at the moment when it broke", Vec::new()),
        ("photos at the moment when it broke", Vec::new()),
        ("at this time when prices rose", Vec::new()),
        ("at the minute when it starts", Vec::new()),
        ("at the present time when it rains", Vec::new()),
        ("At The Moment When it broke", Vec::new()),
        ("at the moment it is broken", vec![now("at the moment")]),
        ("at the moment, when it rains", vec![now("at the moment")]),
        ("right now when it rains", vec![now("right now")]),
        ("at present when it rains", vec![now("at present")]),
    ]);
    assert_eq!(free_text("at the moment when it broke"), "moment broke");
}

/// The adverb keeps its reading at the end of a clause, before a
/// function word or a count, and across a comma or a spaced dash.
#[test]
fn the_adverb_before_a_function_word_stays_present() {
    check(&[
        ("at present", vec![now("at present")]),
        ("who is ceo at present", vec![now("at present")]),
        ("prices at present are high", vec![now("at present")]),
        ("at present the store is open", vec![now("at present")]),
        ("at present 5 stores are open", vec![now("at present")]),
        ("at present, value is up", vec![now("at present")]),
        ("at present - value is up", vec![now("at present")]),
        ("at this time only", vec![now("at this time")]),
        ("at this time we ship", vec![now("at this time")]),
        ("2 hours starting at present", vec![row("2 hours starting at present", REFERENCE, "2026-07-14T19:51:43")]),
    ]);
}
