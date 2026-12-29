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

/// The temporal filters of a query in the one-pass analyzer and in the
/// profile.
fn both(query: &str) -> [(&'static str, Vec<Row>); 2] {
    let reference = DateTime::parse(REFERENCE).unwrap();
    let one = OnePassQueryAnalyzer::builder().with_reference_datetime(reference).build().unwrap();
    let one_rows = one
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
    let profile_result = QueryAnalysisProfile::with_reference_datetime(reference).analyze(query).unwrap();
    let profile_rows = profile_result
        .temporal_filters()
        .map(|(f, t)| (f.surface.clone(), t.start_epoch_seconds, t.end_epoch_seconds))
        .collect();
    [("one-pass", one_rows), ("profile", profile_rows)]
}

/// Each query yields exactly these temporal filters in the one-pass
/// analyzer and in the profile, collecting every mismatch.
fn check(cases: &[(&str, Vec<Row>)]) {
    let mut failures = Vec::new();
    for (query, want) in cases {
        for (api, got) in both(query) {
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

/// A part of the day beside the phrase, in either order, names the
/// moment as a whole day does: no second filter for the reference
/// instant contradicts it. The same holds for the modified and ranged
/// mentions after a joining word, with an article in between or not.
#[test]
fn a_part_of_the_day_beside_the_phrase_qualifies_it() {
    let tonight = || row("tonight", "2026-07-14T20:00", "2026-07-15T00:00");
    let last_night = || row("last night", "2026-07-13T20:00", "2026-07-14T00:00");
    let this_morning = || row("this morning", "2026-07-14T08:00", "2026-07-14T12:00");
    let last_3_days = || row("last 3 days", "2026-07-11T00:00", "2026-07-14T00:00");
    check(&[
        ("at this time tonight", vec![tonight()]),
        ("movies playing at this time tonight", vec![tonight()]),
        ("at the moment tonight", vec![tonight()]),
        ("at the present time tonight", vec![tonight()]),
        ("at the minute tonight", vec![tonight()]),
        ("at this time last night", vec![last_night()]),
        ("last night at this time", vec![last_night()]),
        ("at this time this morning", vec![this_morning()]),
        ("this morning at this time", vec![this_morning()]),
        ("tomorrow morning at this time", vec![row("tomorrow morning", "2026-07-15T08:00", "2026-07-15T12:00")]),
        ("monday morning at this time", vec![row("monday morning", "2026-07-20T08:00", "2026-07-20T12:00")]),
        ("at this time in the morning", vec![row("in the morning", "1970-01-01T08:00", "1970-01-01T12:00")]),
        ("at this time at night", vec![row("at night", "1970-01-01T20:00", "1970-01-02T00:00")]),
        (
            "at this time in the afternoon tomorrow",
            vec![row("in the afternoon tomorrow", "2026-07-15T12:00", "2026-07-15T16:00")],
        ),
        ("at this time about 2 years ago", vec![row("2 years ago", "2024-01-01T00:00", "2025-01-01T00:00")]),
        ("at this time within 3 days", vec![row("within 3 days", "2026-07-14T00:00", "2026-07-17T00:00")]),
        ("last 3 days at the moment", vec![last_3_days()]),
        ("at this time in the last 3 days", vec![last_3_days()]),
        ("at this time over the last 3 days", vec![last_3_days()]),
        ("at this time in the 1990s", vec![row("1990s", "1990-01-01T00:00", "2000-01-01T00:00")]),
        // Kept presents: no joining neighbour qualifies these.
        ("at this time", vec![now("at this time")]),
        ("at this time of writing", vec![now("at this time")]),
        ("starting at present", vec![("starting at present".to_owned(), local(REFERENCE), None)]),
    ]);
}

/// The modified periods after `in` qualify the phrase too. The two
/// APIs spell the mention with and without the joining `in`, so the
/// bounds and the single filter are what this pins.
#[test]
fn a_modified_period_beside_the_phrase_qualifies_it() {
    let reference = turbo_query::DateTime::parse(REFERENCE).unwrap();
    let one = OnePassQueryAnalyzer::builder().with_reference_datetime(reference).build().unwrap();
    let profile = QueryAnalysisProfile::with_reference_datetime(reference);
    for (query, start, end) in [
        ("at this time in early 2020", "2020-01-01T00:00", "2020-05-01T00:00"),
        ("at this time in late march", "2027-03-16T00:00", "2027-04-01T00:00"),
    ] {
        let want = vec![(local(start), local(end))];
        let one_rows: Vec<_> = one
            .analyze(query)
            .unwrap()
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((t.start_epoch_seconds, t.end_epoch_seconds)),
                _ => None,
            })
            .collect();
        let profile_rows: Vec<_> = profile
            .analyze(query)
            .unwrap()
            .temporal_filters()
            .map(|(_, t)| (t.start_epoch_seconds, t.end_epoch_seconds))
            .collect();
        assert_eq!((one_rows, profile_rows), (want.clone(), want), "{query}");
    }
}

/// A hyphenated compound of `time` or `moment` is no present phrase,
/// as the spaced compound already is none.
#[test]
fn a_hyphenated_compound_is_no_present() {
    check(&[
        ("at this time-slot", Vec::new()),
        ("at this time-zone", Vec::new()),
        ("at this time-frame", Vec::new()),
        ("at the present time-slot", Vec::new()),
        ("at the moment-to-moment", Vec::new()),
        ("at this time slot", Vec::new()),
        ("at present-day prices", Vec::new()),
    ]);
    assert_eq!(free_text("at this time-slot"), "time slot");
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
        ("at present everything is fine", vec![now("at present")]),
        ("at present everyone agrees", vec![now("at present")]),
        ("at present nothing moves", vec![now("at present")]),
        ("at present nobody objects", vec![now("at present")]),
        ("at present something changes", vec![now("at present")]),
        ("at present must run", vec![now("at present")]),
        ("at present should run", vec![now("at present")]),
        ("at present 5 stores are open", vec![now("at present")]),
        ("at present until we close", vec![now("at present")]),
        ("at present till we close", vec![now("at present")]),
        ("at present til we close", vec![now("at present")]),
        ("at present thru lunch", vec![now("at present")]),
        ("at present up to capacity", vec![now("at present")]),
        ("at present, value is up", vec![now("at present")]),
        ("at present - value is up", vec![now("at present")]),
        ("at this time only", vec![now("at this time")]),
        ("at this time we ship", vec![now("at this time")]),
        ("2 hours starting at present", vec![row("2 hours starting at present", REFERENCE, "2026-07-14T19:51:43")]),
    ]);
}

/// An indefinite pronoun is a noun complement, not a gerund. An actual
/// activity after `of` still allows the present reading.
#[test]
fn an_indefinite_pronoun_after_of_is_no_present() {
    check(&[
        ("at this time of something", Vec::new()),
        ("at this time of anything", Vec::new()),
        ("at this time of writing", vec![now("at this time")]),
    ]);
    assert_eq!(free_text("at this time of something"), "time something");
}

/// A range word behind the phrase does not qualify it: the range starts
/// at the reference day, as it does after `now`. `at the minute` once
/// lost its start there.
#[test]
fn a_range_starts_at_the_phrase() {
    let until_friday = |surface: &str| row(surface, "2026-07-14T00:00", "2026-07-18T00:00");
    for phrase in ["at the minute", "at the moment", "at this time", "at present", "at the present time", "right now"] {
        for tail in ["until friday", "till friday", "to friday", "through friday", "- friday"] {
            let range = format!("{phrase} {tail}");
            let photos = format!("photos {range}");
            check(&[(&range, vec![until_friday(&range)]), (&photos, vec![until_friday(&range)])]);
            assert_eq!(free_text(&range), "", "{range}");
        }
        for range in [format!("between {phrase} and friday"), format!("from {phrase} to friday")] {
            check(&[(&range, vec![until_friday(&range)])]);
        }
    }
}

/// After a time the phrase names that time, and a range from there does
/// not start at the reference day. `at the minute` says now there too.
#[test]
fn a_range_after_a_time_starts_at_that_time() {
    let last_year = || row("last year", "2025-01-01T00:00", "2026-01-01T00:00");
    let before_friday_ends = || ("until friday".to_owned(), None, local("2026-07-18T00:00"));
    check(&[
        ("last year at this time until friday", vec![last_year(), before_friday_ends()]),
        ("last year at the moment until friday", vec![last_year(), before_friday_ends()]),
        (
            "tomorrow at the minute until friday",
            vec![
                row("tomorrow", "2026-07-15T00:00", "2026-07-16T00:00"),
                row("at the minute until friday", "2026-07-14T00:00", "2026-07-18T00:00"),
            ],
        ),
    ]);
}

/// A range never takes the front of a day with a time and leaves the
/// rest behind as a filter that contradicts it: `right now until 6pm`
/// ends today, and `tomorrow` begins after it. The end keeps its whole
/// bound, with the present beside it where `now` keeps it.
#[test]
fn a_range_does_not_cut_the_day_and_time_that_end_it() {
    let six = |surface: &str| (surface.to_owned(), None, local("2026-07-15T18:00"));
    check(&[
        ("now until 6pm tomorrow", vec![now("now"), six("until 6pm tomorrow")]),
        ("right now until 6pm tomorrow", vec![now("right now"), six("until 6pm tomorrow")]),
        ("at the minute until 6pm tomorrow", vec![now("at the minute"), six("until 6pm tomorrow")]),
        ("right now until tomorrow at 6pm", vec![now("right now"), six("until tomorrow at 6pm")]),
        ("right now until 6pm", vec![row("right now until 6pm", REFERENCE, "2026-07-14T18:00")]),
        ("at this time until 6pm", vec![row("at this time until 6pm", REFERENCE, "2026-07-14T18:00")]),
    ]);
}

/// Every present phrase keeps its present beside a time behind a range
/// word that no range takes whole, as `now` and `at the minute` do. The
/// `at` phrases once left that time alone, which behind `until` also takes
/// in every time before the reference instant, with their noun in the free
/// text. A part of the end is still the end of a bound (`until late
/// tomorrow`), and the present stands as well beside the end after `to`
/// and `up to`, and beside an end with a modifier of its own (`until
/// around friday at 5pm`, `until 6pm tomorrow or later`).
#[test]
fn a_present_phrase_stands_beside_a_bound() {
    let until = |surface: &str, end: &str| (surface.to_owned(), None, local(end));
    let since = |surface: &str, start: &str| (surface.to_owned(), local(start), None);
    for phrase in ["now", "right now", "at the minute", "at the moment", "at this time", "at present"]
        .into_iter()
        .chain(["at the present time"])
    {
        for (word, bound, end) in [
            ("", "until 6pm tomorrow", "2026-07-15T18:00"),
            ("", "until tomorrow at 6pm", "2026-07-15T18:00"),
            ("", "till friday at 5pm", "2026-07-17T17:00"),
            ("", "until tomorrow morning", "2026-07-15T08:00"),
            ("", "until 2026-07-20T18:00", "2026-07-20T18:00"),
            ("up ", "until 6pm tomorrow", "2026-07-15T18:00"),
            ("up ", "until friday", "2026-07-18T00:00"),
            ("", "until late tomorrow", "2026-07-16T00:00"),
            ("", "till late tomorrow", "2026-07-16T00:00"),
            ("up ", "until early friday", "2026-07-17T00:00"),
            ("up ", "until the end of the month", "2026-08-01T00:00"),
            ("", "up to friday", "2026-07-18T00:00"),
            ("", "until around friday at 5pm", "2026-07-17T17:00"),
        ] {
            let query = format!("{phrase} {word}{bound}");
            check(&[(&query, vec![now(phrase), until(bound, end)])]);
            assert_eq!(free_text(&query), "", "{query}");
        }
        // The time behind the range word, where the word opens no bound.
        for (tail, other) in [
            ("to 6pm tomorrow", row("6pm tomorrow", "2026-07-15T18:00", "2026-07-15T19:00")),
            ("until before friday at 5pm", until("before friday at 5pm", "2026-07-17T17:00")),
            ("until after 6pm tomorrow", since("after 6pm tomorrow", "2026-07-15T18:00")),
            ("until 6pm tomorrow or later", since("6pm tomorrow or later", "2026-07-15T18:00")),
        ] {
            let query = format!("{phrase} {tail}");
            check(&[(&query, vec![now(phrase), other])]);
            assert_eq!(free_text(&query), "", "{query}");
        }
        // The profile leaves `til` in the free text, so the two APIs differ
        // in the bound. Both keep the present beside it.
        for tail in ["til 6pm tomorrow", "up til friday at 5pm", "til late tomorrow"] {
            let query = format!("{phrase} {tail}");
            assert_eq!(free_text(&query), "", "{query}");
            for (api, rows) in both(&query) {
                assert_eq!((rows.len(), rows.first()), (2, Some(&now(phrase))), "{api} {query}");
            }
        }
    }
    check(&[(
        "last year at this time until 6pm tomorrow",
        vec![row("last year", "2025-01-01T00:00", "2026-01-01T00:00"), until("until 6pm tomorrow", "2026-07-15T18:00")],
    )]);
}

/// A length under a comparison is no time and names none, so the phrase
/// keeps its present beside it on either side, as `now` does. `at the
/// minute` once lost its present there, and the other phrases never had
/// it: the bound stood alone, with their noun in the free text.
#[test]
fn a_bounded_length_beside_the_phrase_qualifies_nothing() {
    for phrase in ["now", "right now", "at the minute", "at the moment", "at this time", "at present"]
        .into_iter()
        .chain(["at the present time"])
    {
        for length in ["up to 3 days", "at most an hour", "no more than 2 hours", "at least 30 minutes"] {
            for query in [format!("{phrase} {length}"), format!("{phrase} for {length}")] {
                check(&[(&query, vec![now(phrase), unbounded(length)])]);
                assert_eq!(free_text(&query), "", "{query}");
            }
            let before = format!("{length} {phrase}");
            check(&[(&before, vec![unbounded(length), now(phrase)])]);
            assert_eq!(free_text(&before), "", "{before}");
        }
    }
    // A length that a move turns into a time still names the moment.
    check(&[("at the moment 3 days ago", vec![row("3 days ago", "2026-07-11T00:00", "2026-07-12T00:00")])]);
}

/// `and`, `or`, a comma and a semicolon open another time and do not
/// qualify the phrase: it keeps its present beside that time, as `now`
/// does. `at the minute` once lost its present there, and left `minute`
/// in the free text.
#[test]
fn a_conjunction_or_a_comma_opens_another_time() {
    let friday = || row("friday", "2026-07-17T00:00", "2026-07-18T00:00");
    let until_friday = || ("until friday".to_owned(), None, local("2026-07-18T00:00"));
    let tomorrow = || row("tomorrow", "2026-07-15T00:00", "2026-07-16T00:00");
    for phrase in ["at the minute", "at the moment", "at this time", "at present", "at the present time", "right now"] {
        for (tail, other) in [
            (" and friday", friday()),
            (" or until friday", until_friday()),
            (", until friday", until_friday()),
            ("; friday", friday()),
            (" and tomorrow", tomorrow()),
        ] {
            let query = format!("{phrase}{tail}");
            check(&[(&query, vec![now(phrase), other])]);
            assert_eq!(free_text(&query), "", "{query}");
        }
    }
    // Right after a time the phrase still names that time.
    check(&[("tomorrow at this time and friday", vec![tomorrow(), friday()])]);
}
