//! A comparator head from the shared cue table before a moved point is
//! one mention with the head, bounded the way `more than 3 days ago` is:
//! into the past a longer move is earlier, into the future it is later.

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

/// Each row's surface, modifier and bounds, read on 2026-07-14.
fn rows(annotator: &TimeAnnotator, text: &str) -> Vec<(String, String, Option<i64>, Option<i64>)> {
    let reference = DateTime::parse("2026-07-14T00:00:00").unwrap();
    let rows = annotator.find(text, ViewId::SOURCE, Some(reference));
    assert_eq!(rows.check(), Ok(()), "{text}");
    rows.spans
        .iter()
        .map(|(ix, span)| {
            let r = rows.get(ix);
            (text[span.range()].to_string(), r.modifier.to_string(), r.start, r.end)
        })
        .collect()
}

fn one(
    text: &str,
    modifier: &str,
    start: Option<&str>,
    end: Option<&str>,
) -> Vec<(String, String, Option<i64>, Option<i64>)> {
    vec![(text.to_string(), modifier.to_string(), start.map(local), end.map(local))]
}

#[test]
fn an_english_head_bounds_the_moved_point() {
    let english = TimeAnnotator::english();
    let back3 = Some("2026-07-11T00:00");
    for (text, modifier, start, end) in [
        // The reading these follow.
        ("more than 3 days ago", "before", None, back3),
        ("over 3 days ago", "before", None, back3),
        ("at most 3 days ago", "since", back3, None),
        ("at most the day before christmas", "until", None, Some("2026-12-24T00:00")),
        ("at most 0 days ago", "since", Some("2026-07-14T00:00"), None),
        ("at most 1 week and 0 days ago", "since", Some("2026-07-07T00:00"), None),
        ("greater than 0 days ago", "before", None, Some("2026-07-14T00:00")),
        ("no higher than 0 days ago", "since", Some("2026-07-14T00:00"), None),
        ("greater than the day before christmas", "after", Some("2026-12-24T00:00"), None),
        ("up to 3 days ago", "since", back3, None),
        ("max 3 days ago", "since", back3, None),
        ("a maximum of 3 days ago", "since", back3, None),
        ("not over 3 days ago", "since", back3, None),
        ("as late as 3 days ago", "until", None, back3),
        ("at least 3 days ago", "until", None, back3),
        ("no fewer than 3 days ago", "until", None, back3),
        ("no more than 3 days ago", "since", back3, None),
        ("no less than 3 days ago", "until", None, back3),
        ("not under 3 days ago", "until", None, back3),
        ("no below 3 days before christmas", "until", None, Some("2026-12-22T00:00")),
        ("minimum 3 days ago", "until", None, back3),
        ("more than 3 days after christmas", "after", Some("2026-12-28T00:00"), None),
        ("over 3 days after christmas", "after", Some("2026-12-28T00:00"), None),
        ("at least 3 days after christmas", "since", Some("2026-12-28T00:00"), None),
        ("at most 2 weeks from today", "until", None, Some("2026-07-28T00:00")),
        ("under 2 weeks from today", "before", None, Some("2026-07-28T00:00")),
        ("at most 3 days before christmas", "since", Some("2026-12-22T00:00"), None),
        ("AT MOST 3 DAYS AGO", "since", back3, None),
    ] {
        assert_eq!(rows(&english, text), one(text, modifier, start, end), "{text}");
    }
}

#[test]
fn a_spanish_head_bounds_the_moved_point() {
    let spanish = TimeAnnotator::spanish();
    for (text, modifier, start, end) in [
        ("al menos 3 días después de hoy", "since", Some("2026-07-17T00:00"), None),
        ("por lo menos 3 días después de hoy", "since", Some("2026-07-17T00:00"), None),
        ("como máximo 2 semanas después de hoy", "until", None, Some("2026-07-28T00:00")),
        ("un máximo de 3 días antes de navidad", "since", Some("2026-12-22T00:00"), None),
        ("como mínimo hace 0 días", "until", None, Some("2026-07-14T00:00")),
        ("como mínimo hace 3 días", "until", None, Some("2026-07-11T00:00")),
        ("Al Menos 3 Dias Despues De Hoy", "since", Some("2026-07-17T00:00"), None),
    ] {
        assert_eq!(rows(&spanish, text), one(text, modifier, start, end), "{text}");
    }
}

/// A head the table does not hold, a head cut off by a line break or a
/// comma, and a point no duration moved stay as they were.
#[test]
fn other_heads_and_unmoved_points_keep_their_reading() {
    let english = TimeAnnotator::english();
    let day = |text: &str| one(text, "", Some("2026-07-11T00:00"), None);
    for text in ["at most\n3 days ago", "at most, 3 days ago", "min 3 days ago"] {
        assert_eq!(rows(&english, text), day("3 days ago"), "{text}");
    }
    // `greater than` before a point no duration moved compares the point
    // itself; before a moved point it bounds the distance, as `more than`
    // does.
    assert_eq!(rows(&english, "greater than 2016"), one("greater than 2016", "after", Some("2017-01-01T00:00"), None));
    assert_eq!(
        rows(&english, "greater than 3 days ago"),
        one("greater than 3 days ago", "before", None, Some("2026-07-11T00:00"))
    );
    // A zero shift does not grant zero-length bare durations or recurrences.
    for text in ["0 days", "every 0 days"] {
        assert!(rows(&english, text).is_empty(), "{text}");
    }
    let christmas = one("christmas", "", Some("2026-12-25T00:00"), None);
    assert_eq!(rows(&english, "at least christmas"), christmas);
}

/// A head after the move word bounds the move as the same head before
/// the moved point does: `in at most 3 days` reads as `at most 3 days
/// from now`, `hace al menos 3 días` as `al menos hace 3 días`.
#[test]
fn a_head_after_the_move_word_bounds_the_moved_point() {
    let english = TimeAnnotator::english();
    let ahead3 = Some("2026-07-17T00:00");
    let back3 = Some("2026-07-11T00:00");
    for (text, modifier, start, end) in [
        // The reading these follow.
        ("in more than 3 days", "after", ahead3, None),
        ("in at most 3 days", "until", None, ahead3),
        ("in up to 3 days", "until", None, ahead3),
        ("in at least 3 days", "since", ahead3, None),
        ("in over 3 days", "after", ahead3, None),
        ("in under 3 days", "before", None, ahead3),
        ("in a maximum of 2 weeks", "until", None, Some("2026-07-28T00:00")),
        ("IN AT MOST 3 DAYS", "until", None, ahead3),
    ] {
        assert_eq!(rows(&english, text), one(text, modifier, start, end), "{text}");
    }
    let spanish = TimeAnnotator::spanish();
    for (text, modifier, start, end) in [
        // The reading these follow.
        ("hace más de 3 días", "before", None, back3),
        ("hace al menos 3 días", "until", None, back3),
        ("hace por lo menos 3 días", "until", None, back3),
        ("hace como máximo 3 días", "since", back3, None),
        ("en al menos 3 días", "since", ahead3, None),
        ("en un máximo de 3 días", "until", None, ahead3),
        ("Hace Al Menos 3 Días", "until", None, back3),
    ] {
        assert_eq!(rows(&spanish, text), one(text, modifier, start, end), "{text}");
    }
}

/// A negated head after the move word bounds the move as the same
/// negated head before the moved point does: `in no more than 3 days`
/// reads as `no more than 3 days from now`.
#[test]
fn a_negated_head_after_the_move_word_bounds_the_moved_point() {
    let english = TimeAnnotator::english();
    let ahead3 = Some("2026-07-17T00:00");
    let back3 = Some("2026-07-11T00:00");
    for (text, modifier, start, end) in [
        // The reading these follow.
        ("not over 3 days from now", "until", None, ahead3),
        ("in not over 3 days", "until", None, ahead3),
        ("in no more than 3 days", "until", None, ahead3),
        ("in not more than 3 days", "until", None, ahead3),
        ("in no less than 3 days", "since", ahead3, None),
        ("in not less than 3 days", "since", ahead3, None),
        ("in no fewer than 3 days", "since", ahead3, None),
        ("In No More Than 3 Days", "until", None, ahead3),
    ] {
        assert_eq!(rows(&english, text), one(text, modifier, start, end), "{text}");
    }
    let spanish = TimeAnnotator::spanish();
    for (text, modifier, start, end) in [
        // The reading these follow.
        ("hace al menos 3 días", "until", None, back3),
        ("en no más de 3 días", "until", None, ahead3),
        ("en no ma\u{0301}s de 3 días", "until", None, ahead3),
        ("en no menos de 3 días", "since", ahead3, None),
        ("hace no más de 3 días", "since", back3, None),
        ("hace no ma\u{0301}s de 3 días", "since", back3, None),
        ("hace no menos de 3 días", "until", None, back3),
        ("HACE NO MAS DE 3 DIAS", "since", back3, None),
    ] {
        assert_eq!(rows(&spanish, text), one(text, modifier, start, end), "{text}");
    }
}

/// An `ago` tail after the duration moves the point into the past, so
/// a negated head after `in` does not bound a future move there. The
/// moved point keeps its past reading, as it does under the twin
/// heads.
#[test]
fn an_ago_tail_after_in_keeps_the_past_reading() {
    let english = TimeAnnotator::english();
    let back3 = Some("2026-07-11T00:00");
    let back3h = Some("2026-07-13T21:00");
    for (text, surface, modifier, start, end) in [
        ("in no more than 3 days ago", "no more than 3 days ago", "since", back3, None),
        ("in at most 3 days ago", "at most 3 days ago", "since", back3, None),
        ("in no less than 3 days ago", "no less than 3 days ago", "until", None, back3),
        ("in at least 3 days ago", "at least 3 days ago", "until", None, back3),
        ("in no more than 3 hours ago", "no more than 3 hours ago", "since", back3h, None),
        ("in at most 3 hours ago", "at most 3 hours ago", "since", back3h, None),
    ] {
        let want = vec![(surface.to_string(), modifier.to_string(), start.map(local), end.map(local))];
        assert_eq!(rows(&english, text), want, "{text}");
    }
}

#[test]
fn explicit_zero_shifts_name_the_reference_date() {
    let expected =
        ["0 days ago", "in 0 years"].map(|s| (s.to_owned(), String::new(), Some(local("2026-07-14T00:00")), None));
    assert_eq!(rows(&TimeAnnotator::english(), "0 days ago and in 0 years."), expected);
}
