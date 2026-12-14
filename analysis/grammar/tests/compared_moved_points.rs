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
        ("up to 3 days ago", "since", back3, None),
        ("max 3 days ago", "since", back3, None),
        ("a maximum of 3 days ago", "since", back3, None),
        ("not over 3 days ago", "since", back3, None),
        ("as late as 3 days ago", "until", None, back3),
        ("at least 3 days ago", "until", None, back3),
        ("no fewer than 3 days ago", "until", None, back3),
        ("not under 3 days ago", "until", None, back3),
        ("no below 3 days before christmas", "until", None, Some("2026-12-22T00:00")),
        ("minimum 3 days ago", "until", None, back3),
        ("more than 3 days after christmas", "after", Some("2026-12-28T00:00"), None),
        ("over 3 days after christmas", "after", Some("2026-12-28T00:00"), None),
        ("at least 3 days after christmas", "since", Some("2026-12-28T00:00"), None),
        ("at most 2 weeks from today", "until", None, Some("2026-07-28T00:00")),
        ("under 2 weeks from today", "", Some("2026-07-15T00:00"), Some("2026-07-28T00:00")),
        ("under 3 days ago", "after", back3, Some("2026-07-15T00:00")),
        ("at most 3 days before christmas", "since", Some("2026-12-22T00:00"), None),
        ("AT MOST 3 DAYS AGO", "since", back3, None),
        // `less than` reaches a named point in both directions: the
        // window lies between the point and the moved day, and `no less
        // than` keeps the moved day on its side, as `no fewer than` does.
        ("less than 3 days before christmas", "", Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
        ("no less than 3 days before christmas", "until", None, Some("2026-12-22T00:00")),
        ("not less than 3 days before christmas", "until", None, Some("2026-12-22T00:00")),
    ] {
        assert_eq!(rows(&english, text), one(text, modifier, start, end), "{text}");
    }
    // A clock length makes no window: the comparison stays on the
    // duration and `before christmas` keeps its own bound.
    let clock = rows(&english, "less than 3 days and 2 hours before christmas");
    assert_eq!(
        clock,
        [
            ("less than 3 days and 2 hours".to_string(), "less".to_string(), None, None),
            ("before christmas".to_string(), "before".to_string(), None, Some(local("2026-12-25T00:00"))),
        ]
    );
    // A length with no day between the point and the moved day has no
    // window, in either direction.
    for text in ["less than 1 day after christmas", "less than 1 day before christmas"] {
        assert!(rows(&english, text).is_empty(), "{text}");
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
        // `menos de` reads the window `less than` reads, before and
        // after a named point, and `no menos de` meets it on the moved
        // day, as `al menos` bounds it.
        ("menos de 3 días antes de navidad", "", Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
        ("menos de 3 días después de navidad", "", Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
        ("no menos de 3 días antes de navidad", "until", None, Some("2026-12-22T00:00")),
        ("no menos de 3 días después de navidad", "since", Some("2026-12-28T00:00"), None),
        ("Al Menos 3 Dias Despues De Hoy", "since", Some("2026-07-17T00:00"), None),
    ] {
        assert_eq!(rows(&spanish, text), one(text, modifier, start, end), "{text}");
    }
    for text in ["menos de 1 día antes de navidad", "menos de 1 día después de navidad"] {
        assert!(rows(&spanish, text).is_empty(), "{text}");
    }
}

/// Dutch `minder dan` reads the same window before a named point that
/// `na` reads after it, and the inclusive `meer dan` stays one-sided.
#[test]
fn a_dutch_head_bounds_the_moved_point() {
    let dutch = TimeAnnotator::dutch();
    for (text, modifier, start, end) in [
        ("minder dan 3 dagen voor kerst", "", Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
        ("minder dan 3 dagen na kerst", "", Some("2026-12-26T00:00"), Some("2026-12-28T00:00")),
        ("meer dan 3 dagen voor kerst", "before", None, Some("2026-12-22T00:00")),
        ("MINDER DAN 3 DAGEN VOOR KERST", "", Some("2026-12-23T00:00"), Some("2026-12-25T00:00")),
    ] {
        assert_eq!(rows(&dutch, text), one(text, modifier, start, end), "{text}");
    }
    for text in ["minder dan 1 dag voor kerst", "minder dan 1 dag na kerst"] {
        assert!(rows(&dutch, text).is_empty(), "{text}");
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
    // `greater than` before a point compares the point itself.
    assert_eq!(
        rows(&english, "greater than 3 days ago"),
        one("greater than 3 days ago", "after", Some("2026-07-11T00:00"), None)
    );
    // A zero shift does not grant zero-length bare durations or recurrences.
    for text in ["0 days", "every 0 days"] {
        assert!(rows(&english, text).is_empty(), "{text}");
    }
    let christmas = one("christmas", "", Some("2026-12-25T00:00"), None);
    assert_eq!(rows(&english, "at least christmas"), christmas);
}

#[test]
fn explicit_zero_shifts_name_the_reference_date() {
    let expected =
        ["0 days ago", "in 0 years"].map(|s| (s.to_owned(), String::new(), Some(local("2026-07-14T00:00")), None));
    assert_eq!(rows(&TimeAnnotator::english(), "0 days ago and in 0 years."), expected);
}
