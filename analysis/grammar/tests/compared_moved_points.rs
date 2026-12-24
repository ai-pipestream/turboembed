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
        ("less than 0 days ago", "after", None, None),
        ("less than 0 hours ago", "after", None, None),
        ("more than 0 days ago", "before", None, Some("2026-07-14T00:00")),
        ("no less than 0 days ago", "until", None, Some("2026-07-14T00:00")),
        ("at least 0 days ago", "until", None, Some("2026-07-14T00:00")),
        ("in more than 0 days", "after", Some("2026-07-14T00:00"), None),
        ("more than 1 week and 0 hours ago", "before", None, Some("2026-07-07T00:00")),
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
        ("under 2 weeks from today", "", Some("2026-07-15T00:00"), Some("2026-07-28T00:00")),
        ("under 3 days ago", "after", back3, Some("2026-07-14T00:00")),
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
        ("hace menos de 0 días", "after", None, None),
        ("hace más de 0 días", "before", None, Some("2026-07-14T00:00")),
        ("menos de 1 semana y 0 horas antes de navidad", "", Some("2026-12-19T00:00"), Some("2026-12-25T00:00")),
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

#[test]
fn empty_named_windows_reserve_the_whole_span_only_in_queries() {
    for (annotator, text) in [
        (TimeAnnotator::english_for_queries(), "less than 1 day from today"),
        (TimeAnnotator::spanish_for_queries(), "menos de 1 día a partir de hoy"),
        (TimeAnnotator::dutch_for_queries(), "minder dan 1 dag voor kerst"),
    ] {
        assert_eq!(rows(&annotator, text), one(text, "less", None, None));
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
    for text in ["0 days", "every 0 days", "more than 0 days", "less than 0 hours"] {
        assert!(rows(&english, text).is_empty(), "{text}");
    }
    let christmas = one("christmas", "", Some("2026-12-25T00:00"), None);
    assert_eq!(rows(&english, "at least christmas"), christmas);
}

/// A head after the move word bounds the move as the same head before
/// the moved point does: `in at most 3 days` reads as `at most 3 days
/// from now`, `hace al menos 3 días` as `al menos hace 3 días`. A strict
/// upper head reads the window it reads before the moved point: the days
/// or hours between the move's start and the day or instant it lands on,
/// the moved one left out.
#[test]
fn a_head_after_the_move_word_bounds_the_moved_point() {
    let english = TimeAnnotator::english();
    let ahead3 = Some("2026-07-17T00:00");
    let back3 = Some("2026-07-11T00:00");
    let window3 = Some("2026-07-14T00:00");
    let back_window3 = Some("2026-07-14T00:00");
    for (text, modifier, start, end) in [
        // The reading these follow.
        ("in more than 3 days", "after", ahead3, None),
        ("in at most 3 days", "until", None, ahead3),
        ("in up to 3 days", "until", None, ahead3),
        ("in at least 3 days", "since", ahead3, None),
        ("in over 3 days", "after", ahead3, None),
        // A strict upper head is the window `in less than 3 days` reads:
        // from today up to the moved day, neither included.
        ("in under 3 days", "before", window3, ahead3),
        ("in fewer than 3 days", "before", window3, ahead3),
        ("in less than 3 days", "before", window3, ahead3),
        ("in under 3 hours", "before", Some("2026-07-14T00:00"), Some("2026-07-14T03:00")),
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
        // A strict upper head is the window `hace menos de 3 días`
        // reads: from the instant the move lands on to the reference one.
        ("hace menos de 3 días", "after", back3, back_window3),
        ("hace under 3 días", "after", back3, back_window3),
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

/// An inclusive past head on a zero-length calendar move bounds at the
/// reference instant, not at midnight of the reference day, while a
/// nonzero move keeps the first instant of the moved day and the strict
/// window of a zero move stays empty.
#[test]
fn a_zero_length_move_keeps_the_reference_instant() {
    let reference = DateTime::parse("2026-07-14T15:00:00").unwrap();
    let now = Some(reference.local_seconds());
    let at = |text: &str| -> Vec<(String, String, Option<i64>, Option<i64>)> {
        let rows = TimeAnnotator::english().find(text, ViewId::SOURCE, Some(reference));
        assert_eq!(rows.check(), Ok(()), "{text}");
        rows.spans
            .iter()
            .map(|(ix, span)| {
                let r = rows.get(ix);
                (text[span.range()].to_string(), r.modifier.to_string(), r.start, r.end)
            })
            .collect()
    };
    let until = |text: &str, end: Option<i64>| vec![(text.to_string(), "until".to_string(), None, end)];
    assert_eq!(at("no less than 0 days ago"), until("no less than 0 days ago", now));
    assert_eq!(at("at least 0 days ago"), until("at least 0 days ago", now));
    assert_eq!(at("no less than 3 days ago"), until("no less than 3 days ago", Some(local("2026-07-11T00:00"))));
    assert_eq!(at("less than 0 days ago"), vec![("less than 0 days ago".to_string(), "after".to_string(), None, None)]);
}

#[test]
fn explicit_zero_shifts_name_the_reference_date() {
    let expected =
        ["0 days ago", "in 0 years"].map(|s| (s.to_owned(), String::new(), Some(local("2026-07-14T00:00")), None));
    assert_eq!(rows(&TimeAnnotator::english(), "0 days ago and in 0 years."), expected);
}

/// A business or working day count moved from a day keeps the negation
/// on the whole surface: `no less than 3 business days after today` is
/// one Since mention from the day the move lands on, not the unnegated
/// range, in the document grammar of each language that reads it.
#[test]
fn a_business_day_count_keeps_the_negated_head_whole() {
    let july17 = Some("2026-07-17T00:00");
    for (annotator, text) in [
        (&TimeAnnotator::english(), "no less than 3 business days after today"),
        (&TimeAnnotator::english(), "no less than 3 working days after today"),
        (&TimeAnnotator::spanish(), "no menos de 3 días hábiles después de hoy"),
        (&TimeAnnotator::spanish(), "no menos de 3 días laborables después de hoy"),
        (&TimeAnnotator::dutch(), "niet minder dan 3 werkdagen na vandaag"),
    ] {
        assert_eq!(rows(annotator, text), one(text, "since", july17, None), "{text}");
    }
}

/// A head whose own rule cannot bound the move builds no moved
/// point in the document grammar either: the length and the bound
/// on the day stay two mentions, as on main.
#[test]
fn a_head_that_cannot_take_the_move_builds_no_point() {
    let xmas = Some(local("2026-12-25T00:00"));
    let split = |length: &str, bound: &str, modifier: &str| {
        vec![(length.to_string(), String::new(), None, None), (bound.to_string(), modifier.to_string(), xmas, None)]
    };
    let english = TimeAnnotator::english();
    for (text, want) in [
        ("under 1.5 seconds after christmas", split("1.5 seconds", "after christmas", "after")),
        ("longer than 36 hours after christmas", split("36 hours", "after christmas", "after")),
        ("under -36 hours after christmas", split("36 hours", "after christmas", "after")),
        ("under 36 hours after christmas or later", split("36 hours", "christmas or later", "since")),
    ] {
        assert_eq!(rows(&english, text), want, "{text}");
    }
    assert_eq!(
        rows(&TimeAnnotator::spanish(), "no más de 36 horas después de navidad o después"),
        vec![(
            "más de 36 horas después de navidad".to_string(),
            "after".to_string(),
            Some(local("2026-12-26T12:00")),
            None
        )]
    );
    // Control: a head its rule takes still bounds the moved point.
    assert_eq!(
        rows(&english, "under 36 hours after christmas"),
        one("under 36 hours after christmas", "before", None, Some("2026-12-26T12:00"))
    );
}

/// `max` before a clock length in Dutch and Spanish builds no moved
/// point in the document grammar either: only the English rules
/// bound a move with it, so the length and the bound on the day
/// stay two mentions, as on main. Dutch `en daarna` bounds the day
/// itself, so it keeps them apart too, and `maximaal` caps the length.
#[test]
fn max_in_dutch_and_spanish_builds_no_moved_point() {
    let split = |length: &str, bound: &str, modifier: &str, start: Option<i64>, end: Option<i64>| {
        vec![(length.to_string(), String::new(), None, None), (bound.to_string(), modifier.to_string(), start, end)]
    };
    let july20 = Some(local("2026-07-20T00:00"));
    let dutch = TimeAnnotator::dutch();
    for (text, want) in [
        ("annuleren max 48 uur voor 20 juli", split("48 uur", "voor 20 juli", "before", None, july20)),
        (
            "betaling max 24 uur na 1 augustus",
            split("24 uur", "na 1 augustus", "after", Some(local("2026-08-01T00:00")), None),
        ),
        (
            "maximaal 36 uur na kerstmis en daarna",
            vec![
                ("maximaal 36 uur".to_string(), "until".to_string(), None, None),
                ("kerstmis en daarna".to_string(), "since".to_string(), Some(local("2026-12-25T00:00")), None),
            ],
        ),
    ] {
        assert_eq!(rows(&dutch, text), want, "{text}");
    }
    let spanish = TimeAnnotator::spanish();
    for (text, want) in [
        (
            "cancelar max 48 horas antes del 20 de julio",
            split("48 horas", "antes del 20 de julio", "before", None, july20),
        ),
        (
            "max 36 horas después de navidad",
            split("36 horas", "después de navidad", "after", Some(local("2026-12-25T00:00")), None),
        ),
    ] {
        assert_eq!(rows(&spanish, text), want, "{text}");
    }
    // Controls: heads their own rules take still bound the point.
    assert_eq!(
        rows(&dutch, "maximaal 48 uur voor 20 juli"),
        one("maximaal 48 uur voor 20 juli", "since", Some("2026-07-18T00:00"), None)
    );
    assert_eq!(
        rows(&TimeAnnotator::english(), "max 48 hours before july 20"),
        one("max 48 hours before july 20", "since", Some("2026-07-18T00:00"), None)
    );
}

/// A head bounds the move only in plain words on the line of the whole
/// phrase. Broken over two lines, joined by a hyphen or an invisible
/// separator, or before a tail that bounds the day first (`and
/// greater`, `en hoger`), the length and the day stay two mentions. A
/// head the grammar reads with a bare length stays on its length there,
/// a negated one also when it is joined.
#[test]
fn a_head_off_the_line_or_joined_builds_no_moved_point() {
    let xmas = Some(local("2026-12-25T00:00"));
    let split = |length: &str, head: &str, bound: &str, modifier: &str| {
        let length = (length.to_string(), head.to_string(), None, None);
        vec![length, (bound.to_string(), modifier.to_string(), xmas, None)]
    };
    let english = TimeAnnotator::english();
    for (text, want) in [
        ("under 36 hours\nafter christmas", split("36 hours", "", "after christmas", "after")),
        ("at most 36 hours\r\nafter christmas", split("at most 36 hours", "until", "after christmas", "after")),
        ("under 36 hours after\nchristmas", split("36 hours", "", "after\nchristmas", "after")),
        (
            "not-exceeding 36 hours after christmas",
            split("not-exceeding 36 hours", "until", "after christmas", "after"),
        ),
        ("no-more-than 36 hours after christmas", split("no-more-than 36 hours", "until", "after christmas", "after")),
        ("at\u{2060}most 36 hours after christmas", split("36 hours", "", "after christmas", "after")),
        ("not\u{ad}under 36 hours after christmas", split("36 hours", "", "after christmas", "after")),
        (
            "at most 36 hours after christmas and greater",
            split("at most 36 hours", "until", "christmas and greater", "since"),
        ),
    ] {
        assert_eq!(rows(&english, text), want, "{text:?}");
    }
    assert_eq!(
        rows(&TimeAnnotator::spanish(), "como máximo 36 horas\ndespués de navidad"),
        split("como máximo 36 horas", "until", "después de navidad", "after")
    );
    let dutch = TimeAnnotator::dutch();
    for (text, want) in [
        ("hoogstens 36 uur\nna kerstmis", split("hoogstens 36 uur", "until", "na kerstmis", "after")),
        ("hoogstens 36 uur na kerstmis en hoger", split("hoogstens 36 uur", "until", "kerstmis en hoger", "since")),
    ] {
        assert_eq!(rows(&dutch, text), want, "{text:?}");
    }
}

/// A day that goes on with a part of it, a clock or a range of the clock
/// is no plain day: the length with its head and that time stay two
/// mentions. A new paragraph goes on with nothing.
#[test]
fn a_day_with_its_time_builds_no_moved_point() {
    let split = |length: &str, time: &str, modifier: &str, start: &str, end: Option<&str>| {
        let time = (time.to_string(), modifier.to_string(), Some(local(start)), end.map(local));
        vec![(length.to_string(), "until".to_string(), None, None), time]
    };
    assert_eq!(
        rows(&TimeAnnotator::spanish(), "como máximo 48 horas después del viernes por la mañana"),
        split("como máximo 48 horas", "después del viernes por la mañana", "after", "2026-07-17T12:00", None)
    );
    assert_eq!(
        rows(&TimeAnnotator::dutch(), "maximaal 36 uur na vrijdag om 10 uur"),
        split("maximaal 36 uur", "na vrijdag om 10 uur", "after", "2026-07-17T10:00", None)
    );
    let english = TimeAnnotator::english();
    assert_eq!(
        rows(&english, "at most 36 hours after friday from 9am to 5pm"),
        split("at most 36 hours", "friday from 9am to 5pm", "", "2026-07-17T09:00", Some("2026-07-17T17:00"))
    );
    assert_eq!(
        rows(&english, "at most 36 hours after christmas\n\nday shift"),
        one("at most 36 hours after christmas", "until", None, Some("2026-12-26T12:00"))
    );
}

/// A fraction of a month or a year has no exact move from a day, so no
/// head bounds it: the length with its head and the point stay two
/// mentions, as they do after `less than`.
#[test]
fn a_move_with_no_exact_span_leaves_the_length_and_the_point() {
    let english = TimeAnnotator::english();
    for (length, modifier) in [
        ("less than 1.5 months", "less"),
        ("no less than 1.5 months", "since"),
        ("no less than half a month", "since"),
        ("no less than half a year", "since"),
        ("no fewer than half a month", "since"),
        ("no less than two months and half a day", "since"),
    ] {
        let text = format!("{length} before 2 days ago");
        let got = rows(&english, &text);
        let read: Vec<_> = got.iter().map(|(s, m, start, end)| (s.as_str(), m.as_str(), *start, *end)).collect();
        assert_eq!(
            read,
            [(length, modifier, None, None), ("before 2 days ago", "before", None, Some(local("2026-07-12T00:00")))],
            "{text}"
        );
    }
}
