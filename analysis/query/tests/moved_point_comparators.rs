//! A comparator head before a moved point bounds the distance moved, as
//! `more than 3 days ago` does: `at most 3 days ago` is on or after the
//! day three days back, `over 3 days after christmas` is after the day
//! three days past it. The head reads the same in both default profiles.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

type Row = (String, String, QueryComparisonOp, Option<i64>, Option<i64>, String);

/// A query, its value span, its comparison, and its bounds as local times.
type Want<'a> = (&'a str, &'a str, QueryComparisonOp, Option<&'a str>, Option<&'a str>);

/// The one temporal filter of `query` and the free text left over.
fn row(language: &str, query: &str) -> Row {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let [filter] = plan.filters.as_slice() else { panic!("{language} {query}: {:?}", plan.filters) };
    let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{language} {query}: {filter:?}") };
    (
        filter.surface.clone(),
        query[filter.value_span.range()].to_owned(),
        filter.comparison,
        t.start_epoch_seconds,
        t.end_epoch_seconds,
        plan.free_text,
    )
}

/// Each query, its value span, and the bound it reads, in both profiles.
fn check(rows: &[Want<'_>]) {
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        for &(query, value, op, start, end) in rows {
            let want = (query.to_owned(), value.to_owned(), op, start.map(local), end.map(local), String::new());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_comparator_head_bounds_a_point_moved_into_the_past() {
    use QueryComparisonOp::{Gte, Lt, Lte, Range};
    let back3 = Some("2026-07-11T00:00");
    let after_back3 = Some("2026-07-12T00:00");
    check(&[
        // The reading these follow.
        ("more than 3 days ago", "3 days", Lt, None, back3),
        ("less than 3 days ago", "3 days", Range, after_back3, Some("2026-07-15T00:00")),
        // At most three days back is that day or later.
        ("at most 3 days ago", "3 days", Gte, back3, None),
        ("up to 3 days ago", "3 days", Gte, back3, None),
        ("max 3 days ago", "3 days", Gte, back3, None),
        // Over three days back is before that day.
        ("over 3 days ago", "3 days", Lt, None, back3),
        // At least three days back is that instant or earlier, as the
        // same span in hours reads.
        ("at least 3 days ago", "3 days", Lte, None, back3),
    ]);
}

#[test]
fn a_comparator_head_bounds_a_point_moved_into_the_future() {
    use QueryComparisonOp::{Gte, Lt};
    check(&[
        // The reading these follow.
        ("more than 3 days after christmas", "more than 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
        ("more than 3 days from today", "more than 3 days from today", Gte, Some("2026-07-18T00:00"), None),
        ("más de 3 días a partir de hoy", "más de 3 días a partir de hoy", Gte, Some("2026-07-18T00:00"), None),
        // Over three days on is after the day it lands on.
        ("over 3 days after christmas", "over 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
        // At least three days on is that day or later.
        ("at least 3 days after christmas", "at least 3 days after christmas", Gte, Some("2026-12-28T00:00"), None),
        ("al menos 3 días después de hoy", "al menos 3 días después de hoy", Gte, Some("2026-07-17T00:00"), None),
        // At most two weeks on is that day or earlier.
        ("at most 2 weeks from today", "at most 2 weeks from today", Lt, None, Some("2026-07-29T00:00")),
    ]);
}

#[test]
fn other_heads_units_and_spanish_heads_read_the_same_way() {
    use QueryComparisonOp::{Gte, Lte, Range};
    check(&[
        ("AT MOST 3 DAYS AGO", "3 DAYS", Gte, Some("2026-07-11T00:00"), None),
        ("not over 3 days ago", "3 days", Gte, Some("2026-07-11T00:00"), None),
        ("a maximum of 3 days ago", "3 days", Gte, Some("2026-07-11T00:00"), None),
        ("at most 3 hours ago", "3 hours", Gte, Some("2026-07-13T21:00"), None),
        // A strict upper head is the window `less than` reads: up to now
        // for a clock move, and between today and the moved day, neither
        // included, for a calendar move from a named day.
        ("less than 3 hours ago", "3 hours", Range, Some("2026-07-13T21:00"), Some("2026-07-14T00:00")),
        ("under 3 hours ago", "3 hours", Range, Some("2026-07-13T21:00"), Some("2026-07-14T00:00")),
        (
            "under 2 weeks from today",
            "under 2 weeks from today",
            Range,
            Some("2026-07-15T00:00"),
            Some("2026-07-28T00:00"),
        ),
        ("at least 3 days before christmas", "at least 3 days before christmas", Lte, None, Some("2026-12-22T00:00")),
        (
            "por lo menos 3 días después de hoy",
            "por lo menos 3 días después de hoy",
            Gte,
            Some("2026-07-17T00:00"),
            None,
        ),
        (
            "un máximo de 3 días antes de navidad",
            "un máximo de 3 días antes de navidad",
            Gte,
            Some("2026-12-22T00:00"),
            None,
        ),
        ("como mínimo hace 3 días", "como mínimo hace 3 días", Lte, None, Some("2026-07-11T00:00")),
    ]);
}

/// `less than` and `menos de` before a named point read the window
/// `under` reads, in both directions, and their `no` negation keeps the
/// moved day on its own side of the point, as `no fewer than` does.
#[test]
fn less_than_and_menos_de_read_the_window_before_a_named_point() {
    use QueryComparisonOp::{Gte, Lte, Range};
    check(&[
        (
            "less than 3 days before christmas",
            "less than 3 days before christmas",
            Range,
            Some("2026-12-23T00:00"),
            Some("2026-12-25T00:00"),
        ),
        (
            "no less than 3 days before christmas",
            "no less than 3 days before christmas",
            Lte,
            None,
            Some("2026-12-22T00:00"),
        ),
        (
            "not less than 3 days before christmas",
            "not less than 3 days before christmas",
            Lte,
            None,
            Some("2026-12-22T00:00"),
        ),
        (
            "menos de 3 días antes de navidad",
            "menos de 3 días antes de navidad",
            Range,
            Some("2026-12-23T00:00"),
            Some("2026-12-25T00:00"),
        ),
        (
            "menos de 3 días después de navidad",
            "menos de 3 días después de navidad",
            Range,
            Some("2026-12-26T00:00"),
            Some("2026-12-28T00:00"),
        ),
        (
            "no menos de 3 días antes de navidad",
            "no menos de 3 días antes de navidad",
            Lte,
            None,
            Some("2026-12-22T00:00"),
        ),
        (
            "no menos de 3 días después de navidad",
            "no menos de 3 días después de navidad",
            Gte,
            Some("2026-12-28T00:00"),
            None,
        ),
    ]);
}

/// A head cut off by a line break or a comma does not bound the point.
#[test]
fn a_separated_head_leaves_the_moved_day_alone() {
    for language in ["en", "es"] {
        for query in ["at most\n3 days ago", "at most, 3 days ago"] {
            let (surface, _, op, start, end, _) = row(language, query);
            assert_eq!(
                (surface.as_str(), op, start, end),
                (
                    "3 days ago",
                    QueryComparisonOp::Range,
                    Some(local("2026-07-11T00:00")),
                    Some(local("2026-07-12T00:00"))
                ),
                "{language} {query:?}"
            );
        }
    }
}

/// A head after the move word bounds the move the way the same head
/// before the moved point does, and the move word stays in the filter.
#[test]
fn a_comparator_head_after_the_move_word_bounds_the_moved_point() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let ahead3 = Some("2026-07-17T00:00");
    let after_ahead3 = Some("2026-07-18T00:00");
    check(&[
        // The reading these follow.
        ("hace más de 3 días", "3 días", Lt, None, Some("2026-07-11T00:00")),
        ("in more than 3 days", "3 days", Gte, after_ahead3, None),
        // At least three days back is that instant or earlier.
        ("hace al menos 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
        // At least three days on is that day or later.
        ("en al menos 3 días", "3 días", Gte, ahead3, None),
        ("in at least 3 days", "3 days", Gte, ahead3, None),
        // At most three days on is that day or earlier.
        ("in at most 3 days", "3 days", Lt, None, after_ahead3),
        ("hace como máximo 3 días", "3 días", Gte, Some("2026-07-11T00:00"), None),
    ]);
}

/// A strict upper head after the move word is the window `less than`
/// reads after the move word: the days between today and the moved day,
/// neither included, into the future, and the days between the moved
/// day and today into the past. Its `no` negation keeps the moved day,
/// so the two split the side of the point.
#[test]
fn a_strict_upper_head_after_the_move_word_reads_the_window() {
    use QueryComparisonOp::{Gte, Lte, Range};
    let from_today = Some("2026-07-14T00:00");
    let ahead3 = Some("2026-07-17T00:00");
    let back_window_start = Some("2026-07-12T00:00");
    let end_of_today = Some("2026-07-15T00:00");
    check(&[
        ("in under 3 days", "3 days", Range, from_today, ahead3),
        ("in fewer than 3 days", "3 days", Range, from_today, ahead3),
        ("in less than 3 days", "3 days", Range, from_today, ahead3),
        ("hace under 3 días", "3 días", Range, back_window_start, end_of_today),
        ("hace fewer than 3 días", "3 días", Range, back_window_start, end_of_today),
        ("hace menos de 3 días", "3 días", Range, back_window_start, end_of_today),
        ("en under 3 días", "3 días", Range, from_today, ahead3),
        ("en menos de 3 días", "3 días", Range, from_today, ahead3),
        // The negation meets the strict head on the moved day.
        ("in no under 3 days", "3 days", Gte, ahead3, None),
        ("in no fewer than 3 days", "3 days", Gte, ahead3, None),
        ("in no less than 3 days", "3 days", Gte, ahead3, None),
        ("hace no under 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
        ("hace no fewer than 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
        ("hace no menos de 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
    ]);
}

/// The query window reaches the move word before a head of any length,
/// so a three-word head after the move word reads as the grammar reads
/// it, with the move word kept in the filter.
#[test]
fn the_window_keeps_the_move_word_before_a_three_word_head() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let ahead3 = Some("2026-07-17T00:00");
    let after_ahead3 = Some("2026-07-18T00:00");
    check(&[
        // A two-word head already fits the window.
        ("en al menos 3 días", "3 días", Gte, ahead3, None),
        ("hace por lo menos 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
        ("en por lo menos 3 días", "3 días", Gte, ahead3, None),
        ("en un máximo de 2 semanas", "2 semanas", Lt, None, Some("2026-07-29T00:00")),
        ("en un mínimo de 2 semanas", "2 semanas", Gte, Some("2026-07-28T00:00"), None),
        ("En Por Lo Menos 3 Días", "3 Días", Gte, ahead3, None),
        ("en por lo menos tres días", "tres días", Gte, ahead3, None),
        ("hace un máximo de 2 semanas", "2 semanas", Gte, Some("2026-06-30T00:00"), None),
        ("in a maximum of 3 days", "3 days", Lt, None, after_ahead3),
        ("in a minimum of 3 days", "3 days", Gte, ahead3, None),
    ]);
}

/// A spelled 31 after a three-word head keeps the move word, as its
/// digit twin does, and bounds the moved point the same way.
#[test]
fn the_window_keeps_the_move_word_before_a_spelled_31() {
    use QueryComparisonOp::Gte;
    let ahead31 = Some("2026-08-14T00:00");
    check(&[
        ("en por lo menos 31 días", "31 días", Gte, ahead31, None),
        ("en por lo menos treinta y uno días", "treinta y uno días", Gte, ahead31, None),
    ]);
}

/// A line break or a comma between the move word and a head keeps the
/// move word out, whatever the head's length.
#[test]
fn a_separated_move_word_stays_out_of_a_long_head() {
    for language in ["en", "es"] {
        for query in
            ["en\nal menos 3 días", "en, al menos 3 días", "en\npor lo menos 3 días", "en, por lo menos 3 días"]
        {
            let (surface, value, op, start, end, _) = row(language, query);
            let head = query[2..].trim_start_matches([',', '\n', ' ']);
            assert_eq!(
                (surface.as_str(), value.as_str(), op, start, end),
                (head, "3 días", QueryComparisonOp::Gte, None, None),
                "{language} {query:?}"
            );
        }
    }
}

/// A negated head after the move word bounds the move the way the same
/// negated head before the moved point does, and the move word and the
/// negation stay in the filter.
#[test]
fn a_negated_head_after_the_move_word_bounds_the_moved_point() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let back3 = Some("2026-07-11T00:00");
    let ahead3 = Some("2026-07-17T00:00");
    let after_ahead3 = Some("2026-07-18T00:00");
    check(&[
        // The readings these follow.
        ("not over 3 days from now", "3 days", Lt, None, after_ahead3),
        ("no more than 3 days from now", "3 days", Lt, None, after_ahead3),
        ("no fewer than 3 days from now", "3 days", Gte, ahead3, None),
        ("no more than 3 days ago", "3 days", Gte, back3, None),
        ("hace al menos 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
        // Not over three days on is that day or earlier.
        ("in not over 3 days", "3 days", Lt, None, after_ahead3),
        ("in no greater than 3 days", "3 days", Lt, None, after_ahead3),
        ("in not higher than 3 days", "3 days", Lt, None, after_ahead3),
        ("in greater than 3 days", "3 days", Gte, after_ahead3, None),
        ("in higher than 3 days", "3 days", Gte, after_ahead3, None),
        ("in not over 3 hours", "3 hours", Lte, None, Some("2026-07-14T03:00")),
        ("hace al menos 0 días", "0 días", Lte, None, Some("2026-07-14T00:00")),
        ("in at most 1 week and 0 hours", "1 week and 0 hours", Lt, None, Some("2026-07-22T00:00")),
        ("in no above 3 days", "3 days", Lt, None, after_ahead3),
        ("in not exceeding 3 days", "3 days", Lt, None, after_ahead3),
        ("in no more than 3 days", "3 days", Lt, None, after_ahead3),
        ("in not more than 3 days", "3 days", Lt, None, after_ahead3),
        ("in no more than 2 weeks", "2 weeks", Lt, None, Some("2026-07-29T00:00")),
        ("IN NO MORE THAN 3 DAYS", "3 DAYS", Lt, None, after_ahead3),
        ("en no más de 3 días", "3 días", Lt, None, after_ahead3),
        ("en no ma\u{0301}s de 3 días", "3 días", Lt, None, after_ahead3),
        // Not under three days on is that day or later.
        ("in no under 3 days", "3 days", Gte, ahead3, None),
        ("in not below 3 days", "3 days", Gte, ahead3, None),
        ("in no less than 3 days", "3 days", Gte, ahead3, None),
        ("in not less than 3 days", "3 days", Gte, ahead3, None),
        ("in no fewer than 3 days", "3 days", Gte, ahead3, None),
        ("in not lower than 3 days", "3 days", Gte, ahead3, None),
        ("en no menos de 3 días", "3 días", Gte, ahead3, None),
        // No more than three days back is that day or later.
        ("hace no más de 3 días", "3 días", Gte, back3, None),
        ("hace no ma\u{0301}s de 3 días", "3 días", Gte, back3, None),
        ("Hace No Más De 3 Días", "3 Días", Gte, back3, None),
        // No less than three days back is that day or earlier, as at
        // least three days back is.
        ("hace no menos de 3 días", "3 días", Lte, None, Some("2026-07-11T00:00")),
    ]);
}

/// An `ago` tail after the duration moves the point into the past, so
/// a negated head after `in` does not bound a future move there. The
/// one filter keeps the past reading of the twin head, and no second
/// filter reads the tail on its own. The `in` before the head is free
/// text in the Spanish profile and a stopword in the English one.
#[test]
fn an_ago_tail_after_in_keeps_the_past_reading() {
    use QueryComparisonOp::{Gte, Lte};
    let back3 = Some("2026-07-11T00:00");
    let back3h = Some("2026-07-13T21:00");
    let rows = [
        ("in no more than 3 days ago", "no more than 3 days ago", "3 days", Gte, back3, None),
        ("in at most 3 days ago", "at most 3 days ago", "3 days", Gte, back3, None),
        ("in no less than 3 days ago", "no less than 3 days ago", "3 days", Lte, None, Some("2026-07-11T00:00")),
        ("in at least 3 days ago", "at least 3 days ago", "3 days", Lte, None, Some("2026-07-11T00:00")),
        ("in no more than 3 hours ago", "no more than 3 hours ago", "3 hours", Gte, back3h, None),
        ("in at most 3 hours ago", "at most 3 hours ago", "3 hours", Gte, back3h, None),
        ("in no less than 3 hours ago", "no less than 3 hours ago", "3 hours", Lte, None, back3h),
        ("in at least 3 hours ago", "at least 3 hours ago", "3 hours", Lte, None, back3h),
    ];
    let mut failures = Vec::new();
    for language in ["en", "es"] {
        let free = if language == "es" { "in" } else { "" };
        for &(query, surface, value, op, start, end) in &rows {
            let want = (surface.to_owned(), value.to_owned(), op, start.map(local), end.map(local), free.to_owned());
            let got = row(language, query);
            if got != want {
                failures.push(format!("{language} {query}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn negated_distance_heads_include_the_threshold() {
    use QueryComparisonOp::{Gt, Gte, Lte};
    for negation in ["no", "not"] {
        for head in ["under", "below", "fewer than", "lower than", "less than"] {
            let ago = format!("{negation} {head} 3 days ago");
            let before = format!("{negation} {head} 3 days before christmas");
            let after = format!("{negation} {head} 3 days after christmas");
            let hours = format!("{negation} {head} 3 hours ago");
            check(&[
                (&ago, "3 days", Lte, None, Some("2026-07-11T00:00")),
                (&before, &before, Lte, None, Some("2026-12-22T00:00")),
                (&after, &after, Gte, Some("2026-12-28T00:00"), None),
                (&hours, "3 hours", Lte, None, Some("2026-07-13T21:00")),
            ]);
        }
    }
    check(&[
        ("no less 3 days before christmas", "no less 3 days before christmas", Lte, None, Some("2026-12-22T00:00")),
        ("not over 3 days before christmas", "not over 3 days before christmas", Gte, Some("2026-12-22T00:00"), None),
        ("a minimum of 3 days ago", "3 days", Lte, None, Some("2026-07-11T00:00")),
        ("NOT UNDER 3 DAYS AGO", "3 DAYS", Lte, None, Some("2026-07-11T00:00")),
        ("not at least 3 days ago", "3 days", Gt, Some("2026-07-11T00:00"), None),
    ]);
}

#[test]
fn an_adjacent_day_is_a_date_but_an_explicit_day_is_a_distance() {
    use QueryComparisonOp::{Gte, Lt};
    let eve = "at most the day before christmas";
    let earliest = "at least the day before christmas";
    let distance = "at most a day before christmas";
    let after = "at most the day after christmas";
    check(&[
        (eve, eve, Lt, None, Some("2026-12-25T00:00")),
        (earliest, earliest, Gte, Some("2026-12-24T00:00"), None),
        (distance, distance, Gte, Some("2026-12-24T00:00"), None),
        (after, after, Lt, None, Some("2026-12-27T00:00")),
    ]);
}

#[test]
fn a_zero_distance_keeps_its_direction_and_comparator() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let before = "at least 0 days before christmas";
    let after = "at most 0 days after christmas";
    check(&[
        ("at most 0 days ago", "0 days", Gte, Some("2026-07-14T00:00"), None),
        ("at most 0 hours ago", "0 hours", Gte, Some("2026-07-14T00:00"), None),
        ("at most 0 days 2 hours ago", "0 days 2 hours", Gte, Some("2026-07-13T22:00"), None),
        ("over 0 days ago", "0 days", Lt, None, Some("2026-07-14T00:00")),
        (before, before, Lte, None, Some("2026-12-25T00:00")),
        (after, after, Lt, None, Some("2026-12-26T00:00")),
        ("at most 1 week and 0 days ago", "1 week and 0 days", Gte, Some("2026-07-07T00:00"), None),
        ("como mínimo hace 0 días", "como mínimo hace 0 días", Lte, None, Some("2026-07-14T00:00")),
    ]);
}

#[test]
fn zero_clock_components_keep_calendar_bounds_and_written_spans() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let before = "at most 1 week and 0 hours before christmas";
    let after = "at most 1 week and 0 hours after christmas";
    let spanish = "como máximo 1 semana y 0 horas antes de navidad";
    check(&[
        ("at least 1 week and 0 hours ago", "1 week and 0 hours", Lte, None, Some("2026-07-07T00:00")),
        ("at most 1 week and 0 hours later", "1 week and 0 hours", Lt, None, Some("2026-07-22T00:00")),
        (before, before, Gte, Some("2026-12-18T00:00"), None),
        (after, after, Lt, None, Some("2027-01-02T00:00")),
        (spanish, spanish, Gte, Some("2026-12-18T00:00"), None),
        ("at least 0 hours ago", "0 hours", Lte, None, Some("2026-07-14T00:00")),
        ("at least 1 week and 2 hours ago", "1 week and 2 hours", Lte, None, Some("2026-07-06T22:00")),
    ]);
}

#[test]
fn spanish_extremes_keep_the_move_and_source_offsets_in_both_accent_encodings() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let value = "2 semanas";
    for language in ["en", "es"] {
        let analyzer = OnePassQueryAnalyzer::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        for (spellings, future, past) in [
            (
                ["maximo", "máximo", "ma\u{0301}ximo", "MA\u{0301}XIMO"],
                (Lt, None, Some(local("2026-07-29T00:00"))),
                (Gte, Some(local("2026-06-30T00:00")), None),
            ),
            (
                ["minimo", "mínimo", "mi\u{0301}nimo", "MI\u{0301}NIMO"],
                (Gte, Some(local("2026-07-28T00:00")), None),
                (Lte, None, Some(local("2026-06-30T00:00"))),
            ),
        ] {
            for word in spellings {
                for head in [format!("un {word} de"), format!("como {word}"), format!("{word} de")] {
                    for (mover, want) in [("en", future), ("hace", past)] {
                        let query = format!("{mover} {head} {value}");
                        let plan = analyzer.analyze(&query).unwrap();
                        let [filter] = plan.filters.as_slice() else {
                            panic!("{language} {query}: {:?}", plan.filters)
                        };
                        let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
                        assert_eq!(filter.span.range(), 0..query.len(), "{language} {query}");
                        assert_eq!(filter.surface, query, "{language} {query}");
                        assert_eq!(
                            filter.value_span.range(),
                            query.len() - value.len()..query.len(),
                            "{language} {query}"
                        );
                        assert_eq!(&query[filter.value_span.range()], value);
                        assert_eq!(
                            (filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds),
                            want,
                            "{language} {query}"
                        );
                        assert_eq!(plan.free_text, "", "{language} {query}");
                    }
                }
            }
        }
    }
}
