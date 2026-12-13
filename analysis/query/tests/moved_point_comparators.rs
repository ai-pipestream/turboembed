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
    use QueryComparisonOp::{Gte, Lt};
    let back3 = Some("2026-07-11T00:00");
    let after_back3 = Some("2026-07-12T00:00");
    check(&[
        // The reading these follow.
        ("more than 3 days ago", "3 days", Lt, None, back3),
        ("less than 3 days ago", "3 days", Gte, back3, None),
        // At most three days back is that day or later.
        ("at most 3 days ago", "3 days", Gte, back3, None),
        ("up to 3 days ago", "3 days", Gte, back3, None),
        ("max 3 days ago", "3 days", Gte, back3, None),
        // Over three days back is before that day.
        ("over 3 days ago", "3 days", Lt, None, back3),
        // At least three days back is that day or earlier.
        ("at least 3 days ago", "3 days", Lt, None, after_back3),
    ]);
}

#[test]
fn a_comparator_head_bounds_a_point_moved_into_the_future() {
    use QueryComparisonOp::{Gte, Lt};
    check(&[
        // The reading these follow.
        ("more than 3 days after christmas", "more than 3 days after christmas", Gte, Some("2026-12-29T00:00"), None),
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
    use QueryComparisonOp::{Gt, Gte, Lt};
    check(&[
        ("AT MOST 3 DAYS AGO", "3 DAYS", Gte, Some("2026-07-11T00:00"), None),
        ("not over 3 days ago", "3 days", Gte, Some("2026-07-11T00:00"), None),
        ("a maximum of 3 days ago", "3 days", Gte, Some("2026-07-11T00:00"), None),
        ("at most 3 hours ago", "3 hours", Gte, Some("2026-07-13T21:00"), None),
        // A strict upper bound on a clock move reads as `less than` does.
        ("less than 3 hours ago", "3 hours", Gt, Some("2026-07-13T21:00"), None),
        ("under 3 hours ago", "3 hours", Gt, Some("2026-07-13T21:00"), None),
        ("under 2 weeks from today", "under 2 weeks from today", Lt, None, Some("2026-07-28T00:00")),
        ("at least 3 days before christmas", "at least 3 days before christmas", Lt, None, Some("2026-12-23T00:00")),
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
        ("como mínimo hace 3 días", "como mínimo hace 3 días", Lt, None, Some("2026-07-12T00:00")),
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
    use QueryComparisonOp::{Gte, Lt};
    let ahead3 = Some("2026-07-17T00:00");
    let after_ahead3 = Some("2026-07-18T00:00");
    check(&[
        // The reading these follow.
        ("hace más de 3 días", "3 días", Lt, None, Some("2026-07-11T00:00")),
        ("in more than 3 days", "3 days", Gte, after_ahead3, None),
        // At least three days back is that day or earlier.
        ("hace al menos 3 días", "3 días", Lt, None, Some("2026-07-12T00:00")),
        // At least three days on is that day or later.
        ("en al menos 3 días", "3 días", Gte, ahead3, None),
        ("in at least 3 days", "3 days", Gte, ahead3, None),
        // At most three days on is that day or earlier.
        ("in at most 3 days", "3 days", Lt, None, after_ahead3),
        ("hace como máximo 3 días", "3 días", Gte, Some("2026-07-11T00:00"), None),
    ]);
}

/// The query window reaches the move word before a head of any length,
/// so a three-word head after the move word reads as the grammar reads
/// it, with the move word kept in the filter.
#[test]
fn the_window_keeps_the_move_word_before_a_three_word_head() {
    use QueryComparisonOp::{Gte, Lt};
    let ahead3 = Some("2026-07-17T00:00");
    let after_ahead3 = Some("2026-07-18T00:00");
    check(&[
        // A two-word head already fits the window.
        ("en al menos 3 días", "3 días", Gte, ahead3, None),
        ("hace por lo menos 3 días", "3 días", Lt, None, Some("2026-07-12T00:00")),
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
