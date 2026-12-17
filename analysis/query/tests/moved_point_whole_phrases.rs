//! A move from a point takes the whole phrase it is read from or none of
//! it. The tail of a length (`an hour` in `half an hour`, `3 hours` in `1
//! day and 3 hours`) is not moved on its own, a head with no bound for
//! the move keeps its length, a full stop ends the sentence the move is
//! in, a clock that starts a range or is the length of a past point is not
//! moved, and a head before a move from a day already moved reads as it
//! does before a move from the day it lands on.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Range};

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

/// A time of day as the seconds after midnight its bounds carry.
fn tod(s: &str) -> Option<i64> {
    at(&format!("1970-01-01T{s}"))
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with the
/// free text left over.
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

/// Each query gives the filters and the free text wanted in the profile
/// named, with 2026-07-14 as today.
fn check(language: &str, want: &[(&str, Vec<Row>, &str)]) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for (query, filters, free) in want {
        let want = (filters.clone(), (*free).to_owned());
        let got = rows(&analyzer, query);
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn row(surface: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Row {
    (surface.to_owned(), op, start, end)
}

/// A length with no bound of its own.
fn length(surface: &str, op: QueryComparisonOp) -> Row {
    row(surface, op, None, None)
}

/// `an hour after today` in `fewer than half an hour after today` and `3
/// hours before 5pm` in `1 day and 3 hours before 5pm` open inside a
/// length, so they are not moved: the length keeps its head and its
/// other parts, and the point its bound.
#[test]
fn the_tail_of_a_length_is_not_moved_alone() {
    let today = at("2026-07-14T00:00");
    let five = tod("17:00");
    check(
        "en",
        &[
            (
                "fewer than half an hour after today",
                vec![length("fewer than half an hour", Lt), row("after today", Gte, at("2026-07-15T00:00"), None)],
                "",
            ),
            (
                "less than half an hour before tomorrow",
                vec![length("less than half an hour", Lt), row("before tomorrow", Lt, None, at("2026-07-15T00:00"))],
                "",
            ),
            (
                "within half an hour before today",
                vec![
                    row("within half an hour", Range, today, at("2026-07-14T00:30")),
                    row("before today", Lt, None, today),
                ],
                "",
            ),
            ("fewer than half a day after now", vec![], "fewer half day now"),
            (
                "fewer than one and a half hours before 5pm",
                vec![length("fewer than one and a half hours", Lt), row("before 5pm", Lt, None, five)],
                "",
            ),
            (
                "1 day and 3 hours before 5pm",
                vec![length("1 day and 3 hours", Eq), row("before 5pm", Lt, None, five)],
                "",
            ),
            (
                "at least 1 day and 3 hours before 5pm",
                vec![length("at least 1 day and 3 hours", Gte), row("before 5pm", Lt, None, five)],
                "",
            ),
            (
                "fewer than 1 day and 3 hours before today",
                vec![length("fewer than 1 day and 3 hours", Lt), row("before today", Lt, None, today)],
                "",
            ),
        ],
    );
    check(
        "es",
        &[(
            "al menos 1 día y 3 horas antes de las 5",
            vec![length("al menos 1 día y 3 horas", Gte), row("antes de las 5", Lt, None, tod("05:00"))],
            "",
        )],
    );
}

/// `at least` bounds a point moved one way only. `30 minutes after 2
/// hours ago` moves back and then forward, so the length keeps its head
/// and the point its own bound. `more than` reads the moved point.
#[test]
fn a_head_with_no_bound_for_the_move_keeps_its_length() {
    let ago = at("2026-07-13T22:00");
    check(
        "en",
        &[
            (
                "at least 30 minutes after 2 hours ago",
                vec![length("at least 30 minutes", Gte), row("after 2 hours ago", Gt, ago, None)],
                "",
            ),
            (
                "at least 2 days after 2 hours ago",
                vec![length("at least 2 days", Gte), row("after 2 hours ago", Gt, ago, None)],
                "",
            ),
            (
                "more than 30 minutes after 2 hours ago",
                vec![row("more than 30 minutes after 2 hours ago", Gt, at("2026-07-13T22:30"), None)],
                "",
            ),
        ],
    );
}

/// A fraction of a month has no exact span, so it moves no instant and
/// its amount is no clock: `1.25` in `1.25 months after now` is not
/// 01:25. The phrase stays free text, as before a move from `now`.
#[test]
fn a_length_with_no_exact_span_moves_no_instant() {
    check(
        "nl",
        &[
            ("1.25 months after now", vec![], "1.25 months after now"),
            ("at least 1.25 months after now", vec![], "at least 1.25 months after now"),
            ("over 1.25 months after now", vec![], "1.25 months after now"),
        ],
    );
    check(
        "en",
        &[
            ("at least 1.25 months after now", vec![], "least 1.25 months now"),
            ("over 1.25 months after now", vec![], "1.25 months now"),
        ],
    );
}

/// `2 uur` before `geleden` is the length of a past point, not the clock
/// 02:00, so `minder dan 3 uur` is not a window after 02:00 with
/// `geleden` left over.
#[test]
fn a_dutch_hour_before_geleden_is_no_clock() {
    let ago = at("2026-07-13T22:00");
    check(
        "nl",
        &[
            (
                "minder dan 3 uur na 2 uur geleden",
                vec![length("minder dan 3 uur", Lt), row("na 2 uur geleden", Gt, ago, None)],
                "",
            ),
            (
                "minder dan 30 minuten na 2 uur geleden",
                vec![length("minder dan 30 minuten", Lt), row("na 2 uur geleden", Gt, ago, None)],
                "",
            ),
        ],
    );
}

/// The word after a full stop starts a new sentence, so a `To`, `At` or
/// Spanish `A` there does not hold the move back. The full stop of `p.m.`
/// still lets the range connector after it keep the length apart.
#[test]
fn a_full_stop_ends_the_sentence_of_the_move() {
    let nine = row("9", Range, tod("09:00"), tod("10:00"));
    check(
        "en",
        &[
            (
                "3 hours after today. To go home early.",
                vec![row("3 hours after today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00"))],
                "go home early",
            ),
            (
                "3 hours after tomorrow. At 9 we leave.",
                vec![
                    row("3 hours after tomorrow", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
                    nine.clone(),
                ],
                "leave",
            ),
            (
                "3 hours after 9 p.m. to 11 p.m.",
                vec![
                    length("3 hours", Eq),
                    row("after 9 p.m.", Gt, tod("21:00"), None),
                    row("11 p.m.", Range, tod("23:00"), at("1970-01-02T00:00")),
                ],
                "",
            ),
        ],
    );
    check(
        "es",
        &[(
            "3 horas después de hoy. A las 9 salimos.",
            vec![row("3 horas después de hoy", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")), nine],
            "salimos",
        )],
    );
}

/// `2 days ago` is the day it lands on, so a head before a move from it
/// reads as before a move from that day: `less than half a day before
/// today` is free text, and so is the same move from `2 days ago`.
/// `within` keeps the window of its length, as it always did there.
#[test]
fn a_head_before_a_moved_day_reads_as_before_the_day() {
    check(
        "en",
        &[
            ("less than half a day before today", vec![], "less half day today"),
            ("less than half a day before 2 days ago", vec![], "less half day 2 days ago"),
            ("no less than half a day before 2 days ago", vec![], "less half day 2 days ago"),
            (
                "within 2 days after 2 days ago",
                vec![
                    row("within 2 days", Range, at("2026-07-14T00:00"), at("2026-07-16T00:00")),
                    row("after 2 days ago", Gte, at("2026-07-13T00:00"), None),
                ],
                "",
            ),
        ],
    );
}

/// A clock that starts a range is not moved by a head's length: the
/// length keeps its head and the range its bound. With nothing after it
/// the clock is moved.
#[test]
fn a_clock_that_starts_a_range_is_not_moved() {
    let seven = row("after 5pm to 7pm", Gte, tod("19:00"), None);
    check(
        "en",
        &[
            ("more than 3 hours after 5pm to 7pm", vec![length("more than 3 hours", Gt), seven.clone()], ""),
            (
                "more than 3 hours after 9 p.m. to 7pm",
                vec![length("more than 3 hours", Gt), row("after 9 p.m. to 7pm", Gte, tod("19:00"), None)],
                "",
            ),
            ("no less than 3 hours after 5pm to 7pm", vec![length("no less than 3 hours", Gte), seven.clone()], ""),
            ("less than 3 hours after 5pm to 7pm", vec![length("less than 3 hours", Lt), seven], ""),
            ("more than 3 hours after 5pm", vec![row("more than 3 hours after 5pm", Gt, tod("20:00"), None)], ""),
            (
                "less than 3 hours after 5pm",
                vec![row("less than 3 hours after 5pm", Range, tod("17:00"), tod("20:00"))],
                "",
            ),
        ],
    );
}
