//! A move from a point takes the whole phrase it is read from or none of
//! it. The tail of a length (`an hour` in `half an hour`, `3 hours` in `1
//! day and 3 hours`) is not moved on its own, a head with no bound for
//! the move keeps its length, a full stop ends the sentence the move is
//! in, a clock that starts a range or is the length of a past point is not
//! moved, and a head before a move from a day already moved reads as it
//! does before a move from the day it lands on. An upper head keeps its
//! length, so the point keeps the bound a move would drop, and a clock
//! that goes on after the match is not cut from its point.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte, Range};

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
/// 01:25. The phrase stays free text, as before a move from `now`, and a
/// comparison head before the refused length stays with it, though its
/// words are stopwords.
#[test]
fn a_length_with_no_exact_span_moves_no_instant() {
    check(
        "nl",
        &[
            ("1.25 months after now", vec![], "1.25 months after now"),
            ("at least 1.25 months after now", vec![], "at least 1.25 months after now"),
            ("over 1.25 months after now", vec![], "over 1.25 months after now"),
        ],
    );
    check(
        "en",
        &[
            ("at least 1.25 months after now", vec![], "at least 1.25 months now"),
            ("over 1.25 months after now", vec![], "over 1.25 months now"),
            // The `no` of the head stays with it.
            ("no less than 1.5 months before 2 days ago", vec![], "no less than 1.5 months 2 days ago"),
            ("no less than half a year before 2 days ago", vec![], "no less than half year 2 days ago"),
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
/// today` is free text, and so is the same move from `2 days ago`. A
/// cue head bounds the fractional move from the landed day whole, as
/// it bounds the clock spelling (changed pin: `no less than half a
/// day before 2 days ago` once read nothing). `within` keeps the
/// window of its length, as it always did there.
#[test]
fn a_head_before_a_moved_day_reads_as_before_the_day() {
    check(
        "en",
        &[
            ("less than half a day before today", vec![], "less half day today"),
            ("less than half a day before 2 days ago", vec![], "less half day 2 days ago"),
            (
                "no less than half a day before 2 days ago",
                vec![row("no less than half a day before 2 days ago", Lte, None, at("2026-07-11T12:00"))],
                "",
            ),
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

/// An upper head (`at most`, `under`, `up to`, `no more than`, Spanish
/// `como máximo` and `no más de`) would bound only the far end of a move,
/// and the moved point alone drops the point the move starts from. So
/// the length keeps its head and the point its bound, as on main. A lower
/// head bounds the moved point, a window reads both ends, and a move of
/// whole days from today keeps the reading it always had.
#[test]
fn an_upper_head_keeps_its_length_and_the_point_its_bound() {
    let after_five = row("after 5pm", Gt, tod("17:00"), None);
    check(
        "en",
        &[
            ("at most 3 hours after 5pm", vec![length("at most 3 hours", Lte), after_five.clone()], ""),
            (
                "under 3 hours after today",
                vec![length("under 3 hours", Lt), row("after today", Gte, at("2026-07-15T00:00"), None)],
                "",
            ),
            (
                "up to 30 minutes before 5pm",
                vec![length("up to 30 minutes", Lte), row("before 5pm", Lt, None, tod("17:00"))],
                "",
            ),
            (
                "no more than three hours before noon",
                vec![length("no more than three hours", Lte), row("before noon", Lt, None, tod("12:00"))],
                "",
            ),
            ("no more than 3 hours after 5pm", vec![length("no more than 3 hours", Lte), after_five.clone()], ""),
            ("not more than 3 hours after 5pm", vec![length("not more than 3 hours", Lte), after_five], ""),
            ("at least 3 hours after 5pm", vec![row("at least 3 hours after 5pm", Gte, tod("20:00"), None)], ""),
            (
                "at most 2 days after today",
                vec![row("at most 2 days after today", Lt, None, at("2026-07-17T00:00"))],
                "",
            ),
            (
                "no more than 3 hours before today",
                vec![row("no more than 3 hours before today", Gte, at("2026-07-13T21:00"), None)],
                "",
            ),
        ],
    );
    let before_five = row("antes de las 5", Lt, None, tod("05:00"));
    check(
        "es",
        &[
            ("como máximo 3 horas antes de las 5", vec![length("como máximo 3 horas", Lte), before_five.clone()], ""),
            ("no más de 3 horas antes de las 5", vec![length("no más de 3 horas", Lte), before_five], ""),
            (
                "no más de media hora antes de mediodía",
                vec![length("no más de media hora", Lte), row("antes de mediodía", Lt, None, tod("12:00"))],
                "",
            ),
            ("más de 3 horas antes de las 5", vec![row("más de 3 horas antes de las 5", Lt, None, tod("02:00"))], ""),
        ],
    );
}

/// A clock written with a colon goes on past the hour a match can stop
/// at, a clock after a day belongs to that day, and a clock that starts a
/// range belongs to the range, so none is cut from its point: `3 hours
/// after tomorrow at 17` is not moved with `:00 to 19:00` left over, `half
/// an hour after today` is not moved with `5pm - 7pm` left over, and
/// `less than 3 hours after tomorrow at 9` is not moved before `to 5pm`.
/// Those rows read as on main. With nothing after it the point is moved.
#[test]
fn a_clock_that_goes_on_is_not_cut_from_its_point() {
    let range = row("after tomorrow at 17:00 to 19:00", Gte, at("2026-07-15T19:00"), None);
    let tomorrow = at("2026-07-15T00:00");
    let five_to_seven = row("17:00 to 19:00", Range, tod("17:00"), tod("19:00"));
    check(
        "en",
        &[
            ("3 hours after tomorrow at 17:00 to 19:00", vec![length("3 hours", Eq), range], ""),
            (
                "less than 3 hours after tomorrow at 17:00 to 19:00",
                vec![
                    row("less than 3 hours after tomorrow", Range, tomorrow, at("2026-07-15T03:00")),
                    five_to_seven.clone(),
                ],
                "",
            ),
            (
                "more than 3 hours after tomorrow at 17:00 to 19:00",
                vec![row("more than 3 hours after tomorrow", Gt, at("2026-07-15T03:00"), None), five_to_seven],
                "",
            ),
            (
                "less than 3 hours after tomorrow at 9 to 5pm",
                vec![
                    row("less than 3 hours after tomorrow", Range, tomorrow, at("2026-07-15T03:00")),
                    row("9 to 5pm", Range, tod("09:00"), tod("17:00")),
                ],
                "",
            ),
            (
                "less than 3 hours after tomorrow at 9",
                vec![row(
                    "less than 3 hours after tomorrow at 9",
                    Range,
                    at("2026-07-15T09:00"),
                    at("2026-07-15T12:00"),
                )],
                "",
            ),
            (
                "half an hour after today 5pm - 7pm",
                vec![length("half an hour", Eq), row("after today 5pm - 7pm", Gte, at("2026-07-14T19:00"), None)],
                "",
            ),
            (
                "3 hours after today 5pm",
                vec![row("3 hours after today 5pm", Range, at("2026-07-14T20:00"), at("2026-07-14T21:00"))],
                "",
            ),
        ],
    );
    check(
        "nl",
        &[(
            "meer dan 30 minuten na morgen om 17:00 t/m 19:00",
            vec![
                row("meer dan 30 minuten na morgen", Gt, at("2026-07-15T00:30"), None),
                row("17:00 t/m 19:00", Range, tod("17:00"), tod("19:00")),
            ],
            "",
        )],
    );
    check(
        "es",
        &[(
            "3 horas después de las 17:00 al viernes",
            vec![
                length("3 horas", Eq),
                row("después de las 17:00", Gt, tod("17:00"), None),
                row("viernes", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00")),
            ],
            "",
        )],
    );
}
