//! Moves from a point already moved, a negated `less than` before a move,
//! and a move from a day with a bare hour or a part of the day, in both
//! default profiles. A day moved by whole days is the day it lands on, so
//! `1 month after 1 day ago` is `1 month after yesterday`. Two moves that
//! are not one move in the order they were said are not read as one.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gt, Gte, Lt, Range};

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

/// A time of day as the seconds after midnight its bounds carry.
fn tod(s: &str) -> Option<i64> {
    at(&format!("1970-01-01T{s}"))
}

fn analyzer(language: &str, (year, month, day): (i32, u8, u8)) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(year, month, day).unwrap())
        .build()
        .unwrap()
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

/// Each query gives the filters wanted and no free text, in the profiles
/// named, with `today` as the reference day.
fn check(languages: &[&str], today: (i32, u8, u8), want: &[(&str, Vec<Row>)]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language, today);
        for (query, filters) in want {
            let want = (filters.clone(), String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {today:?} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One filter over the whole query.
fn one(query: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> (&str, Vec<Row>) {
    (query, vec![(query.to_owned(), op, start, end)])
}

const BOTH: &[&str] = &["en", "es"];

/// The day before March 1 is February 28, and a month after it is March
/// 28: the day is found first, then moved, as `yesterday` is.
#[test]
fn a_month_or_a_year_moves_the_day_the_first_move_lands_on() {
    check(
        BOTH,
        (2026, 3, 1),
        &[
            one("1 month after yesterday", Range, at("2026-03-28T00:00"), at("2026-03-29T00:00")),
            one("1 month after 1 day ago", Range, at("2026-03-28T00:00"), at("2026-03-29T00:00")),
            one("1 month before 1 day ago", Range, at("2026-01-28T00:00"), at("2026-01-29T00:00")),
            one("more than 1 month after 1 day ago", Gte, at("2026-03-29T00:00"), None),
            one("1 mes después de hace 1 día", Range, at("2026-03-28T00:00"), at("2026-03-29T00:00")),
            one("1 mes antes de hace 1 día", Range, at("2026-01-28T00:00"), at("2026-01-29T00:00")),
            one("1 month after 1 week ago", Range, at("2026-03-22T00:00"), at("2026-03-23T00:00")),
        ],
    );
    check(BOTH, (2024, 3, 1), &[one("1 month after 1 day ago", Range, at("2024-03-29T00:00"), at("2024-03-30T00:00"))]);
    check(
        BOTH,
        (2024, 2, 29),
        &[
            one("1 year after yesterday", Range, at("2025-02-28T00:00"), at("2025-03-01T00:00")),
            one("1 year after 1 day ago", Range, at("2025-02-28T00:00"), at("2025-03-01T00:00")),
            one("1 year before 1 day ago", Range, at("2023-02-28T00:00"), at("2023-03-01T00:00")),
        ],
    );
}

/// A day moved by whole days reads as that day does with `less than` and
/// `more than` too: the same bounds as from `yesterday`.
#[test]
fn a_compared_move_from_a_moved_day_reads_as_from_that_day() {
    for language in BOTH {
        let analyzer = analyzer(language, (2026, 3, 1));
        for (moved, named) in [
            ("less than 1 month after 1 day ago", "less than 1 month after yesterday"),
            ("less than 3 days after 1 day ago", "less than 3 days after yesterday"),
            ("more than 1 month after 1 day ago", "more than 1 month after yesterday"),
            ("no less than 1 month after 1 day ago", "no less than 1 month after yesterday"),
            ("less than 3 hours after 1 day ago", "less than 3 hours after yesterday"),
        ] {
            let (got, free) = rows(&analyzer, moved);
            let (want, _) = rows(&analyzer, named);
            let bounds = |rows: &[Row]| rows.iter().map(|r| (r.1, r.2, r.3)).collect::<Vec<_>>();
            assert_eq!(bounds(&got), bounds(&want), "{language} {moved:?}: {got:?}");
            assert_eq!((got.len(), free.as_str()), (1, ""), "{language} {moved:?}: {got:?}");
        }
    }
}

/// A month ago moved on by a day or by hours is one move in the order
/// said: the month first, then the finer length. A month after a month
/// ago is not: from March 30 the month back lands on February 28 and the
/// month on from there on March 28, which no single move from March 30
/// reaches, so the two stay a length and a bound. Days after a day that
/// is not a day counted from today have no window of whole days to read
/// either, so `less than 3 days after 1 month ago` keeps its comparison.
#[test]
fn two_moves_are_one_only_in_the_order_they_were_said() {
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    check(
        BOTH,
        (2026, 3, 30),
        &[
            one("1 day after 1 month ago", Range, at("2026-03-01T00:00"), at("2026-03-02T00:00")),
            one("3 hours after 1 month ago", Range, at("2026-02-28T03:00"), at("2026-02-28T04:00")),
            (
                "1 month after 1 month ago",
                vec![length("1 month"), ("after 1 month ago".to_owned(), Gte, at("2026-03-01T00:00"), None)],
            ),
            (
                "less than 3 days after 1 month ago",
                vec![
                    ("less than 3 days".to_owned(), Lt, None, None),
                    ("after 1 month ago".to_owned(), Gte, at("2026-03-01T00:00"), None),
                ],
            ),
            one("less than 3 hours after 1 month ago", Range, at("2026-02-28T00:00"), at("2026-02-28T03:00")),
            one("no less than 3 hours after 1 month ago", Gte, at("2026-02-28T03:00"), None),
            (
                "1 month after 3 days after christmas",
                vec![length("1 month"), ("after 3 days after christmas".to_owned(), Gte, at("2026-12-29T00:00"), None)],
            ),
        ],
    );
}

/// `no less than` and `not less than` keep their negation from a clock and
/// from a day already moved, as they do from a plain day: the moved point
/// and everything after it.
#[test]
fn a_negated_less_than_includes_the_moved_point_from_a_clock_or_a_moved_day() {
    check(
        BOTH,
        (2026, 7, 14),
        &[
            one("no less than 3 hours after today", Gte, at("2026-07-14T03:00"), None),
            one("no less than 3 hours after 5pm", Gte, tod("20:00"), None),
            one("not less than 3 hours after 5pm", Gte, tod("20:00"), None),
            one("no less than 30 minutes after 17:00", Gte, tod("17:30"), None),
            one("no less than 3 hours after tomorrow at 5pm", Gte, at("2026-07-15T20:00"), None),
            one("no less than 3 hours after 2 days ago", Gte, at("2026-07-12T03:00"), None),
            one("no less than 3 days after 2 days ago", Gte, at("2026-07-15T00:00"), None),
            one("no less than 3 hours from 5pm", Gte, tod("20:00"), None),
            one("not less than 3 hours from 5pm", Gte, tod("20:00"), None),
            one("no-less-than 3 hours after 5pm", Gte, tod("20:00"), None),
            one("no less than 3 hours from tomorrow at 5pm", Gte, at("2026-07-15T20:00"), None),
            one("no menos de 3 horas a partir de las 5", Gte, tod("08:00"), None),
            one("no menos de 3 horas después de las 5", Gte, tod("08:00"), None),
            one("no menos de 3 horas después de las 5 pm", Gte, tod("20:00"), None),
            one("no menos de 3 horas después de hace 2 días", Gte, at("2026-07-12T03:00"), None),
            one("no menos de 3 días después de hace 2 días", Gte, at("2026-07-15T00:00"), None),
        ],
    );
    check(
        &["nl"],
        (2026, 7, 14),
        &[
            one("niet minder dan 3 uur na vandaag", Gte, at("2026-07-14T03:00"), None),
            one("niet minder dan 3 uur na 17:00", Gte, tod("20:00"), None),
            one("niet minder dan 3 uur na 2 dagen geleden", Gte, at("2026-07-12T03:00"), None),
        ],
    );
}

/// `today at 9` is 09:00, and a move from it starts there, not at 21:00.
#[test]
fn a_move_from_a_day_at_a_bare_hour_starts_at_the_hour_the_point_reads() {
    check(
        BOTH,
        (2026, 7, 14),
        &[
            one("today at 9", Range, at("2026-07-14T09:00"), at("2026-07-14T10:00")),
            one("3 hours after today at 9", Range, at("2026-07-14T12:00"), at("2026-07-14T13:00")),
            one("3 hours before today at 9", Range, at("2026-07-14T06:00"), at("2026-07-14T07:00")),
            one("2 days after today at 9", Range, at("2026-07-16T09:00"), at("2026-07-16T10:00")),
            one("1 week after today at 9", Range, at("2026-07-21T09:00"), at("2026-07-21T10:00")),
            one("3 days after tomorrow at 9", Range, at("2026-07-18T09:00"), at("2026-07-18T10:00")),
            one("more than 3 hours after today at 9", Gt, at("2026-07-14T12:00"), None),
            one("more than 3 hours before today at 9", Lt, None, at("2026-07-14T06:00")),
            one("hoy a las 9", Range, at("2026-07-14T09:00"), at("2026-07-14T10:00")),
            one("3 horas después de hoy a las 9", Range, at("2026-07-14T12:00"), at("2026-07-14T13:00")),
            one("2 días después de hoy a las 9", Range, at("2026-07-16T09:00"), at("2026-07-16T10:00")),
        ],
    );
}

/// Hours from a day followed by a part of it do not start at the day's
/// 00:00 and leave the part behind: the day and the part are one point,
/// and the move starts at the start of the part.
#[test]
fn hours_after_a_day_and_a_part_of_it_start_at_the_part() {
    check(
        BOTH,
        (2026, 7, 14),
        &[
            one("3 hours after tomorrow morning", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            one("3 hours after tomorrow in the morning", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            one("3 hours after tomorrow", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        ],
    );
}

/// A range connector right after the point keeps the range: `3 hours
/// after 5pm to 7pm` does not start a move at 5pm and leave `7pm` alone.
/// The length and the bound read as they do without rule B. A whole-day
/// move from a day is still the start of a range, as it always was.
#[test]
fn a_move_does_not_take_the_start_of_a_range() {
    let length = |s: &str| (s.to_owned(), Eq, None, None);
    let bound = |s: &str, op, start, end| (s.to_owned(), op, start, end);
    check(
        &["en"],
        (2026, 7, 14),
        &[
            ("3 hours after 5pm to 7pm", vec![length("3 hours"), bound("after 5pm to 7pm", Gte, tod("19:00"), None)]),
            ("3 hours after 5pm - 7pm", vec![length("3 hours"), bound("after 5pm - 7pm", Gte, tod("19:00"), None)]),
            (
                "3 hours after 5pm through 7pm",
                vec![length("3 hours"), bound("after 5pm through 7pm", Gte, tod("19:00"), None)],
            ),
            (
                "30 minutes after 5pm to 7pm",
                vec![length("30 minutes"), bound("after 5pm to 7pm", Gte, tod("19:00"), None)],
            ),
            ("3 hours before 5pm to 7pm", vec![length("3 hours"), bound("before 5pm to 7pm", Lt, None, tod("17:00"))]),
            (
                "3 hours before 5pm until 7pm",
                vec![length("3 hours"), bound("before 5pm until 7pm", Lt, None, tod("17:00"))],
            ),
            // A day that anchors the move starts no range (#4558):
            // the moved point and the end day read on their own.
            (
                "3 hours after today to tomorrow",
                vec![
                    bound("3 hours after today", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
                    bound("tomorrow", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
                ],
            ),
            (
                "3 hours before today to tomorrow",
                vec![
                    bound("3 hours before today", Range, at("2026-07-13T21:00"), at("2026-07-13T22:00")),
                    bound("tomorrow", Range, at("2026-07-15T00:00"), at("2026-07-16T00:00")),
                ],
            ),
            (
                "3 hours before 2 days ago to yesterday",
                vec![length("3 hours"), bound("before 2 days ago to yesterday", Lt, None, at("2026-07-12T00:00"))],
            ),
            (
                "3 days after 2 days ago to friday",
                vec![length("3 days"), bound("after 2 days ago to friday", Gte, at("2026-07-18T00:00"), None)],
            ),
            // No connector follows, or another word does: the move stands.
            one("3 hours after 5pm", Range, tod("20:00"), tod("21:00")),
            (
                "3 hours after 5pm and before 9pm",
                vec![
                    bound("3 hours after 5pm", Range, tod("20:00"), tod("21:00")),
                    bound("before 9pm", Lt, None, tod("21:00")),
                ],
            ),
            // A whole-day move from a day starts a range.
            one("3 days after christmas to january 5", Range, at("2026-12-28T00:00"), at("2027-01-06T00:00")),
            one("2 weeks before christmas until christmas", Range, at("2026-12-11T00:00"), at("2026-12-26T00:00")),
        ],
    );
    check(
        &["es"],
        (2026, 7, 14),
        &[
            (
                "3 horas después de las 5 hasta las 7",
                vec![
                    length("3 horas"),
                    bound("después de las 5", Gt, tod("05:00"), None),
                    bound("hasta las 7", Lt, None, tod("07:00")),
                ],
            ),
            (
                "3 horas antes de hoy hasta mañana",
                vec![
                    bound("3 horas antes de hoy", Range, at("2026-07-13T21:00"), at("2026-07-13T22:00")),
                    bound("hasta mañana", Lt, None, at("2026-07-16T00:00")),
                ],
            ),
            // The hour is part of the point, not the end of a range.
            one("3 horas después de hoy a las 9", Range, at("2026-07-14T12:00"), at("2026-07-14T13:00")),
            one("3 días después de navidad hasta el 5 de enero", Range, at("2026-12-28T00:00"), at("2027-01-06T00:00")),
        ],
    );
}
