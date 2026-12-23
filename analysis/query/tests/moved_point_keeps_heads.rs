//! A move from a point never takes the words out from under a head that
//! no rule reads with it. `less than 3 hours before tomorrow at 9`,
//! `within 3 hours after today` and `less than 3 hours after now` keep
//! the length with its head and the point with its bound, as they read
//! before a move in hours started at a clock or at a day's 00:00. A
//! negated head before a day already moved has its rule instead, as it
//! does before a named day: `no less than 3 days before 2 days ago`
//! binds the moved instant, the way its clock-unit twin does. A dated
//! clock that starts a range is not moved either.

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

/// Each query gives the filters wanted and no free text in the profile
/// named, with 2026-07-14 as today.
fn check(language: &str, want: &[(&str, Vec<Row>)]) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let mut failures = Vec::new();
    for (query, filters) in want {
        let want = (filters.clone(), String::new());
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

/// One filter over the whole query.
fn one(query: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> (&str, Vec<Row>) {
    (query, vec![row(query, op, start, end)])
}

/// No rule reads `less than N hours before <day at a clock>` as one
/// window, so the move does not take `3 hours before tomorrow at 9` and
/// leave `less than` behind. The forms a rule does read stay one filter.
#[test]
fn less_than_before_a_dated_clock_keeps_its_comparison() {
    let nine = at("2026-07-15T09:00");
    check(
        "en",
        &[
            (
                "less than 3 hours before tomorrow at 9",
                vec![row("less than 3 hours", Lt, None, None), row("before tomorrow at 9", Lt, None, nine)],
            ),
            (
                "less than 3 hours before july 4 at 5pm",
                vec![
                    row("less than 3 hours", Lt, None, None),
                    row("before july 4 at 5pm", Lt, None, at("2027-07-04T17:00")),
                ],
            ),
            one("less than 3 hours after tomorrow at 9", Range, nine, at("2026-07-15T12:00")),
            one("more than 3 hours before tomorrow at 9", Lt, None, at("2026-07-15T06:00")),
            one("3 hours before tomorrow at 9", Range, at("2026-07-15T06:00"), at("2026-07-15T07:00")),
            // `no less than` has a rule that bounds the moved point.
            one("no less than 3 hours before tomorrow at 9", Lte, None, at("2026-07-15T06:00")),
        ],
    );
    check(
        "es",
        &[
            (
                "menos de 3 horas antes de mañana a las 9",
                vec![row("menos de 3 horas", Lt, None, None), row("antes de mañana a las 9", Lt, None, nine)],
            ),
            one("más de 3 horas antes de mañana a las 9", Lt, None, at("2026-07-15T06:00")),
        ],
    );
}

/// `within N` is a window of its own, counted from today. A move in
/// hours, or a move from a clock or a day already moved, does not take
/// the length out of it.
#[test]
fn within_keeps_its_window_before_a_move() {
    let (today, three) = (at("2026-07-14T00:00"), at("2026-07-14T03:00"));
    let days = at("2026-07-17T00:00");
    check(
        "en",
        &[
            (
                "within 3 hours after today",
                vec![row("within 3 hours", Range, today, three), row("after today", Gte, at("2026-07-15T00:00"), None)],
            ),
            (
                "within 3 hours from 5pm",
                vec![row("within 3 hours", Range, today, three), row("from 5pm", Gte, tod("17:00"), None)],
            ),
            (
                "within 3 hours before tomorrow at 9",
                vec![
                    row("within 3 hours", Range, today, three),
                    row("before tomorrow at 9", Lt, None, at("2026-07-15T09:00")),
                ],
            ),
            (
                "within 3 days after 2 days ago",
                vec![
                    row("within 3 days", Range, today, days),
                    row("after 2 days ago", Gte, at("2026-07-13T00:00"), None),
                ],
            ),
        ],
    );
    check(
        "es",
        &[
            (
                "dentro de 3 horas después de hoy",
                vec![
                    row("dentro de 3 horas", Range, today, three),
                    row("después de hoy", Gte, at("2026-07-15T00:00"), None),
                ],
            ),
            (
                "dentro de 3 horas antes de las 5",
                vec![row("dentro de 3 horas", Range, today, three), row("antes de las 5", Lt, None, tod("05:00"))],
            ),
            (
                "dentro de 3 días después de hace 2 días",
                vec![
                    row("dentro de 3 días", Range, today, days),
                    row("después de hace 2 días", Gte, at("2026-07-13T00:00"), None),
                ],
            ),
        ],
    );
}

/// `less than N after now` has no window rule of its own: the length
/// keeps its comparison and `after now` its bound. `from now`, `more
/// than` and `no less than` read as one filter.
#[test]
fn less_than_after_now_keeps_two_readings() {
    let now = at("2026-07-14T00:00");
    check(
        "en",
        &[
            (
                "less than 3 hours after now",
                vec![row("less than 3 hours", Lt, None, None), row("after now", Gt, now, None)],
            ),
            (
                "less than 3 days after now",
                vec![row("less than 3 days", Lt, None, None), row("after now", Gt, now, None)],
            ),
            one("less than 3 hours from now", Range, now, at("2026-07-14T03:00")),
            // A calendar length moves `now` from today, so the day it lands
            // on is not in the bound, as with `more than 3 days from now`.
            one("more than 3 days after now", Gte, at("2026-07-18T00:00"), None),
            one("no less than 3 hours after now", Gte, at("2026-07-14T03:00"), None),
        ],
    );
    check(
        "es",
        &[
            (
                "menos de 3 horas después de ahora",
                vec![
                    row("menos de 3 horas después", Range, now, at("2026-07-14T03:00")),
                    row("ahora", Range, now, at("2026-07-14T00:00:01")),
                ],
            ),
            (
                "menos de 3 días después de ahora",
                vec![
                    row("menos de 3 días después", Range, now, at("2026-07-17T00:00")),
                    row("ahora", Range, now, at("2026-07-14T00:00:01")),
                ],
            ),
        ],
    );
}

/// A negated head before or from a day already moved binds the moved
/// instant, as its clock-unit twin does: `no less than 3 days before
/// 2 days ago` is the instant three days before that day or earlier,
/// not the three days before it. The strict `less than` stays the
/// window between the two days, and `no more than` before the moved
/// day keeps the day grain its named-day reading has.
#[test]
fn a_negated_head_before_a_moved_day_binds_the_moved_instant() {
    let (landed, earlier) = (at("2026-07-12T00:00"), at("2026-07-10T00:00"));
    check(
        "en",
        &[
            one("no less than 3 days before 2 days ago", Lte, None, at("2026-07-09T00:00")),
            one("not less than 3 days before 2 days ago", Lte, None, at("2026-07-09T00:00")),
            one("no less than 3 days from 2 days ago", Gte, at("2026-07-15T00:00"), None),
            one("less than 3 days before 2 days ago", Range, earlier, landed),
            one("no less than 3 days after 2 days ago", Gte, at("2026-07-15T00:00"), None),
            // A negated `more than` is one bound the other way, as it is from a named day.
            one("not more than 3 days after 2 days ago", Lte, None, at("2026-07-15T00:00")),
            // The 72-hour twins the flipped whole-day rows here claim parity with.
            one("not more than 72 hours after 2 days ago", Lte, None, at("2026-07-15T00:00")),
            one("no more than 3 days before 2 days ago", Gte, at("2026-07-09T00:00"), None),
            one("no more than 3 days after today", Lt, None, at("2026-07-18T00:00")),
            one("more than 3 days after 2 days ago", Gt, at("2026-07-15T00:00"), None),
            one("more than 72 hours after 2 days ago", Gt, at("2026-07-15T00:00"), None),
            // Before today the written clock length counts from now at
            // the reference instant, so the bound closes at the same
            // instant its hours twin names.
            one("no less than 3 days before today", Lte, None, at("2026-07-11T00:00")),
        ],
    );
    check(
        "es",
        &[
            one("no menos de 3 días antes de hace 2 días", Lte, None, at("2026-07-09T00:00")),
            one("menos de 3 días antes de hace 2 días", Range, earlier, landed),
        ],
    );
}

/// A day at a clock that starts a range is not moved, as a bare clock is
/// not: the length and the bound on the range stay two readings.
#[test]
fn a_dated_clock_that_starts_a_range_is_not_moved() {
    check(
        "en",
        &[
            (
                "3 hours after tomorrow at 9 to 5pm",
                vec![
                    row("3 hours", Eq, None, None),
                    row("after tomorrow at 9 to 5pm", Gte, at("2026-07-15T17:00"), None),
                ],
            ),
            one("3 hours after tomorrow at 9", Range, at("2026-07-15T12:00"), at("2026-07-15T13:00")),
        ],
    );
}

/// A point that is refused before a range connector is not moved without
/// the word that ends its hour either: `tomorrow at 9 pm` is not cut to
/// `tomorrow at 9`, which would read 09:00 and leave `pm` in the free
/// text. The length and the bounds stay as they read before the move.
#[test]
fn an_hour_is_not_cut_from_the_word_that_ends_it() {
    let friday = row("friday", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00"));
    check(
        "en",
        &[
            (
                "3 days after tomorrow at 9 pm to friday",
                vec![
                    row("3 days", Eq, None, None),
                    row("after tomorrow at 9 pm", Gt, at("2026-07-15T21:00"), None),
                    friday.clone(),
                ],
            ),
            (
                "3 days after tomorrow at 9 oclock to friday",
                vec![
                    row("3 days", Eq, None, None),
                    row("after tomorrow at 9 oclock", Gt, at("2026-07-15T09:00"), None),
                    friday.clone(),
                ],
            ),
            (
                "3 days after tomorrow at 9 p.m. to friday",
                vec![
                    row("3 days", Eq, None, None),
                    row("after tomorrow at 9 p.m.", Gt, at("2026-07-15T21:00"), None),
                    friday.clone(),
                ],
            ),
            (
                "3 hours after tomorrow at 9 pm to 11 pm",
                vec![
                    row("3 hours", Eq, None, None),
                    row("after tomorrow at 9 pm to 11 pm", Gte, at("2026-07-15T23:00"), None),
                ],
            ),
            (
                "3 days after july 4 at 5 pm until july 10",
                vec![
                    row("3 days", Eq, None, None),
                    row("after july 4 at 5 pm", Gt, at("2027-07-04T17:00"), None),
                    row("until july 10", Lt, None, at("2027-07-11T00:00")),
                ],
            ),
            // With nothing after the hour's own words the point is moved,
            // at the end of a sentence too.
            one("3 days after tomorrow at 9 pm", Range, at("2026-07-18T21:00"), at("2026-07-18T22:00")),
            (
                "3 days after tomorrow at 9 pm. friday",
                vec![
                    row("3 days after tomorrow at 9 pm", Range, at("2026-07-18T21:00"), at("2026-07-18T22:00")),
                    friday,
                ],
            ),
            one("3 hours after tomorrow at 9 pm", Range, at("2026-07-16T00:00"), at("2026-07-16T01:00")),
            // A day with no time of day has no hour to be cut from.
            (
                "3 days after christmas am",
                vec![row("3 days after christmas", Range, at("2026-12-28T00:00"), at("2026-12-29T00:00"))],
            ),
        ],
    );
    let viernes = row("hasta el viernes", Lt, None, at("2026-07-18T00:00"));
    check(
        "es",
        &[
            (
                "3 días después de mañana a las 9 pm hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 pm", Gt, at("2026-07-15T21:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a las 9 horas hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 horas", Gt, at("2026-07-15T09:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a las 9 h hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 h", Gt, at("2026-07-15T09:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a la 1 hora hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a la 1 hora", Gt, at("2026-07-15T01:00"), None),
                    viernes.clone(),
                ],
            ),
            (
                "3 días después de mañana a las 9 p.m. hasta el viernes",
                vec![
                    row("3 días", Eq, None, None),
                    row("después de mañana a las 9 p.m.", Gt, at("2026-07-15T21:00"), None),
                    viernes,
                ],
            ),
            one("3 días después de mañana a las 9 pm", Range, at("2026-07-18T21:00"), at("2026-07-18T22:00")),
        ],
    );
}
