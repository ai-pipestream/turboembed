//! A move from a point never takes the words out from under a head that
//! no rule reads with it. `less than 3 hours before tomorrow at 9`,
//! `within 3 hours after today`, `less than 3 hours after now` and `no
//! less than 3 days before 2 days ago` keep the length with its head and
//! the point with its bound, as they read before a move in hours started
//! at a clock or at a day's 00:00. A dated clock that starts a range is
//! not moved either.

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
            one("more than 3 days after now", Gt, at("2026-07-17T00:00"), None),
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

/// A window of days before or from a day already moved has no rule that
/// takes `no` or `not` with it, so the negation stays on the length: `no
/// less than 3 days before 2 days ago` is not the three days before.
#[test]
fn no_before_a_window_from_a_moved_day_keeps_its_negation() {
    let (landed, earlier) = (at("2026-07-12T00:00"), at("2026-07-10T00:00"));
    check(
        "en",
        &[
            (
                "no less than 3 days before 2 days ago",
                vec![row("no less than 3 days", Gte, None, None), row("before 2 days ago", Lt, None, landed)],
            ),
            (
                "not less than 3 days before 2 days ago",
                vec![row("not less than 3 days", Gte, None, None), row("before 2 days ago", Lt, None, landed)],
            ),
            (
                "no less than 3 days from 2 days ago",
                vec![row("no less than 3 days", Gte, None, None), row("from 2 days ago", Gte, landed, None)],
            ),
            one("less than 3 days before 2 days ago", Range, earlier, landed),
            one("no less than 3 days after 2 days ago", Gte, at("2026-07-15T00:00"), None),
            // From a day not moved the negated head has its rule.
            one("no less than 3 days before today", Lt, None, at("2026-07-12T00:00")),
        ],
    );
    check(
        "es",
        &[
            (
                "no menos de 3 días antes de hace 2 días",
                vec![row("no menos de 3 días", Gte, None, None), row("antes de hace 2 días", Lt, None, landed)],
            ),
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
