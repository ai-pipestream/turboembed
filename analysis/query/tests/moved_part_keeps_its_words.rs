//! A move from a part of a day takes no word from a head, a range or a
//! longer length. `less than 3 hours before tonight` and `within 3 hours
//! after tomorrow morning` keep the length with its head and the part
//! with its bound, a part that starts a range (`tomorrow morning until
//! 5pm`) is not moved, and `3 days and 2 hours after tomorrow morning`
//! is one point, not `3 days` and a move by the two hours. A part with no
//! date moves before as it does after. Reference: Tuesday 2026-07-14.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Eq, Gte, Lt, Range};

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
/// named.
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

/// A length in days and hours moves from the start of the part as a
/// length in hours does, so its days are not left as a length of their
/// own beside a move by the hours. Whole days alone still do not move a
/// part.
#[test]
fn a_length_in_days_and_hours_moves_whole() {
    let moved = (at("2026-07-18T10:00"), at("2026-07-18T11:00"));
    check(
        "en",
        &[
            one("3 days and 2 hours after tomorrow morning", Range, moved.0, moved.1),
            one("3 days, 2 hours after tomorrow morning", Range, moved.0, moved.1),
            one("three days and two hours after tomorrow morning", Range, moved.0, moved.1),
            one("3 days and 2 hours before tomorrow morning", Range, at("2026-07-12T06:00"), at("2026-07-12T07:00")),
            one("1 hour and 30 minutes after tomorrow morning", Range, at("2026-07-15T09:30"), at("2026-07-15T09:31")),
            (
                "3 days after tomorrow morning",
                vec![row("3 days", Eq, None, None), row("after tomorrow morning", Gte, at("2026-07-15T12:00"), None)],
            ),
        ],
    );
    check("nl", &[one("3 dagen en 2 uur na morgenochtend", Range, moved.0, moved.1)]);
    check("es", &[one("3 días y 2 horas después de mañana por la mañana", Range, moved.0, moved.1)]);
}

/// `morning` with no date is 08:00 to 12:00 on any day, so a move within
/// a day reads a time of day before it as it does after it. A longer
/// move has no day to land on.
#[test]
fn a_part_with_no_date_moves_before_as_after() {
    check(
        "en",
        &[
            one("3 hours after morning", Range, tod("11:00"), tod("12:00")),
            one("3 hours before morning", Range, tod("05:00"), tod("06:00")),
            one("3 hours before evening", Range, tod("13:00"), tod("14:00")),
            (
                "30 hours after morning",
                vec![row("30 hours", Eq, None, None), row("after morning", Gte, tod("12:00"), None)],
            ),
            (
                "30 hours before morning",
                vec![row("30 hours", Eq, None, None), row("before morning", Lt, None, tod("08:00"))],
            ),
        ],
    );
}

/// The heads and connectors the moves give way to hold before and after
/// a part of a day too.
#[test]
fn a_head_or_a_range_keeps_the_part_from_moving() {
    let noon = at("2026-07-15T12:00");
    check(
        "en",
        &[
            (
                "less than 3 hours before tonight",
                vec![row("less than 3 hours", Lt, None, None), row("before tonight", Lt, None, at("2026-07-14T20:00"))],
            ),
            (
                "within 3 hours after tomorrow morning",
                vec![
                    row("within 3 hours", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
                    row("after tomorrow morning", Gte, noon, None),
                ],
            ),
            (
                "3 hours after tomorrow morning until 5pm",
                vec![
                    row("3 hours", Eq, None, None),
                    row("after tomorrow morning", Gte, noon, None),
                    row("until 5pm", Lt, None, tod("17:00")),
                ],
            ),
            (
                "3 hours from tomorrow morning to noon",
                vec![
                    row("3 hours", Eq, None, None),
                    row("from tomorrow morning", Gte, at("2026-07-15T08:00"), None),
                    row("noon", Range, tod("12:00"), tod("13:00")),
                ],
            ),
            one("no less than 3 hours after tomorrow morning", Gte, at("2026-07-15T11:00"), None),
            one("not less than 3 hours after tomorrow morning", Gte, at("2026-07-15T11:00"), None),
        ],
    );
    check(
        "nl",
        &[
            (
                "binnen 3 uur na morgenochtend",
                vec![
                    row("binnen 3 uur", Range, at("2026-07-14T00:00"), at("2026-07-14T03:00")),
                    row("na morgenochtend", Gte, noon, None),
                ],
            ),
            (
                "3 uur na morgenochtend tot 17:00",
                vec![
                    row("3 uur", Eq, None, None),
                    row("na morgenochtend", Gte, noon, None),
                    row("tot 17:00", Lt, None, tod("17:00")),
                ],
            ),
            one("niet minder dan 3 uur na morgenochtend", Gte, at("2026-07-15T11:00"), None),
        ],
    );
    check(
        "es",
        &[
            (
                "menos de 3 horas antes de esta noche",
                vec![
                    row("menos de 3 horas", Lt, None, None),
                    row("antes de esta noche", Lt, None, at("2026-07-14T20:00")),
                ],
            ),
            (
                "3 horas después de mañana por la mañana hasta las 5",
                vec![
                    row("3 horas", Eq, None, None),
                    row("después de mañana por la mañana", Gte, noon, None),
                    row("hasta las 5", Lt, None, tod("05:00")),
                ],
            ),
            one("no menos de 3 horas después de mañana por la mañana", Gte, at("2026-07-15T11:00"), None),
        ],
    );
}
