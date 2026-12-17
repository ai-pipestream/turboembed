//! More shapes where a move takes the whole phrase or none of it. `half
//! hour` after `a`, `an` or an amount is the tail of one length. A
//! Spanish unit with no amount before `y` ends a phrase of its own. A
//! head bounds a move only when the move goes the way its word says. A
//! calendar move from `now` lands on a day, as one from `today` does.
//! `til` reads as `till`. Spanish `menos de` before a refused fraction
//! joins the refused phrase, as `less than` does. A last part of a
//! joined length with no exact length keeps the whole phrase refused.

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

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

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
    let analyzer = analyzer(language);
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

/// One filter over the whole query and no free text.
fn one(query: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> (&str, Vec<Row>, &str) {
    (query, vec![(query.to_owned(), op, start, end)], "")
}

fn row(surface: &str, op: QueryComparisonOp, start: Option<i64>, end: Option<i64>) -> Row {
    (surface.to_owned(), op, start, end)
}

/// A length with no bound of its own.
fn length(surface: &str, op: QueryComparisonOp) -> Row {
    row(surface, op, None, None)
}

/// `half hour after today` in `fewer than a half hour after today` opens
/// inside the length `a half hour`, so it is not moved: the length keeps
/// its head and the point its bound. With no head, the whole length moves.
#[test]
fn a_half_hour_after_an_article_or_an_amount_is_one_length() {
    let after_today = row("after today", Gte, at("2026-07-15T00:00"), None);
    check(
        "en",
        &[
            (
                "fewer than one half hour after today",
                vec![length("fewer than one half hour", Lt), after_today.clone()],
                "",
            ),
            ("fewer than a half hour after today", vec![length("fewer than a half hour", Lt), after_today], ""),
            (
                "less than a half hour before tomorrow",
                vec![length("less than a half hour", Lt), row("before tomorrow", Lt, None, at("2026-07-15T00:00"))],
                "",
            ),
            (
                "within a half hour before today",
                vec![
                    row("within a half hour", Range, at("2026-07-14T00:00"), at("2026-07-14T00:30")),
                    row("before today", Lt, None, at("2026-07-14T00:00")),
                ],
                "",
            ),
            one("a half hour after today", Range, at("2026-07-14T00:30"), at("2026-07-14T01:30")),
            one("one half hour after today", Range, at("2026-07-14T00:30"), at("2026-07-14T01:30")),
        ],
    );
}

/// `y` joins the parts of one length only after an amount and a unit (`un
/// día y 3 horas`). A bare unit before it (`semana y`) ends a phrase of
/// its own, so the move after it still reads.
#[test]
fn a_spanish_unit_with_no_amount_ends_its_own_phrase() {
    check(
        "es",
        &[
            (
                "semana y 3 días después de hoy",
                vec![row("3 días después de hoy", Range, at("2026-07-17T00:00"), at("2026-07-18T00:00"))],
                "semana",
            ),
            one("un día y 3 horas después de hoy", Range, at("2026-07-15T03:00"), at("2026-07-15T04:00")),
        ],
    );
}

/// `1 hour after 2 hours ago` lands an hour back: the two moves cancel
/// into the other way, so `at least` would bound the wrong side. The head
/// stays on the length and the point keeps its bound. A move that goes
/// the way its word says is still bounded.
#[test]
fn a_head_bounds_a_move_only_the_way_its_word_goes() {
    let two_ago = row("after 2 hours ago", Gt, at("2026-07-13T22:00"), None);
    check(
        "en",
        &[
            ("at least 1 hour after 2 hours ago", vec![length("at least 1 hour", Gte), two_ago.clone()], ""),
            ("over 1 hour after 2 hours ago", vec![length("over 1 hour", Gt), two_ago], ""),
            (
                "at least 30 minutes after 45 minutes ago",
                vec![length("at least 30 minutes", Gte), row("after 45 minutes ago", Gt, at("2026-07-13T23:15"), None)],
                "",
            ),
            (
                "at least 1 hour before 2 hours from now",
                vec![length("at least 1 hour", Gte), row("before 2 hours from now", Lt, None, at("2026-07-14T02:00"))],
                "",
            ),
            one("at least 3 hours after 2 hours ago", Gte, at("2026-07-14T01:00"), None),
        ],
    );
}

/// A month, a week or a year after `now` is the day it lands on, as `1
/// month from now` and `1 month after today` are, not a month-wide span.
/// Hours still move from the instant.
#[test]
fn a_calendar_move_from_now_lands_on_a_day() {
    check(
        "en",
        &[
            one("1 month after now", Range, at("2026-08-14T00:00"), at("2026-08-15T00:00")),
            one("1 week before now", Range, at("2026-07-07T00:00"), at("2026-07-08T00:00")),
            one("1 year after now", Range, at("2027-07-14T00:00"), at("2027-07-15T00:00")),
            one("more than 1 month after now", Gte, at("2026-08-15T00:00"), None),
            one("3 hours after now", Range, at("2026-07-14T03:00"), at("2026-07-14T04:00")),
        ],
    );
    check("es", &[one("1 mes después de ahora", Range, at("2026-08-14T00:00"), at("2026-08-15T00:00"))]);
}

/// `til` is `till`: a clock before it starts a range, so a length before
/// that clock is not moved from it, and `5pm til 7pm` is one range.
#[test]
fn til_reads_as_till() {
    let en = analyzer("en");
    for query in
        ["3 hours after 5pm til 7pm", "at least 3 hours after 5pm til 7pm", "less than 3 hours after 5pm til 7pm"]
    {
        let (til, free) = rows(&en, query);
        let (till, _) = rows(&en, &query.replace(" til ", " till "));
        let till: Vec<Row> = till.into_iter().map(|(s, op, a, b)| (s.replace(" till ", " til "), op, a, b)).collect();
        assert_eq!((&til, free.as_str()), (&till, ""), "{query}");
        assert_eq!(til[0].2, None, "{query}: the length is not moved");
    }
    check(
        "en",
        &[
            one("5pm til 7pm", Range, tod("17:00"), tod("19:00")),
            one("from 5pm til 7pm", Range, tod("17:00"), tod("19:00")),
            (
                "3 hours after 5pm til 7pm",
                vec![length("3 hours", Eq), row("after 5pm til 7pm", Gte, tod("19:00"), None)],
                "",
            ),
        ],
    );
}

/// Spanish `menos de` before a fraction refused from a day already moved
/// joins the refused phrase, as `less than` and `menos de ... antes de
/// hoy` do, so no bound is kept without its point.
#[test]
fn a_spanish_link_joins_a_refused_fraction() {
    check(
        "es",
        &[
            ("menos de medio día antes de hace 2 días", vec![], "menos medio día hace 2 días"),
            ("menos de medio día antes de hoy", vec![], "menos medio día hoy"),
        ],
    );
}

/// The last part of a joined length with no exact length (a fraction of
/// a month or a year) still tries its move, which no rule reads, so the
/// whole phrase stays free text as it does alone and a clock after the
/// day reads on its own. A whole last part is still only a tail.
#[test]
fn a_last_part_with_no_exact_length_keeps_the_phrase_refused() {
    let three = || vec![row("3pm", Range, tod("15:00"), tod("16:00"))];
    check(
        "en",
        &[
            ("1 month and 1.5 years after today 3pm", three(), "1 month 1.5 years today"),
            ("1.5 years after today 3pm", three(), "1.5 years today"),
            ("1 month and 1.5 years before today", vec![], "1 month 1.5 years today"),
        ],
    );
    check(
        "es",
        &[
            ("1 mes y 1,5 años después de hoy 3pm", three(), "1 mes 1,5 años después hoy"),
            ("1 mes y 1,5 años antes de hoy", vec![], "1 mes 1,5 años hoy"),
        ],
    );
    check(
        "en",
        &[(
            "1 month and 2 years after today",
            vec![length("1 month", Eq), length("2 years", Eq), row("after today", Gte, at("2026-07-15T00:00"), None)],
            "",
        )],
    );
}
