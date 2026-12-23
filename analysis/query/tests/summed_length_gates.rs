//! Where a comparison head licenses no same-unit sum (issue #4544): a
//! sum stands only where the head is read with it. A head on the line
//! above, a hyphened head, the `min` of a length before the sum and a
//! sign that compares nothing are read with no length, so the parts
//! stay the two lengths they are without the head. `longer than` and
//! `shorter than` compare a length and never a moved day, so they move
//! no day by the sum either. Each refused row reads as it does on main;
//! the rows beside them pin the heads that keep the sum.

use turbo_query::{
    Date, DateTime, OnePassQueryAnalyzer, QueryAnalysisProfile, QueryComparisonOp, StructuredFilterPayload,
};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

/// Surface, comparison, bounds and duration of each temporal filter.
type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>, Option<i64>);

fn rows(language: &str, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer(language).analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds, t.duration_ms)
        })
        .collect();
    (rows, plan.free_text)
}

fn check(language: &str, want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        let got = rows(language, query);
        let want = (want_rows.clone(), free.to_string());
        if got != want {
            failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const HOUR_MS: i64 = 3_600_000;
const DAY_MS: i64 = 24 * HOUR_MS;

fn length(surface: &str, op: QueryComparisonOp, ms: i64) -> Row {
    (surface.to_owned(), op, None, None, Some(ms))
}

/// The two lengths a refused sum leaves, in days.
fn apart(first: &str, second: &str) -> Vec<Row> {
    vec![length(first, QueryComparisonOp::Eq, 2 * DAY_MS), length(second, QueryComparisonOp::Eq, 3 * DAY_MS)]
}

/// One day, from `start`.
fn day(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)), Some(DAY_MS))
}

/// A head on the line above the lengths is read with neither, in any of
/// the three languages, whether the break follows the head or splits
/// it. Only a negated head is read across the break, and keeps its sum.
#[test]
fn a_head_on_another_line_sums_nothing() {
    use QueryComparisonOp::Lte;
    check(
        "en",
        &[
            ("less than\n2 days and 3 days", apart("2 days", "3 days"), "less than"),
            ("at least\n2 days and 3 days", apart("2 days", "3 days"), "at least"),
            ("at\nleast 2 days and 3 days", apart("2 days", "3 days"), "at least"),
            ("longer than\n2 days and 3 days", apart("2 days", "3 days"), "longer than"),
            ("under\n2 days and 3 days", apart("2 days", "3 days"), "under"),
            ("no more than\n2 days and 3 days", vec![length("no more than\n2 days and 3 days", Lte, 5 * DAY_MS)], ""),
        ],
    );
    check("es", &[("menos de\n2 días y 3 días", apart("2 días", "3 días"), "menos de")]);
    check("nl", &[("meer dan\n2 dagen en 3 dagen", apart("2 dagen", "3 dagen"), "meer dan")]);
}

/// A head written with a hyphen is read with no length, so it licenses
/// none. The negated heads are read with their hyphens and keep the sum.
#[test]
fn a_hyphened_head_sums_nothing_unless_negated() {
    use QueryComparisonOp::{Gte, Lte};
    check(
        "en",
        &[
            ("less-than 2 days and 3 days", apart("2 days", "3 days"), "less than"),
            ("at-least 2 days and 3 days", apart("2 days", "3 days"), "at least"),
            ("longer-than 2 days and 3 days", apart("2 days", "3 days"), "longer than"),
            ("less - than 2 days and 3 days", apart("2 days", "3 days"), "less"),
            ("no-more-than 2 days and 3 days", vec![length("no-more-than 2 days and 3 days", Lte, 5 * DAY_MS)], ""),
            ("not-less than 2 days and 3 days", vec![length("not-less than 2 days and 3 days", Gte, 5 * DAY_MS)], ""),
        ],
    );
    check("es", &[("menos-de 2 días y 3 días", apart("2 días", "3 días"), "menos de")]);
    check("nl", &[("meer-dan 2 dagen en 3 dagen", apart("2 dagen", "3 dagen"), "meer dan")]);
}

/// `min` is the minute of the amount before it, so it heads no sum: the
/// lengths after `10 min` stay apart and no day moves by their sum.
/// Alone it keeps the first length, as on main. `minimum` names no
/// unit and scopes over the sum.
#[test]
fn the_minute_before_a_sum_is_no_head() {
    use QueryComparisonOp::{Eq, Gte};
    let hours = vec![length("2 hours", Eq, 2 * HOUR_MS), length("3 hours", Eq, 3 * HOUR_MS)];
    let after = |first: Row| [vec![first], hours.clone()].concat();
    check(
        "en",
        &[
            ("10 min 2 hours and 3 hours", after(length("10 min", Eq, 600_000)), ""),
            ("ten min 2 hours and 3 hours", after(length("ten min", Eq, 600_000)), ""),
            ("half a min 2 hours and 3 hours", after(length("half a min", Eq, 30_000)), ""),
            (
                "2 min 2 min and 3 min",
                vec![length("2 min", Eq, 120_000), length("2 min", Eq, 120_000), length("3 min", Eq, 180_000)],
                "",
            ),
            (
                "5 min 2 days and 3 days ago",
                vec![
                    length("5 min", Eq, 300_000),
                    length("2 days", Eq, 2 * DAY_MS),
                    day("3 days ago", "2026-07-11T00:00", "2026-07-12T00:00"),
                ],
                "",
            ),
            (
                "min 2 days and 3 days",
                vec![length("min 2 days", Gte, 2 * DAY_MS), length("3 days", Eq, 3 * DAY_MS)],
                "",
            ),
            ("minimum 2 days and 3 days", vec![length("minimum 2 days and 3 days", Gte, 5 * DAY_MS)], ""),
        ],
    );
}

/// A sign licenses the sum only where it compares: not the `>` of a
/// quoted line or of a markup tag, not an arrow, a shift, a bare `=`
/// or the `<` of a bracketed field.
#[test]
fn a_sign_that_compares_nothing_sums_nothing() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte};
    check(
        "nl",
        &[
            ("tekst\n> 2 dagen en 3 dagen", apart("2 dagen", "3 dagen"), "tekst"),
            ("<td>2 dagen en 3 dagen</td>", apart("2 dagen", "3 dagen"), "td td"),
            ("x -> 2 dagen en 3 dagen", apart("2 dagen", "3 dagen"), "x"),
            ("a = 2 dagen en 3 dagen", apart("2 dagen", "3 dagen"), "a"),
            ("verblijf > 2 dagen en 3 dagen", vec![length("> 2 dagen en 3 dagen", Gt, 5 * DAY_MS)], "verblijf"),
        ],
    );
    check(
        "en",
        &[
            ("a=2 days and 3 days", apart("2 days", "3 days"), ""),
            ("a >> 2 days and 3 days", apart("2 days", "3 days"), ""),
            ("<2 days and 3 days>", vec![length("<2 days", Lt, 2 * DAY_MS), length("3 days", Eq, 3 * DAY_MS)], ""),
            ("> 2 days and 3 days", vec![length("> 2 days and 3 days", Gt, 5 * DAY_MS)], ""),
            ("a>=2 days and 3 days", vec![length(">=2 days and 3 days", Gte, 5 * DAY_MS)], ""),
            ("\u{2a7d} 2 days and 3 days", vec![length("\u{2a7d} 2 days and 3 days", Lte, 5 * DAY_MS)], ""),
        ],
    );
}

/// `longer than` and `shorter than` compare a length, never a moved
/// day: `longer than 5 days ago` leaves the head unread. So no day
/// moves by the sum under them. Where the last part moves alone the
/// parts stay apart, as on main; elsewhere the head compares the
/// summed length and the bound after it reads on its own. `more than`
/// states the comparison on the moved day and keeps the sum.
#[test]
fn longer_and_shorter_than_move_no_day_by_the_sum() {
    use QueryComparisonOp::{Gt, Gte, Lt, Lte};
    let bound = |surface: &str, op, start: Option<&str>, end: Option<&str>| -> Row {
        (surface.to_owned(), op, start.map(local), end.map(local), None)
    };
    check(
        "en",
        &[
            (
                "longer than 2 days and 3 days ago",
                vec![
                    length("longer than 2 days", Gt, 2 * DAY_MS),
                    day("3 days ago", "2026-07-11T00:00", "2026-07-12T00:00"),
                ],
                "",
            ),
            (
                "shorter than 2 days and 3 days from now",
                vec![
                    length("shorter than 2 days", Lt, 2 * DAY_MS),
                    day("3 days from now", "2026-07-17T00:00", "2026-07-18T00:00"),
                ],
                "",
            ),
            (
                "no longer than 2 days and 3 days later",
                vec![
                    length("no longer than 2 days", Lte, 2 * DAY_MS),
                    day("3 days later", "2026-07-17T00:00", "2026-07-18T00:00"),
                ],
                "",
            ),
            (
                "longer than 2 days and 3 days before christmas",
                vec![
                    length("longer than 2 days and 3 days", Gt, 5 * DAY_MS),
                    bound("before christmas", Lt, None, Some("2026-12-25T00:00")),
                ],
                "",
            ),
            (
                "shorter than 2 days and 3 days after friday",
                vec![
                    length("shorter than 2 days and 3 days", Lt, 5 * DAY_MS),
                    bound("after friday", Gte, Some("2026-07-18T00:00"), None),
                ],
                "",
            ),
            (
                "longer than 2 days and 3 days starting tomorrow morning",
                vec![
                    length("longer than 2 days and 3 days", Gt, 5 * DAY_MS),
                    bound("starting tomorrow morning", Gte, Some("2026-07-15T08:00"), None),
                ],
                "",
            ),
            (
                "more than 2 days and 3 days ago",
                vec![bound("more than 2 days and 3 days ago", Lt, None, Some("2026-07-09T00:00"))],
                "",
            ),
        ],
    );
}

/// Round 3: a negated head split after its negation by one line break
/// or a spaced hyphen is read by the query with no negation, so it
/// licenses no sum: the parts stay the two lengths they are on main,
/// compared only as the unnegated remainder compares the first. A
/// negation joined as the query joins it (a space, a glued hyphen)
/// keeps its sum, as the pinned rows above do.
#[test]
fn a_negated_head_split_after_its_negation_sums_nothing() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte};
    check(
        "en",
        &[
            (
                "no\nmore than 2 days and 3 days",
                vec![length("more than 2 days", Gt, 2 * DAY_MS), length("3 days", Eq, 3 * DAY_MS)],
                "no",
            ),
            (
                "not\nless than 2 days and 3 days",
                vec![length("less than 2 days", Lt, 2 * DAY_MS), length("3 days", Eq, 3 * DAY_MS)],
                "not",
            ),
            ("no - less 2 days and 3 days", apart("2 days", "3 days"), "no less"),
            (
                "no - more than 2 days and 3 days",
                vec![length("more than 2 days", Gt, 2 * DAY_MS), length("3 days", Eq, 3 * DAY_MS)],
                "no",
            ),
            // Controls: the negation joins its cue, so the sum stays.
            ("no less 2 days and 3 days", vec![length("no less 2 days and 3 days", Gte, 5 * DAY_MS)], ""),
            ("no more\nthan 2 days and 3 days", vec![length("no more\nthan 2 days and 3 days", Lte, 5 * DAY_MS)], ""),
        ],
    );
    for (query, want, free) in [
        ("no\nmore than 2 days and 3 days", vec!["more than 2 days", "3 days"], "no"),
        ("no - less 2 days and 3 days", vec!["2 days", "3 days"], "no less"),
    ] {
        let profile = QueryAnalysisProfile::builder()
            .with_default_language("en")
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        assert_eq!((surfaces, result.free_text.as_str()), (want, free), "{query:?} profile");
    }
}

/// Round 3: the other Spanish move cues before an event (`antes de`,
/// `a partir de`) take the last part on their own as `después de`
/// does, in the planner too, where the cue cut would otherwise hide
/// the cue from the grammar window that holds the pair. A bare
/// clock anchors no length stated in days. Each row reads as on
/// main; the day-anchored summed moves stay in `summed_length_heads`.
#[test]
fn spanish_move_cues_before_an_event_stay_apart_in_the_planner() {
    use QueryComparisonOp::{Eq, Gt};
    let month_ms = 30 * DAY_MS;
    check(
        "es",
        &[
            (
                "más de 2 días y 3 días antes de la fiesta",
                vec![length("más de 2 días", Gt, 2 * DAY_MS), length("3 días", Eq, 3 * DAY_MS)],
                "fiesta",
            ),
            (
                "más de 2 días y 3 días a partir de la fiesta",
                vec![length("más de 2 días", Gt, 2 * DAY_MS), length("3 días", Eq, 3 * DAY_MS)],
                "partir fiesta",
            ),
            (
                "más de 1 día y 3 días después del parto",
                vec![length("más de 1 día", Gt, DAY_MS), length("3 días", Eq, 3 * DAY_MS)],
                "después parto",
            ),
            (
                "más de 2 meses y 3 meses después del parto",
                vec![length("más de 2 meses", Gt, 2 * month_ms), length("3 meses", Eq, 3 * month_ms)],
                "después parto",
            ),
            (
                "más de 2 días y 3 días después de las 3",
                vec![
                    length("más de 2 días", Gt, 2 * DAY_MS),
                    length("3 días", Eq, 3 * DAY_MS),
                    ("después de las 3".to_owned(), Gt, Some(10_800), None, None),
                ],
                "",
            ),
        ],
    );
}
