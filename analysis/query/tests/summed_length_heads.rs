//! Which heads license a same-unit summed length (issue #4544): only
//! a closed comparison head of the grammar's own language, joined to
//! the sum. `rather than`, `other than` and `better than` state no
//! comparison, so the parts stay the two Eq lengths they read on the
//! merge base; the closed English `than` heads (`more`, `less`,
//! `fewer`, `greater`, `longer`, `shorter`) scope over the sum as over
//! the single 5-day length. Dutch `langer dan` and `korter dan` sum
//! only through the same gates as every other head: a paragraph break
//! between the head and the parts, a different unit word (`dagen`
//! against `nachten`), or a profile of another language leaves the
//! parts two lengths.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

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

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> (Vec<Row>, String) {
    let plan = analyzer.analyze(query).unwrap();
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

fn check(languages: &[&str], want: &[(&str, Vec<Row>, &str)]) {
    let mut failures = Vec::new();
    for (query, want_rows, free) in want {
        for language in languages {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), free.to_string());
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

const DAY_MS: i64 = 86_400_000;

fn length(surface: &str, op: QueryComparisonOp, days: i64) -> Row {
    (surface.to_owned(), op, None, None, Some(days * DAY_MS))
}

fn span(surface: &str, op: QueryComparisonOp, start: &str, end: Option<&str>, days: Option<i64>) -> Row {
    (surface.to_owned(), op, Some(local(start)), end.map(local), days.map(|d| d * DAY_MS))
}

/// Only the closed English `than` heads scope over the sum: `fewer`,
/// `greater`, `longer` and `shorter` join the pinned `more` and `less`.
#[test]
fn closed_than_heads_scope_over_the_summed_length() {
    use QueryComparisonOp::{Gt, Lt};
    check(
        &["en"],
        &[
            ("fewer than 2 days and 3 days", vec![length("fewer than 2 days and 3 days", Lt, 5)], ""),
            ("greater than 2 days and 3 days", vec![length("greater than 2 days and 3 days", Gt, 5)], ""),
            ("longer than 2 days and 3 days", vec![length("longer than 2 days and 3 days", Gt, 5)], ""),
            ("shorter than 2 days and 3 days", vec![length("shorter than 2 days and 3 days", Lt, 5)], ""),
        ],
    );
}

/// `rather than`, `other than` and `better than` state no comparison,
/// so they license no sum: the parts stay the two Eq lengths they read
/// on the merge base, with the head word free.
#[test]
fn rather_other_better_than_stay_two_lengths() {
    use QueryComparisonOp::Eq;
    check(
        &["en"],
        &[
            ("rather than 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "rather"),
            ("other than 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], ""),
            ("better than 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "better"),
            (
                "flights rather than 2 hours and 3 hours",
                vec![
                    ("2 hours".to_owned(), Eq, None, None, Some(2 * 3_600_000)),
                    ("3 hours".to_owned(), Eq, None, None, Some(3 * 3_600_000)),
                ],
                "flights rather",
            ),
        ],
    );
}

/// Dutch `langer dan` and `korter dan` scope over the sum only through
/// the same gates as every other head.
#[test]
fn dutch_longer_shorter_respect_the_scoped_head_gates() {
    use QueryComparisonOp::{Eq, Gt, Lt};
    check(
        &["nl"],
        &[
            (
                "langer dan\n\n2 dagen en 3 dagen",
                vec![length("2 dagen", Eq, 2), length("3 dagen", Eq, 3)],
                "langer dan",
            ),
            (
                "korter dan\n\n2 dagen en 3 dagen",
                vec![length("2 dagen", Eq, 2), length("3 dagen", Eq, 3)],
                "korter dan",
            ),
            (
                "langer dan 2 dagen en 3 nachten",
                vec![length("langer dan 2 dagen", Gt, 2), length("3 nachten", Eq, 3)],
                "",
            ),
            (
                "korter dan 2 dagen en 3 nachten",
                vec![length("korter dan 2 dagen", Lt, 2), length("3 nachten", Eq, 3)],
                "",
            ),
        ],
    );
    check(
        &["en"],
        &[
            ("langer dan 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "langer dan"),
            ("korter dan 2 days and 3 days", vec![length("2 days", Eq, 2), length("3 days", Eq, 3)], "korter dan"),
        ],
    );
}

/// A headed sum under `within` still binds only the first part.
#[test]
fn neighboring_controls_stay_as_pinned() {
    use QueryComparisonOp::{Eq, Range};
    check(
        &["en"],
        &[(
            "within 2 days and 3 days",
            vec![
                span("within 2 days", Range, "2026-07-14T00:00", Some("2026-07-16T00:00"), Some(2)),
                length("3 days", Eq, 3),
            ],
            "",
        )],
    );
}

/// Only a joining word (`and`, `y`, `en`) adds the parts up: lengths
/// separated by a comma alone or a space alone are a list, or a length
/// and a second mention, and keep the separate readings main gives
/// them. The earlier pin of `under 2 hours, 3 hours, 4 hours` as one
/// 9-hour sum stated the wrong reading; main reads it as three
/// lengths, and its joined twin below still sums.
#[test]
fn a_comma_or_space_alone_lists_lengths() {
    use QueryComparisonOp::{Eq, Gt, Lt};
    let hours =
        |surface: &str, op: QueryComparisonOp, n: i64| (surface.to_owned(), op, None, None, Some(n * 3_600_000));
    let minutes = |surface: &str, op: QueryComparisonOp, n: i64| (surface.to_owned(), op, None, None, Some(n * 60_000));
    check(
        &["en"],
        &[
            (
                "trips over 7 days, 10 days, 14 days",
                vec![length("over 7 days", Gt, 7), length("10 days", Eq, 10), length("14 days", Eq, 14)],
                "trips",
            ),
            (
                "recipes under 30 minutes, 10 minutes prep",
                vec![minutes("under 30 minutes", Lt, 30), minutes("10 minutes", Eq, 10)],
                "recipes prep",
            ),
            (
                "flights under 5 hours 2 hours layover",
                vec![hours("under 5 hours", Lt, 5), hours("2 hours", Eq, 2)],
                "flights layover",
            ),
            (
                "under 5 days, 3 days ago",
                vec![
                    length("under 5 days", Lt, 5),
                    span("3 days ago", QueryComparisonOp::Range, "2026-07-11T00:00", Some("2026-07-12T00:00"), Some(1)),
                ],
                "",
            ),
            (
                "more than 2 weeks, 1 week ago",
                vec![
                    length("more than 2 weeks", Gt, 14),
                    span("1 week ago", QueryComparisonOp::Range, "2026-07-06T00:00", Some("2026-07-13T00:00"), Some(7)),
                ],
                "",
            ),
            (
                "under 2 hours, 3 hours, 4 hours",
                vec![hours("under 2 hours", Lt, 2), hours("3 hours", Eq, 3), hours("4 hours", Eq, 4)],
                "",
            ),
            (
                "less than 2 days, 3 days and 4 days",
                vec![length("less than 2 days", Lt, 2), length("3 days", Eq, 3), length("4 days", Eq, 4)],
                "",
            ),
            // Controls: the joined sums keep summing in all three languages.
            ("less than 2 days and 3 days", vec![length("less than 2 days and 3 days", Lt, 5)], ""),
        ],
    );
    check(
        &["es"],
        &[
            (
                "más de 2 días, 3 días después de hoy",
                vec![
                    length("más de 2 días", Gt, 2),
                    span(
                        "3 días después de hoy",
                        QueryComparisonOp::Range,
                        "2026-07-17T00:00",
                        Some("2026-07-18T00:00"),
                        Some(1),
                    ),
                ],
                "",
            ),
            ("menos de 2 días y 3 días", vec![length("menos de 2 días y 3 días", Lt, 5)], ""),
        ],
    );
    check(
        &["nl"],
        &[
            (
                "langer dan 2 dagen, 3 dagen geleden",
                vec![
                    length("langer dan 2 dagen", Gt, 2),
                    span(
                        "3 dagen geleden",
                        QueryComparisonOp::Range,
                        "2026-07-11T00:00",
                        Some("2026-07-12T00:00"),
                        Some(1),
                    ),
                ],
                "",
            ),
            ("minder dan 2 dagen en 3 dagen", vec![length("minder dan 2 dagen en 3 dagen", Lt, 5)], ""),
            ("langer dan 2 dagen en 3 dagen", vec![length("langer dan 2 dagen en 3 dagen", Gt, 5)], ""),
        ],
    );
}

/// The words after the sum can take its last part on their own:
/// `or less` and `or more` bound that part, and `later` (Spanish
/// `después`) moves it to the next event. Then nothing is summed
/// and both mentions read as on main. `or more than` belongs to
/// the next length, so the sum before it stays.
#[test]
fn a_last_part_taken_by_what_follows_is_not_summed() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte, Range};
    let minutes = |surface: &str, op: QueryComparisonOp, n: i64| (surface.to_owned(), op, None, None, Some(n * 60_000));
    let years = |surface: &str, op: QueryComparisonOp, ms: i64| (surface.to_owned(), op, None, None, Some(ms));
    check(
        &["en"],
        &[
            (
                "videos over 5 minutes and 10 minutes or less",
                vec![minutes("over 5 minutes", Gt, 5), minutes("10 minutes or less", Lte, 10)],
                "videos",
            ),
            (
                "at least 2 years and 5 years or less",
                vec![years("at least 2 years", Gte, 63_072_000_000), years("5 years or less", Lte, 157_680_000_000)],
                "",
            ),
            (
                "less than 5 days and 2 days or more",
                vec![length("less than 5 days", Lt, 5), length("2 days or more", Gte, 2)],
                "",
            ),
            (
                "we waited for over 2 hours and 3 hours later the train came",
                vec![
                    ("over 2 hours".to_owned(), Gt, None, None, Some(7_200_000)),
                    (
                        "3 hours later".to_owned(),
                        Range,
                        Some(local("2026-07-14T03:00")),
                        Some(local("2026-07-14T04:00")),
                        Some(3_600_000),
                    ),
                ],
                "waited train came",
            ),
            (
                "he stayed more than 2 weeks and 1 week later he was gone",
                vec![
                    length("more than 2 weeks", Gt, 14),
                    span("1 week later", Range, "2026-07-21T00:00", Some("2026-07-22T00:00"), Some(1)),
                ],
                "stayed gone",
            ),
            (
                "the job took less than 2 days and 3 days later it failed",
                vec![
                    length("less than 2 days", Lt, 2),
                    span("3 days later", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "job took failed",
            ),
            (
                "more than 2 weeks and 1 week earlier",
                vec![length("more than 2 weeks", Gt, 14), length("1 week", Eq, 7)],
                "earlier",
            ),
            // Controls: the shipped gate and the plain sum stay.
            (
                "no longer than 2 days and 3 days later",
                vec![
                    length("no longer than 2 days", Lte, 2),
                    span("3 days later", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "",
            ),
            ("less than 2 days and 3 days", vec![length("less than 2 days and 3 days", Lt, 5)], ""),
            (
                "less than 2 days and 3 days or more than 5 days",
                vec![length("less than 2 days and 3 days", Lt, 5), length("more than 5 days", Gt, 5)],
                "",
            ),
        ],
    );
    check(
        &["es"],
        &[
            (
                "más de 3 días y 5 días o menos",
                vec![length("más de 3 días", Gt, 3), length("5 días o menos", Lte, 5)],
                "",
            ),
            (
                "se quedó más de 2 días y 3 días después se fue",
                vec![
                    length("más de 2 días", Gt, 2),
                    span("3 días después", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "quedó",
            ),
            (
                "más de 2 horas y 3 horas más tarde",
                vec![minutes("más de 2 horas", Gt, 120), minutes("3 horas", Eq, 180)],
                "tarde",
            ),
            (
                "menos de 2 días y 3 días o más",
                vec![length("menos de 2 días", Lt, 2), length("3 días o más", Gte, 3)],
                "",
            ),
        ],
    );
    check(
        &["nl"],
        &[
            (
                "meer dan 2 dagen en 3 dagen later",
                vec![
                    length("meer dan 2 dagen", Gt, 2),
                    span("3 dagen later", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "",
            ),
            (
                "langer dan 2 dagen en 3 dagen later",
                vec![
                    length("langer dan 2 dagen", Gt, 2),
                    span("3 dagen later", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "",
            ),
            (
                "meer dan 2 dagen en 3 dagen of minder",
                vec![length("meer dan 2 dagen", Gt, 2), length("3 dagen", Eq, 3)],
                "minder",
            ),
        ],
    );
    // The profile names the first length with a head the grammar reads
    // (`at least`), and without a one-word head (`over`) or an `or less`
    // tail; the surfaces and free text agree.
    for (language, query, want, free) in [
        ("en", "videos over 5 minutes and 10 minutes or less", vec!["5 minutes", "10 minutes"], "videos less"),
        ("en", "at least 2 years and 5 years or less", vec!["at least 2 years", "5 years"], "less"),
        ("en", "less than 5 days and 2 days or more", vec!["less than 5 days", "2 days"], ""),
        ("es", "más de 3 días y 5 días o menos", vec!["más de 3 días", "5 días"], "menos"),
        (
            "en",
            "we waited for over 2 hours and 3 hours later the train came",
            vec!["2 hours", "3 hours later"],
            "waited train came",
        ),
        (
            "en",
            "he stayed more than 2 weeks and 1 week later he was gone",
            vec!["more than 2 weeks", "1 week later"],
            "stayed gone",
        ),
        (
            "en",
            "the job took less than 2 days and 3 days later it failed",
            vec!["less than 2 days", "3 days later"],
            "job took failed",
        ),
        ("es", "se quedó más de 2 días y 3 días después se fue", vec!["más de 2 días", "3 días después"], "quedó"),
        ("en", "more than 2 weeks and 1 week earlier", vec!["more than 2 weeks", "1 week"], "earlier"),
        ("es", "más de 2 horas y 3 horas más tarde", vec!["más de 2 horas", "3 horas"], "tarde"),
        ("nl", "meer dan 2 dagen en 3 dagen later", vec!["meer dan 2 dagen", "3 dagen later"], ""),
    ] {
        let profile = turbo_query::QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        assert_eq!((surfaces, result.free_text.as_str()), (want, free), "{language} {query:?} profile");
    }
}

/// Round 3: `después de` or `después del` plus an event takes the last
/// part on its own, as bare `después` does: only where a day or a clock
/// really starts after `de`, `del` or their article does the summed
/// length move from it. Dutch `in de toekomst` takes its length as
/// `later` does. The refused rows read as on main; the day and clock
/// controls keep the summed move.
#[test]
fn an_event_after_despues_de_stays_apart() {
    use QueryComparisonOp::{Eq, Gt, Gte, Range};
    let hours = |surface: &str, op: QueryComparisonOp, ms: i64| (surface.to_owned(), op, None, None, Some(ms));
    check(
        &["es"],
        &[
            (
                "duró más de 2 horas y 3 horas después de la cirugía",
                vec![
                    hours("más de 2 horas", Gt, 7_200_000),
                    (
                        "3 horas después".to_owned(),
                        Range,
                        Some(local("2026-07-14T03:00")),
                        Some(local("2026-07-14T04:00")),
                        Some(3_600_000),
                    ),
                ],
                "duró cirugía",
            ),
            (
                "duró más de 2 días y 3 días después del parto",
                vec![length("más de 2 días", Gt, 2), length("3 días", Eq, 3)],
                "duró después parto",
            ),
            (
                "más de 2 días y 3 días después de la fiesta",
                vec![length("más de 2 días", Gt, 2), length("3 días", Eq, 3)],
                "después fiesta",
            ),
            // Controls: a day really starts after `de` or `del`, so the
            // summed length still moves from it.
            (
                "menos de 2 días y 3 días después de hoy",
                vec![span(
                    "menos de 2 días y 3 días después de hoy",
                    Range,
                    "2026-07-15T00:00",
                    Some("2026-07-19T00:00"),
                    Some(4),
                )],
                "",
            ),
            (
                "más de 2 días y 3 días después del lunes",
                vec![(
                    "más de 2 días y 3 días después del lunes".to_owned(),
                    Gte,
                    Some(local("2026-07-26T00:00")),
                    None,
                    None,
                )],
                "",
            ),
        ],
    );
    for (query, want, free) in [
        (
            "duró más de 2 horas y 3 horas después de la cirugía",
            vec!["más de 2 horas", "3 horas después"],
            "duró cirugía",
        ),
        ("duró más de 2 días y 3 días después del parto", vec!["más de 2 días", "3 días"], "duró después parto"),
    ] {
        let profile = turbo_query::QueryAnalysisProfile::builder()
            .with_default_language("es")
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        assert_eq!((surfaces, result.free_text.as_str()), (want, free), "{query:?} profile");
    }
}

/// Round 3: Dutch `in de toekomst` takes its length as `later` does,
/// so the comparison keeps the first length alone, as on main.
#[test]
fn in_de_toekomst_stays_apart() {
    use QueryComparisonOp::{Gt, Range};
    let hours = |surface: &str, op: QueryComparisonOp, ms: i64| (surface.to_owned(), op, None, None, Some(ms));
    check(
        &["nl"],
        &[
            (
                "meer dan 2 uur en 3 uur in de toekomst",
                vec![
                    hours("meer dan 2 uur", Gt, 7_200_000),
                    (
                        "3 uur in de toekomst".to_owned(),
                        Range,
                        Some(local("2026-07-14T00:00")),
                        Some(local("2026-07-14T03:00")),
                        Some(10_800_000),
                    ),
                ],
                "",
            ),
            (
                "meer dan 2 dagen en 3 dagen in de toekomst",
                vec![
                    length("meer dan 2 dagen", Gt, 2),
                    span("3 dagen in de toekomst", Range, "2026-07-15T00:00", Some("2026-07-18T00:00"), Some(3)),
                ],
                "",
            ),
            // Control: the plain joined sum stays.
            ("meer dan 2 uur en 3 uur", vec![hours("meer dan 2 uur en 3 uur", Gt, 18_000_000)], ""),
        ],
    );
    for (language, query, want, free) in [
        ("nl", "meer dan 2 uur en 3 uur in de toekomst", vec!["meer dan 2 uur", "3 uur in de toekomst"], ""),
        ("nl", "meer dan 2 dagen en 3 dagen in de toekomst", vec!["meer dan 2 dagen", "3 dagen in de toekomst"], ""),
    ] {
        let profile = turbo_query::QueryAnalysisProfile::builder()
            .with_default_language(language)
            .with_reference_date(Date::new(2026, 7, 14).unwrap())
            .build()
            .unwrap();
        let result = profile.analyze(query).unwrap();
        let surfaces: Vec<&str> = result.temporal_filters().map(|(f, _)| f.surface.as_str()).collect();
        assert_eq!((surfaces, result.free_text.as_str()), (want, free), "{language} {query:?} profile");
    }
}
