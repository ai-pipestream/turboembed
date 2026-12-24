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
//! parts two lengths. The round-3 event tails (`después de` plus an
//! event, Dutch `in de toekomst`) live in summed_length_event_tails.rs.
//! The words a bound or a move leaves unread (issue #4860) are pinned
//! beside `a_last_part_taken_by_what_follows_is_not_summed` below.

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
///
/// Issue #4860: the words a bound or a move leaves unread take the
/// last part the same way, so a headed sum never swallows it:
/// `max`, `maximum`, `at most`, `or under`, Spanish `como máximo`
/// and `o menos de` with no length after `de` bound it (`hotel at
/// least 3 nights and 7 nights max` is at least 3 and at most 7
/// nights); Spanish `más tarde` and Dutch `daarna` move it from
/// now; `old` and `, respectively` name it on their own. The same
/// words bound one length too, and the shipped gates (`after that`,
/// `or less than`) and the plain sums stay as they were.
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
            // Issue #4860: the last part is bounded, moved or named by
            // the words that follow it, so no sum swallows it. Each row
            // reads as on main beside the new single-length bound.
            (
                "hotel at least 3 nights and 7 nights max",
                vec![length("at least 3 nights", Gte, 3), length("7 nights max", Lte, 7)],
                "hotel",
            ),
            (
                "at least 2 years and 5 years at most",
                vec![years("at least 2 years", Gte, 63_072_000_000), years("5 years at most", Lte, 157_680_000_000)],
                "",
            ),
            (
                "over 5 minutes and 10 minutes or under",
                vec![minutes("over 5 minutes", Gt, 5), minutes("10 minutes or under", Lte, 10)],
                "",
            ),
            (
                "kids over 5 years and 10 years old",
                vec![
                    years("over 5 years", Gt, 157_680_000_000),
                    ("10 years old (not temporal)".to_owned(), Eq, None, None, None),
                ],
                "kids",
            ),
            (
                "more than 2 years and 5 years, respectively",
                vec![years("more than 2 years", Gt, 63_072_000_000), years("5 years", Eq, 157_680_000_000)],
                "respectively",
            ),
            (
                "he stayed more than 2 days and 3 days after that he left",
                vec![length("more than 2 days", Gt, 2), length("3 days", Eq, 3)],
                "stayed left",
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
            // Issue #4860 rows and their single-length twins.
            (
                "al menos 3 días y 7 días como máximo",
                vec![length("al menos 3 días", Gte, 3), length("7 días como máximo", Lte, 7)],
                "",
            ),
            (
                "más de 2 años y 5 años o menos de experiencia",
                vec![years("más de 2 años", Gt, 63_072_000_000), years("5 años o menos", Lte, 157_680_000_000)],
                "experiencia",
            ),
            (
                "se quedó más de 2 días y 3 días más tarde se fue",
                vec![
                    length("más de 2 días", Gt, 2),
                    span("3 días más tarde", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "quedó",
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
            (
                "langer dan 2 dagen en 3 dagen daarna vertrok hij",
                vec![
                    length("langer dan 2 dagen", Gt, 2),
                    span("3 dagen daarna", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1)),
                ],
                "vertrok",
            ),
        ],
    );
    // The bounds after one length read the same way, and the moves
    // move one length; a plain length keeps main's reading.
    check(
        &["en"],
        &[
            ("7 days max", vec![length("7 days max", Lte, 7)], ""),
            ("7 days maximum", vec![length("7 days maximum", Lte, 7)], ""),
            ("10 minutes or under", vec![minutes("10 minutes or under", Lte, 10)], ""),
            ("5 years at most", vec![years("5 years at most", Lte, 157_680_000_000)], ""),
            ("3 days after that", vec![length("3 days", Eq, 3)], ""),
        ],
    );
    check(
        &["es"],
        &[
            ("7 días como máximo", vec![length("7 días como máximo", Lte, 7)], ""),
            ("5 años o menos de experiencia", vec![years("5 años o menos", Lte, 157_680_000_000)], "experiencia"),
            (
                "3 días más tarde",
                vec![span("3 días más tarde", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1))],
                "",
            ),
        ],
    );
    check(
        &["nl"],
        &[(
            "3 dagen daarna",
            vec![span("3 dagen daarna", Range, "2026-07-17T00:00", Some("2026-07-18T00:00"), Some(1))],
            "",
        )],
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
        ("en", "hotel at least 3 nights and 7 nights max", vec!["at least 3 nights", "7 nights"], "hotel max"),
        ("en", "at least 2 years and 5 years at most", vec!["at least 2 years", "5 years"], ""),
        ("en", "over 5 minutes and 10 minutes or under", vec!["5 minutes", "10 minutes"], ""),
        ("en", "kids over 5 years and 10 years old", vec!["5 years"], "kids"),
        ("en", "more than 2 years and 5 years, respectively", vec!["more than 2 years", "5 years"], "respectively"),
        (
            "en",
            "he stayed more than 2 days and 3 days after that he left",
            vec!["more than 2 days", "3 days"],
            "stayed left",
        ),
        ("es", "al menos 3 días y 7 días como máximo", vec!["al menos 3 días", "7 días"], "máximo"),
        ("es", "más de 2 años y 5 años o menos de experiencia", vec!["más de 2 años", "5 años"], "menos experiencia"),
        ("es", "se quedó más de 2 días y 3 días más tarde se fue", vec!["más de 2 días", "3 días más tarde"], "quedó"),
        (
            "nl",
            "langer dan 2 dagen en 3 dagen daarna vertrok hij",
            vec!["langer dan 2 dagen", "3 dagen daarna"],
            "vertrok",
        ),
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
