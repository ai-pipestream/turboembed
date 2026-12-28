//! Event tails that take the last part of a same-unit sum on its own
//! (round 3 of #4690): Spanish `después de`/`después del` plus an event,
//! and Dutch `in de toekomst`. A day or a clock after `de` or `del`
//! still anchors the summed move. Moved out of summed_length_heads.rs
//! so the issue-#4860 rows fit beside
//! `a_last_part_taken_by_what_follows_is_not_summed`.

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

/// A length after `o menos de` or `o más de` takes the comparison, so the
/// length before it stays plain and no word stands in two filters. Any
/// other word after `de` names the thing the first length bounds.
#[test]
fn a_comparison_before_the_next_length_bounds_that_length_alone() {
    use QueryComparisonOp::{Eq, Gt, Gte, Lt, Lte};
    check(
        &["es"],
        &[
            ("5 días o menos de 9 días", vec![length("5 días", Eq, 5), length("menos de 9 días", Lt, 9)], ""),
            ("5 días o menos de nueve días", vec![length("5 días", Eq, 5), length("menos de nueve días", Lt, 9)], ""),
            ("5 días o más de 9 días", vec![length("5 días", Eq, 5), length("más de 9 días", Gt, 9)], ""),
            ("5 días o menos de experiencia", vec![length("5 días o menos", Lte, 5)], "experiencia"),
            ("5 días o más de experiencia", vec![length("5 días o más", Gte, 5)], "experiencia"),
        ],
    );
}
