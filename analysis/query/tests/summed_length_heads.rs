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

/// A headed sum under `within` still binds only the first part, and a
/// comma series under a head still sums (issue #4544 kept both
/// semantics; these two rows pin the neighboring controls around the
/// head gates above).
#[test]
fn neighboring_controls_stay_as_pinned() {
    use QueryComparisonOp::{Eq, Lt, Range};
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
    check(
        &["en"],
        &[(
            "under 2 hours, 3 hours, 4 hours",
            vec![("under 2 hours, 3 hours, 4 hours".to_owned(), Lt, None, None, Some(9 * 3_600_000))],
            "",
        )],
    );
}
