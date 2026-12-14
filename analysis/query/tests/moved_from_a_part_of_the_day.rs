//! `N <unit> after <point>`, `before` and `from`, bare or with `more than`
//! or `less than`, move from the start of a part of a day when the point
//! is one and the move is in hours, minutes or seconds, as `N
//! <length> starting <part of a day>` does: `tomorrow morning` starts at
//! 08:00 and `tonight` at 20:00. The query reads as one mention in both
//! default profiles, and in Dutch, which shares the rules.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gt, Lt, Range};

fn local(s: &str) -> i64 {
    DateTime::parse(s).unwrap().local_seconds()
}

fn at(s: &str) -> Option<i64> {
    Some(local(s))
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with the
/// free text left over. A filter that is not temporal says so in its
/// surface and has no bounds.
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

type Want<'a> = (&'a str, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each query is one filter over the whole query with the comparison and
/// bounds given and no free text, in each of `languages`.
fn check(languages: &[&str], want: &[Want<'_>]) {
    let mut failures = Vec::new();
    for language in languages {
        let analyzer = analyzer(language);
        for &(query, op, start, end) in want {
            let want = (vec![(query.to_owned(), op, start, end)], String::new());
            let got = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}:\n   got {got:?}\n  want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn less_than_after_a_part_of_a_day_runs_from_the_start_of_the_part() {
    check(
        &["en", "es"],
        &[
            ("less than 3 hours after tomorrow morning", Range, at("2026-07-15T08:00"), at("2026-07-15T11:00")),
            ("Less Than 3 Hours After Tomorrow Morning", Range, at("2026-07-15T08:00"), at("2026-07-15T11:00")),
            ("less than 30 minutes after tomorrow morning", Range, at("2026-07-15T08:00"), at("2026-07-15T08:30")),
            ("less than 3 hours after this morning", Range, at("2026-07-14T08:00"), at("2026-07-14T11:00")),
            ("less than 3 hours after tomorrow afternoon", Range, at("2026-07-15T12:00"), at("2026-07-15T15:00")),
            ("less than 3 hours after tonight", Range, at("2026-07-14T20:00"), at("2026-07-14T23:00")),
            ("less than 6 hours after tomorrow night", Range, at("2026-07-15T20:00"), at("2026-07-16T02:00")),
            ("less than 3 hours after monday morning", Range, at("2026-07-20T08:00"), at("2026-07-20T11:00")),
            ("menos de 3 horas después de mañana por la mañana", Range, at("2026-07-15T08:00"), at("2026-07-15T11:00")),
        ],
    );
}

#[test]
fn more_than_after_or_before_a_part_of_a_day_moves_from_the_start_of_the_part() {
    check(
        &["en", "es"],
        &[
            ("more than 3 hours after tomorrow morning", Gt, at("2026-07-15T11:00"), None),
            ("more than 3 hours after tonight", Gt, at("2026-07-14T23:00"), None),
            ("more than 3 hours before tomorrow morning", Lt, None, at("2026-07-15T05:00")),
            ("más de 3 horas después de mañana por la mañana", Gt, at("2026-07-15T11:00"), None),
        ],
    );
}

/// A bare move reads the same point, as `3 hours after tomorrow` reads
/// the hour from 03:00.
#[test]
fn a_bare_move_from_a_part_of_a_day_starts_at_the_part() {
    check(
        &["en", "es"],
        &[
            ("3 hours after tomorrow morning", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            ("3 Hours After Tomorrow Morning", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            ("3 hours from tomorrow morning", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            ("3 hours before tomorrow morning", Range, at("2026-07-15T05:00"), at("2026-07-15T06:00")),
            ("3 hours after monday morning", Range, at("2026-07-20T11:00"), at("2026-07-20T12:00")),
            ("3 hours after tonight", Range, at("2026-07-14T23:00"), at("2026-07-15T00:00")),
        ],
    );
}

/// Spanish reads a bare move through the same rule, so `3 horas después
/// de mañana por la mañana` is the hour from 11:00, as `3 horas después de
/// mañana` is the hour from 03:00, and `esta noche` starts at 20:00.
#[test]
fn spanish_moves_from_a_part_of_a_day_the_same_way() {
    check(
        &["en", "es"],
        &[
            ("3 horas después de mañana por la mañana", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            ("menos de 3 horas después de esta noche", Range, at("2026-07-14T20:00"), at("2026-07-14T23:00")),
        ],
    );
}

#[test]
fn dutch_more_and_less_than_move_the_same_way() {
    check(
        &["nl"],
        &[
            ("meer dan 3 uur na morgenochtend", Gt, at("2026-07-15T11:00"), None),
            ("minder dan 3 uur na morgenochtend", Range, at("2026-07-15T08:00"), at("2026-07-15T11:00")),
            ("3 uur na morgenochtend", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            ("3 uur vanaf morgenochtend", Range, at("2026-07-15T11:00"), at("2026-07-15T12:00")),
            ("3 uur voor morgenochtend", Range, at("2026-07-15T05:00"), at("2026-07-15T06:00")),
        ],
    );
}

/// No two filters of these share a word, whatever the separator.
#[test]
fn no_two_filters_share_a_word() {
    for language in ["en", "es", "nl"] {
        let analyzer = analyzer(language);
        for query in [
            "less than 3 hours after tomorrow morning",
            "less than 3 hours after tomorrow\nmorning",
            "less than 3 hours, after tomorrow morning",
            "less than 3 days after tomorrow morning",
            "less than 3 hours after next week morning",
            "less than 3 hours after tomorrow at dawn",
            "3 days after tomorrow morning",
            "3 hours before tomorrow morning",
            "3 hours from tomorrow morning to noon",
            "3 hours after tomorrow, morning",
            "3 uur vanaf morgenochtend tot 12:00",
        ] {
            let plan = analyzer.analyze(query).unwrap();
            for (i, a) in plan.filters.iter().enumerate() {
                for b in &plan.filters[i + 1..] {
                    let (a, b) = (a.span.range(), b.span.range());
                    assert!(a.end <= b.start || b.end <= a.start, "{language} {query:?}: {:?}", plan.filters);
                }
            }
        }
    }
}
