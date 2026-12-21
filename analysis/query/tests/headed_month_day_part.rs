//! An upper head before a length starting on a month day with a part
//! of the day reads as it does before `tomorrow morning`: the head
//! compares the length and `starting <day> <part>` bounds the query.
//! It must not bind a span from the month alone (`starting july` as
//! July 1) and strand the day number and the part.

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

const THREE_DAYS: Option<i64> = Some(3 * 86_400_000);

fn headed(surface: &str, op: QueryComparisonOp, bound_surface: &str, bound_start: &str) -> Vec<Row> {
    vec![
        (surface.to_owned(), op, None, None, THREE_DAYS),
        (bound_surface.to_owned(), QueryComparisonOp::Gte, Some(local(bound_start)), None, None),
    ]
}

/// The issue row and its tomorrow twin, in both default profiles.
#[test]
fn the_issue_row_reads_as_the_tomorrow_form_does() {
    use QueryComparisonOp::Lt;
    check(
        &["en", "es"],
        &[
            (
                "less than 3 days starting july 20 morning",
                headed("less than 3 days", Lt, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting tomorrow morning",
                headed("less than 3 days", Lt, "starting tomorrow morning", "2026-07-15T08:00"),
                "",
            ),
            (
                "less than 3 days starting 20 july morning",
                headed("less than 3 days", Lt, "starting 20 july morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20th morning",
                headed("less than 3 days", Lt, "starting july 20th morning", "2026-07-20T08:00"),
                "",
            ),
        ],
    );
}

/// Every upper head and every part of the day reads the same way, and
/// the lower heads keep binding the whole span's end.
#[test]
fn every_head_and_part_reads_as_the_tomorrow_form_does() {
    use QueryComparisonOp::{Gte, Lt, Lte};
    let whole = |q: &'static str| (q, vec![(q.to_owned(), Gte, Some(local("2026-07-23T08:00")), None, None)], "");
    check(
        &["en", "es"],
        &[
            (
                "at most 3 days starting july 20 morning",
                headed("at most 3 days", Lte, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "under 3 days starting july 20 morning",
                headed("under 3 days", Lt, "starting july 20 morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting july 20 afternoon",
                headed("less than 3 days", Lt, "starting july 20 afternoon", "2026-07-20T12:00"),
                "",
            ),
            (
                "less than 3 days starting july 20 evening",
                headed("less than 3 days", Lt, "starting july 20 evening", "2026-07-20T16:00"),
                "",
            ),
            whole("more than 3 days starting july 20 morning"),
            whole("at least 3 days starting july 20 morning"),
            whole("over 3 days starting july 20 morning"),
        ],
    );
}

/// The neighbouring forms keep their readings: a bare length runs from
/// the part's start, a headed length from the bare day is its span,
/// a clock length compares with the bound apart, and a holiday takes
/// no part.
#[test]
fn neighbouring_forms_keep_their_readings() {
    use QueryComparisonOp::{Lt, Range};
    check(
        &["en", "es"],
        &[
            (
                "3 days starting july 20 morning",
                vec![(
                    "3 days starting july 20 morning".to_owned(),
                    Range,
                    Some(local("2026-07-20T08:00")),
                    Some(local("2026-07-23T08:00")),
                    THREE_DAYS,
                )],
                "",
            ),
            (
                "less than 3 days starting july 20",
                vec![(
                    "less than 3 days starting july 20".to_owned(),
                    Range,
                    Some(local("2026-07-20T00:00")),
                    Some(local("2026-07-23T00:00")),
                    THREE_DAYS,
                )],
                "",
            ),
            (
                "less than 2 hours starting july 20 morning",
                vec![
                    ("less than 2 hours".to_owned(), Lt, None, None, Some(7_200_000)),
                    (
                        "starting july 20 morning".to_owned(),
                        QueryComparisonOp::Gte,
                        Some(local("2026-07-20T08:00")),
                        None,
                        None,
                    ),
                ],
                "",
            ),
            (
                "less than 3 days starting july 20 in the morning",
                headed("less than 3 days", Lt, "starting july 20 in the morning", "2026-07-20T08:00"),
                "",
            ),
            (
                "less than 3 days starting friday morning",
                headed("less than 3 days", Lt, "starting friday morning", "2026-07-17T08:00"),
                "",
            ),
        ],
    );
}

/// The document grammar declines the month-alone span the same way:
/// the headed length and the starting bound, with no July 1 range.
#[test]
fn the_grammar_declines_the_month_alone_span() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    let annotator = turbo_grammar::TimeAnnotator::english_for_queries().with_reference(reference);
    let mentions = |q: &str| {
        let times = annotator.find(q, turbo_analysis::ViewId::SOURCE, Some(reference));
        times
            .spans
            .iter()
            .map(|(ix, _)| {
                let m = times.get(ix);
                (q[m.span.start as usize..m.span.end as usize].to_owned(), m.timex.to_owned())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        mentions("less than 3 days starting july 20 morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting july 20 morning".to_owned(), "XXXX-07-20TMO".to_owned())
        ],
    );
    assert_eq!(
        mentions("less than 3 days starting tomorrow morning"),
        [
            ("less than 3 days".to_owned(), "P3D".to_owned()),
            ("starting tomorrow morning".to_owned(), "2026-07-15TMO".to_owned())
        ],
    );
}
