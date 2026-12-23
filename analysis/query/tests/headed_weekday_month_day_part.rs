//! An upper head before a length starting on a weekday that a month day
//! refines, with a part of the day (`less than 3 days starting monday
//! july 27 morning`), reads as it does before `tomorrow morning`: the
//! head compares the length and `starting <weekday> <day> <part>`
//! bounds the query. It must not bind a span from the weekday alone,
//! which opens on the coming Monday whatever date is written, and
//! strand the date and the part.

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

fn check(want: &[(&str, Vec<Row>)]) {
    let mut failures = Vec::new();
    for (query, want_rows) in want {
        for language in ["en", "es", "nl"] {
            let got = rows(&analyzer(language), query);
            let want = (want_rows.clone(), String::new());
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

/// Monday July 27 is not the coming Monday (July 20), so a span from
/// the weekday alone opens a week early.
#[test]
fn a_weekday_before_its_month_day_reads_as_the_tomorrow_form_does() {
    use QueryComparisonOp::{Lt, Lte};
    check(&[
        (
            "less than 3 days starting monday july 27 morning",
            headed("less than 3 days", Lt, "starting monday july 27 morning", "2026-07-27T08:00"),
        ),
        (
            "less than 3 days starting monday, july 27 morning",
            headed("less than 3 days", Lt, "starting monday, july 27 morning", "2026-07-27T08:00"),
        ),
        (
            "less than 3 days starting mon july 27 morning",
            headed("less than 3 days", Lt, "starting mon july 27 morning", "2026-07-27T08:00"),
        ),
        (
            "less than 3 days starting monday 7/27 morning",
            headed("less than 3 days", Lt, "starting monday 7/27 morning", "2026-07-27T08:00"),
        ),
        (
            "at most 3 days starting monday july 27 evening",
            headed("at most 3 days", Lte, "starting monday july 27 evening", "2026-07-27T16:00"),
        ),
        // The tomorrow twin.
        (
            "less than 3 days starting tomorrow morning",
            headed("less than 3 days", Lt, "starting tomorrow morning", "2026-07-15T08:00"),
        ),
    ]);
}

/// A weekday that is not the date's own binds the date written, as the
/// matching weekday does: July 27 2026 is a Monday, and a span from
/// `friday` alone would open on the coming Friday, July 17. A weekday
/// that is the date's own but not the coming one (Friday July 31) binds
/// its date too.
#[test]
fn a_weekday_that_is_not_the_dates_own_binds_the_date_written() {
    use QueryComparisonOp::Lt;
    check(&[
        (
            "less than 3 days starting friday july 27 morning",
            headed("less than 3 days", Lt, "starting friday july 27 morning", "2026-07-27T08:00"),
        ),
        (
            "less than 3 days starting friday, july 27 morning",
            headed("less than 3 days", Lt, "starting friday, july 27 morning", "2026-07-27T08:00"),
        ),
        (
            "less than 3 days starting fri july 27 morning",
            headed("less than 3 days", Lt, "starting fri july 27 morning", "2026-07-27T08:00"),
        ),
        (
            "less than 3 days starting friday july 31 morning",
            headed("less than 3 days", Lt, "starting friday july 31 morning", "2026-07-31T08:00"),
        ),
    ]);
}

/// The neighbouring forms keep their readings: with no part the head
/// binds the whole dated span, a lower head binds the span's end, a
/// graded part stays apart, a clock on the weekday refines no date,
/// and a date in the next paragraph is no part of the weekday's point.
#[test]
fn neighbouring_weekday_forms_keep_their_readings() {
    use QueryComparisonOp::{Gte, Range};
    let span = |surface: &str, start: &str, end: &str| {
        (surface.to_owned(), Range, Some(local(start)), Some(local(end)), THREE_DAYS)
    };
    let part = |surface: &str, start: i64, end: i64| {
        (surface.to_owned(), Range, Some(start * 3600), Some(end * 3600), Some((end - start) * 3_600_000))
    };
    check(&[
        (
            "less than 3 days starting monday july 27",
            vec![span("less than 3 days starting monday july 27", "2026-07-27T00:00", "2026-07-30T00:00")],
        ),
        (
            "more than 3 days starting monday july 27 morning",
            vec![(
                "more than 3 days starting monday july 27 morning".to_owned(),
                Gte,
                Some(local("2026-07-30T08:00")),
                None,
                None,
            )],
        ),
        (
            "less than 3 days starting monday july 27 early morning",
            vec![
                span("less than 3 days starting monday july 27", "2026-07-27T00:00", "2026-07-30T00:00"),
                part("early morning", 8, 10),
            ],
        ),
        (
            "less than 3 days starting monday 3pm",
            vec![span("less than 3 days starting monday 3pm", "2026-07-20T15:00", "2026-07-23T15:00")],
        ),
        (
            "less than 3 days starting monday\n\njuly 27 morning",
            vec![
                span("less than 3 days starting monday", "2026-07-20T00:00", "2026-07-23T00:00"),
                (
                    "july 27 morning".to_owned(),
                    Range,
                    Some(local("2026-07-27T08:00")),
                    Some(local("2026-07-27T12:00")),
                    Some(4 * 3_600_000),
                ),
            ],
        ),
    ]);
}

/// The document grammar and the query grammar decline the weekday-alone
/// span the same way.
#[test]
fn the_grammars_decline_the_weekday_alone_span() {
    let reference = DateTime::parse("2026-07-14T00:00").unwrap();
    for annotator in [turbo_grammar::TimeAnnotator::english(), turbo_grammar::TimeAnnotator::english_for_queries()] {
        for text in
            ["less than 3 days starting monday july 27 morning", "less than 3 days starting friday july 27 morning"]
        {
            let times = annotator.find(text, turbo_analysis::ViewId::SOURCE, Some(reference));
            let found: Vec<_> = times.spans.iter().map(|(ix, _)| times.get(ix).timex.to_owned()).collect();
            assert_eq!(found, ["P3D", "XXXX-07-27TMO"], "{text}");
        }
    }
}
