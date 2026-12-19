//! A compared move from today counts from now only when its length is
//! written in hours, minutes or seconds. A length written in days or weeks
//! counts from today's 00:00, a fraction included, as it does from any
//! other day and as the counted form (`1.5 to 3 days from today`) does:
//! `more than 1.5 days after today` is after 2026-07-15 12:00, whatever the
//! time of day (docs/grammar.md, rule B).
//!
//! The reference is 2026-07-14T15:20, so now and today's 00:00 differ.

use turbo_query::{DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

use QueryComparisonOp::{Gt, Gte, Lt, Range};

fn at(s: &str) -> Option<i64> {
    Some(DateTime::parse(s).unwrap().local_seconds())
}

fn analyzer(language: &str) -> OnePassQueryAnalyzer {
    OnePassQueryAnalyzer::builder()
        .with_default_language(language)
        .with_reference_datetime(DateTime::parse("2026-07-14T15:20:00").unwrap())
        .build()
        .unwrap()
}

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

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

type Want = (&'static str, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each query is one filter over the whole text, with no free text, in
/// each profile.
fn check_in(languages: &[&str], want: &[Want]) {
    let mut failures = Vec::new();
    for &language in languages {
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
fn a_fraction_of_days_from_today_counts_from_its_midnight() {
    check_in(
        &["en", "es"],
        &[
            ("more than 1.5 days after today", Gt, at("2026-07-15T12:00"), None),
            ("More Than 1.5 Days After Today", Gt, at("2026-07-15T12:00"), None),
            ("more than 1.5 days\nafter today", Gt, at("2026-07-15T12:00"), None),
            ("more than 0.5 days after today", Gt, at("2026-07-14T12:00"), None),
            ("more than 1.5 weeks after today", Gt, at("2026-07-24T12:00"), None),
            ("no less than 1.5 days after today", Gte, at("2026-07-15T12:00"), None),
            ("more than 1.5 days before today", Lt, None, at("2026-07-12T12:00")),
            ("less than 1.5 days after today", Range, at("2026-07-14T00:00"), at("2026-07-15T12:00")),
            ("más de 1,5 días después de hoy", Gt, at("2026-07-15T12:00"), None),
            ("más de 1.5 días después de hoy", Gt, at("2026-07-15T12:00"), None),
        ],
    );
    check_in(
        &["nl"],
        &[
            ("meer dan 1,5 dag na vandaag", Gt, at("2026-07-15T12:00"), None),
            ("meer dan 1,5 dagen na vandaag", Gt, at("2026-07-15T12:00"), None),
            ("minder dan 1,5 dag na vandaag", Range, at("2026-07-14T00:00"), at("2026-07-15T12:00")),
        ],
    );
}

/// The neighbours that already read this way stay put: the same fraction
/// after another day, the counted form, whole days from today, and lengths
/// written in hours, which count from now.
#[test]
fn neighbours_keep_their_readings() {
    check_in(
        &["en", "es"],
        &[
            ("more than 1.5 days after tomorrow", Gt, at("2026-07-16T12:00"), None),
            ("1.5 to 3 days from today", Range, at("2026-07-15T12:00"), at("2026-07-18T00:00")),
            ("more than 3 days after today", Gte, at("2026-07-18T00:00"), None),
            ("more than 36 hours after today", Gt, at("2026-07-16T03:20"), None),
            ("more than 1.5 hours after today", Gt, at("2026-07-14T16:50"), None),
        ],
    );
    check_in(&["nl"], &[("meer dan 36 uur na vandaag", Gt, at("2026-07-16T03:20"), None)]);
}
