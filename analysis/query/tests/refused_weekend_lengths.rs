//! A fraction of a length moving a weekend (`1.5 weeks after the
//! weekend`, `1,5 week na het weekend`, `1,5 semanas después del fin de
//! semana`) is refused as a whole, as the same fraction moving a day is
//! (`1.5 weeks after today`): the length is not read apart from the
//! weekend, and the weekend bounds nothing. A whole length or a clock
//! length before a weekend, the end of a weekend, and a fraction on the
//! line before the weekend still read apart.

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

type Row = (String, QueryComparisonOp, Option<i64>, Option<i64>);

/// Each filter of `query` as its surface, comparison and bounds, with
/// the free text left over.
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

const LANGUAGES: [&str; 3] = ["en", "es", "nl"];

/// Each query has no filter in any profile, and its free text keeps the
/// length and the weekend.
#[test]
fn a_fraction_moving_a_weekend_is_refused() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, length, weekend) in [
            ("1.5 weeks after the weekend", "1.5", "weekend"),
            ("1.5 Weeks After The Weekend", "1.5", "Weekend"),
            ("1.5 weeks before the weekend", "1.5", "weekend"),
            ("1.5 weeks from the weekend", "1.5", "weekend"),
            ("1.5 weeks after this weekend", "1.5", "weekend"),
            ("1.5 days after the weekend", "1.5", "weekend"),
            ("1.5 months after the weekend", "1.5", "weekend"),
            ("more than 1.5 weeks after the weekend", "1.5", "weekend"),
            ("less than 1.5 weeks after the weekend", "1.5", "weekend"),
            ("1,5 week na het weekend", "1,5", "weekend"),
            ("1,5 week voor het weekend", "1,5", "weekend"),
            ("1,5 weken na het weekend", "1,5", "weekend"),
            ("1,5 maand na het weekend", "1,5", "weekend"),
            ("1,5 semanas después del fin de semana", "1,5", "semana"),
        ] {
            let (got, free) = rows(&analyzer, query);
            if !got.is_empty() || !free.contains(length) || !free.contains(weekend) {
                failures.push(format!("{language} {query:?}: got {got:?}, free {free:?}; want no filter"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole length, a clock length, a length before the end of a weekend
/// and a fraction on the line before the weekend read as before: the
/// length apart, and the weekend from Monday 2026-07-20 on.
#[test]
fn neighbouring_forms_keep_their_filters() {
    use QueryComparisonOp::{Eq, Gt, Gte};
    let after_weekend = ("after the weekend".to_owned(), Gte, Some(local("2026-07-20T00:00")), None);
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, want) in [
            ("2 weeks after the weekend", vec![("2 weeks".to_owned(), Eq, None, None), after_weekend.clone()]),
            (
                "more than 2 weeks after the weekend",
                vec![("more than 2 weeks".to_owned(), Gt, None, None), after_weekend.clone()],
            ),
            ("36 hours after the weekend", vec![("36 hours".to_owned(), Eq, None, None), after_weekend.clone()]),
            ("1.5 weeks\nafter the weekend", vec![("1.5 weeks".to_owned(), Eq, None, None), after_weekend.clone()]),
            ("after the weekend", vec![after_weekend.clone()]),
        ] {
            let (got, _) = rows(&analyzer, query);
            if got != want {
                failures.push(format!("{language} {query:?}: got {got:?}; want {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A whole Dutch length before a weekend reads apart from it, as an
/// English one does.
#[test]
fn a_whole_dutch_length_before_a_weekend_reads_apart() {
    let (got, _) = rows(&analyzer("nl"), "2 weken na het weekend");
    let want = vec![
        ("2 weken".to_owned(), QueryComparisonOp::Eq, None, None),
        ("na het weekend".to_owned(), QueryComparisonOp::Gte, Some(local("2026-07-20T00:00")), None),
    ];
    assert_eq!(got, want);
}
