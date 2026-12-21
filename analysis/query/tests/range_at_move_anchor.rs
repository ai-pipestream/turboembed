//! A range must not start at the anchor day of a move (#4558):
//! `36 hours after today to tomorrow` once read `36 hours` as a bare
//! duration and `after today to tomorrow` as a wrong open bound. The
//! moved point and the end bound now read on their own, as they do
//! in `between Monday and 36 hours after today`, in English, Spanish
//! and Dutch, for clock lengths and for fractions of a day.

use turbo_query::{Date, DateTime, OnePassQueryAnalyzer, QueryComparisonOp, StructuredFilterPayload};

fn at(s: &str) -> i64 {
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

fn rows(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<Row> {
    analyzer
        .analyze(query)
        .unwrap()
        .filters
        .iter()
        .map(|filter| {
            let StructuredFilterPayload::Temporal(t) = &filter.payload else {
                return (format!("{} (not temporal)", filter.surface), filter.comparison, None, None);
            };
            (filter.surface.clone(), filter.comparison, t.start_epoch_seconds, t.end_epoch_seconds)
        })
        .collect()
}

fn range(surface: &str, start: &str, end: &str) -> Row {
    (surface.to_owned(), QueryComparisonOp::Range, Some(at(start)), Some(at(end)))
}

#[test]
fn english_moves_read_on_their_own() {
    let analyzer = analyzer("en");
    let moved36 = range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00");
    let moved_frac = range("1.5 days after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00");
    let tomorrow = range("tomorrow", "2026-07-15T00:00:00", "2026-07-16T00:00:00");
    for (query, want) in [
        ("36 hours after today to tomorrow", vec![moved36.clone(), tomorrow.clone()]),
        (
            "36 hours after today to Monday",
            vec![moved36.clone(), range("Monday", "2026-07-20T00:00:00", "2026-07-21T00:00:00")],
        ),
        (
            "2 hours after today through tomorrow",
            vec![
                range("2 hours after today", "2026-07-14T02:00:00", "2026-07-14T03:00:00"),
                // The end bound stands on its own as a bound, as it
                // does after any other phrase.
                ("through tomorrow".to_owned(), QueryComparisonOp::Lt, None, Some(at("2026-07-16T00:00:00"))),
            ],
        ),
        (
            "1.5 days after today through tomorrow",
            vec![
                moved_frac.clone(),
                ("through tomorrow".to_owned(), QueryComparisonOp::Lt, None, Some(at("2026-07-16T00:00:00"))),
            ],
        ),
        (
            "1.5 days after today to 2 days after today",
            vec![moved_frac.clone(), range("2 days after today", "2026-07-16T00:00:00", "2026-07-17T00:00:00")],
        ),
        // A whole-day move can itself bound the range, and does.
        (
            "3 days before today to tomorrow",
            vec![range("3 days before today to tomorrow", "2026-07-11T00:00:00", "2026-07-16T00:00:00")],
        ),
    ] {
        assert_eq!(rows(&analyzer, query), want, "{query}");
    }
}

/// The Spanish and Dutch twins hold the moved point too, and no
/// filter is the composite range from the anchor day or an open
/// bound built on it.
#[test]
fn spanish_and_dutch_moves_read_on_their_own() {
    for (language, query, moved, composites) in [
        (
            "es",
            "36 horas después de hoy a mañana",
            range("36 horas después de hoy", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["después de hoy a mañana", "hoy a mañana"][..],
        ),
        (
            "es",
            "36 horas después de hoy hasta mañana",
            range("36 horas después de hoy", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["después de hoy hasta mañana"][..],
        ),
        (
            "es",
            "1,5 días después de hoy a mañana",
            range("1,5 días después de hoy", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["después de hoy a mañana", "hoy a mañana"][..],
        ),
        (
            "nl",
            "36 uur na vandaag tot morgen",
            range("36 uur na vandaag", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["vandaag tot morgen"][..],
        ),
        (
            "nl",
            "2 uur na vandaag tot morgen",
            range("2 uur na vandaag", "2026-07-14T02:00:00", "2026-07-14T03:00:00"),
            &["vandaag tot morgen"][..],
        ),
        (
            "nl",
            "1,5 dagen na vandaag tot morgen",
            range("1,5 dagen na vandaag", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
            &["vandaag tot morgen"][..],
        ),
    ] {
        let got = rows(&analyzer(language), query);
        assert!(got.contains(&moved), "{language} {query}: moved point lost in {got:?}");
        for composite in composites {
            assert!(
                !got.iter().any(|(surface, ..)| surface == composite),
                "{language} {query}: composite range in {got:?}"
            );
        }
        assert!(
            !got.iter().any(|(_, op, _, _)| matches!(op, QueryComparisonOp::Gt | QueryComparisonOp::Gte)),
            "{language} {query}: open bound in {got:?}"
        );
    }
}

/// Ranges that do not start at a move's anchor keep reading whole.
#[test]
fn plain_ranges_keep_their_readings() {
    for (language, query, start, end) in [
        ("en", "today to tomorrow", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ("en", "from today to tomorrow", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ("en", "the day after today to Friday", "2026-07-15T00:00:00", "2026-07-18T00:00:00"),
        ("en", "between Monday and Friday", "2026-07-13T00:00:00", "2026-07-18T00:00:00"),
        ("es", "hoy a mañana", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
        ("nl", "vandaag tot morgen", "2026-07-14T00:00:00", "2026-07-16T00:00:00"),
    ] {
        assert_eq!(rows(&analyzer(language), query), vec![range(query, start, end)], "{language} {query}");
    }
    // The moved point alone and beside `between` are unchanged.
    let analyzer = analyzer("en");
    assert_eq!(
        rows(&analyzer, "36 hours after today"),
        vec![range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00")]
    );
    assert_eq!(
        rows(&analyzer, "between Monday and 36 hours after today"),
        vec![
            range("Monday", "2026-07-20T00:00:00", "2026-07-21T00:00:00"),
            range("36 hours after today", "2026-07-15T12:00:00", "2026-07-15T13:00:00"),
        ]
    );
}
