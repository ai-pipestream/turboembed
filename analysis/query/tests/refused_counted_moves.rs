//! A counted move by a length with no exact span (`1.5 to 3 months from
//! today`) is refused as a whole, as a single move by such a length is
//! (`1.5 months after today`): no filter reads the upper count alone, and
//! the phrase stays free text. The refused lengths are a fraction of a
//! month, a year, a weekend or a working day, and days that come to no
//! whole second. A counted move the grammar reads exactly keeps its
//! window.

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

#[test]
fn a_refused_counted_move_leaves_the_whole_phrase_as_free_text() {
    let mut failures = Vec::new();
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        // The query, then words its free text keeps: both counts with the
        // unit, and the day the move is from.
        for (query, kept) in [
            ("1.5 to 3 months from today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months after today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months before today", ["1.5", "3 months", "today"]),
            ("1.5 to 3 months ago", ["1.5", "3 months", ""]),
            ("between 1.5 and 3 months from today", ["1.5", "3 months", "today"]),
            ("from 1.5 to 3 months from today", ["1.5", "3 months", "today"]),
            ("3 to 4.5 months from today", ["3", "4.5 months", "today"]),
            ("1.5 to 3 years from today", ["1.5", "3 years", "today"]),
            ("1.5 to 3 weekends from today", ["1.5", "3 weekends", "today"]),
            ("1.5 to 3 working days from today", ["1.5", "3 working days", "today"]),
            ("1.5 to 3 business days after today", ["1.5", "3 business days", "today"]),
            ("0.001 to 3 days from today", ["0.001", "3 days", "today"]),
            ("1.5 TO 3 MONTHS FROM TODAY", ["1.5", "3 MONTHS", "TODAY"]),
            ("1.5-3 months from today", ["1.5", "3 months", "today"]),
            ("sales 1.5 to 3 months from today", ["sales", "3 months", "today"]),
            ("de 1,5 a 3 meses después de hoy", ["1,5", "3 meses", "hoy"]),
            ("1,5 a 3 meses antes de hoy", ["1,5", "3 meses", "hoy"]),
            ("entre 1,5 y 3 meses después de hoy", ["1,5", "3 meses", "hoy"]),
            ("de 1,5 a 3 meses a partir de hoy", ["1,5", "3 meses", "hoy"]),
            ("hace de 1,5 a 3 meses", ["1,5", "3 meses", ""]),
            ("1,5 tot 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("tussen 1,5 en 3 maanden geleden", ["1,5", "3 maanden", "geleden"]),
            ("1,5 tot 3 werkdagen geleden", ["1,5", "3 werkdagen", "geleden"]),
        ] {
            let (filters, free) = rows(&analyzer, query);
            if !filters.is_empty() || !kept.iter().all(|w| free.contains(w)) {
                failures.push(format!(
                    "{language} {query:?}: got {filters:?}, free {free:?}; want no filter, free text with {kept:?}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn an_exact_counted_move_keeps_its_window() {
    for language in LANGUAGES {
        let analyzer = analyzer(language);
        for (query, start, end) in [
            ("1.5 to 3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("1.5 to 3 hours from today", "2026-07-14T01:30", "2026-07-14T04:00"),
            ("3 to 5 months from today", "2026-10-14T00:00", "2026-12-15T00:00"),
            ("1.0 to 3 months from today", "2026-08-14T00:00", "2026-10-15T00:00"),
            ("1.5 to 3 weeks from today", "2026-07-24T12:00", "2026-08-05T00:00"),
            ("1.5-3 days from today", "2026-07-15T12:00", "2026-07-18T00:00"),
            ("de 1,5 a 3 días después de hoy", "2026-07-15T12:00", "2026-07-18T00:00"),
        ] {
            let want = vec![(query.to_owned(), QueryComparisonOp::Range, Some(local(start)), Some(local(end)))];
            assert_eq!(rows(&analyzer, query), (want, String::new()), "{language} {query}");
        }
    }
}

/// A counted length before a relation that moves no day (`from boston`)
/// is no refused move: the place after it and the month keep their
/// filters.
#[test]
fn a_counted_length_before_a_place_keeps_the_place() {
    let (rows, _) = rows(&analyzer("en"), "1.5 to 3 months from boston in july");
    let surfaces: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
    assert!(surfaces.iter().any(|s| s.starts_with("boston")), "{rows:?}");
    assert!(surfaces.contains(&"in july"), "{rows:?}");
}
