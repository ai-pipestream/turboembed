//! A Spanish clock with `del` and a day of the month in digits keeps the
//! day in a query (#3796), as the document grammar reads it: `a las 6 del
//! 15` is six on the fifteenth. A bare `de` before the digits counts
//! something and names no day.

use turbo_analysis::ViewId;
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;
use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

/// Surface and value of each temporal filter, with the free text, read
/// on 2026-07-14.
fn plan(query: &str) -> (Vec<(String, String)>, String) {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_default_language("es")
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .build()
        .unwrap();
    let plan = analyzer.analyze(query).unwrap();
    let rows = plan
        .filters
        .iter()
        .map(|filter| {
            assert_eq!(&plan.query[filter.span.range()], filter.surface, "{query}");
            let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{query}: {filter:?}") };
            (filter.surface.clone(), t.value_text.clone())
        })
        .collect();
    (rows, plan.free_text)
}

fn document(text: &str) -> Vec<(String, String)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
    let mut rows = Vec::new();
    for (i, s) in times.spans.iter() {
        rows.push((text[s.range()].to_owned(), times.get(i).timex.to_string()));
    }
    rows
}

#[test]
fn the_query_keeps_the_day_the_document_reads() {
    for (query, surface, value, rest) in [
        ("a las 6 del 15", "6 del 15", "XXXX-XX-15T06", ""),
        ("reunión a las 6 del 15", "6 del 15", "XXXX-XX-15T06", "reunión"),
        ("cita a las seis del quince", "seis del quince", "XXXX-XX-15T06", "cita"),
        ("a las 6:30 del 15", "6:30 del 15", "XXXX-XX-15T06:30", ""),
        ("a las 18:00 del 15", "18:00 del 15", "XXXX-XX-15T18:00", ""),
        ("a las 6 del 1", "6 del 1", "XXXX-XX-01T06", ""),
        ("a las 6 del 15 de mayo", "6 del 15 de mayo", "XXXX-05-15T06", ""),
    ] {
        let want = [(surface.to_owned(), value.to_owned())];
        let (rows, free) = plan(query);
        assert_eq!(rows, want, "{query}");
        assert_eq!(free, rest, "{query}");
        assert_eq!(document(query), want, "{query}");
    }
}

#[test]
fn a_bare_clock_and_a_count_name_no_day() {
    assert_eq!(plan("a las 6").0, [("6".to_owned(), "T06".to_owned())]);
    // `de 15 dosis` counts doses: no day filter, and the document reads the clock alone.
    assert_eq!(plan("a las 6 de 15 dosis").0, []);
    assert_eq!(document("a las 6 de 15 dosis"), [("6".to_owned(), "T06".to_owned())]);
    // A year after `del` is no day of the month.
    assert_eq!(plan("a las 6 del 2026").0, [("2026".to_owned(), "2026".to_owned())]);
}
