//! A Spanish clock before a day written as figures with an ordinal ending
//! (`a las 9 del 1º de mayo`) keeps its hour in a query (#5048), as the
//! document grammar reads it and as the plain figure reads (`del 1 de
//! mayo`). An ordinal that counts something else names no day.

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
fn the_query_keeps_the_clock_of_an_ordinal_day() {
    for (query, surface, value, rest) in [
        ("a las 9 del 1º de mayo", "9 del 1º de mayo", "XXXX-05-01T09", ""),
        ("las 9 del 2º de mayo", "9 del 2º de mayo", "XXXX-05-02T09", ""),
        ("a las 9 del 15º de mayo", "9 del 15º de mayo", "XXXX-05-15T09", ""),
        ("a las 9 del 1o de mayo", "9 del 1o de mayo", "XXXX-05-01T09", ""),
        ("a las 9 del 1er de mayo", "9 del 1er de mayo", "XXXX-05-01T09", ""),
        ("a las 9 del 1ro de mayo", "9 del 1ro de mayo", "XXXX-05-01T09", ""),
        ("a las 9 del 2do de mayo", "9 del 2do de mayo", "XXXX-05-02T09", ""),
        ("a las 9 de 1º de mayo", "9 de 1º de mayo", "XXXX-05-01T09", ""),
        ("a las 6:30 del 1º de mayo", "6:30 del 1º de mayo", "XXXX-05-01T06:30", ""),
        ("a las nueve del 1º de mayo", "nueve del 1º de mayo", "XXXX-05-01T09", ""),
        ("a las 9 del 1º de enero de 2025", "9 del 1º de enero de 2025", "2025-01-01T09", ""),
        ("a las 9 del 1º del próximo mes", "9 del 1º del próximo mes", "2026-08-01T09", ""),
        ("a las 9 del 1º", "9 del 1º", "XXXX-XX-01T09", ""),
        ("reunión a las 9 del 1º de mayo", "9 del 1º de mayo", "XXXX-05-01T09", "reunión"),
    ] {
        let want = [(surface.to_owned(), value.to_owned())];
        let (rows, free) = plan(query);
        assert_eq!(rows, want, "{query}");
        assert_eq!(free, rest, "{query}");
        assert_eq!(document(query), want, "{query}");
    }
}

#[test]
fn an_ordinal_day_reads_like_the_plain_figure() {
    for tail in ["de mayo", "de mayo de 2025", "del próximo mes", "de este mes", "de la semana", "del mismo mes", ""] {
        let strip = |rows: Vec<(String, String)>| -> Vec<(String, String)> {
            rows.into_iter().map(|(surface, value)| (surface.replace("1º", "1"), value)).collect()
        };
        let (ordinal, plain) = (format!("a las 9 del 1º {tail}"), format!("a las 9 del 1 {tail}"));
        let (rows, free) = plan(ordinal.trim());
        let (plain_rows, plain_free) = plan(plain.trim());
        assert_eq!(strip(rows), plain_rows, "{ordinal}");
        assert_eq!(free.replace("1º", "1"), plain_free, "{ordinal}");
    }
}

#[test]
fn an_ordinal_that_counts_something_else_names_no_day() {
    // A floor, a school year and a shift are no days of the month.
    assert_eq!(plan("turno a las 6 del 2º piso"), (vec![], "turno 6 2º piso".to_owned()));
    assert_eq!(plan("a las 6 de 1º de primaria"), (vec![], "6 1º primaria".to_owned()));
    assert_eq!(plan("a las 9 del 2º de bachillerato"), (vec![], "9 2º bachillerato".to_owned()));
    assert_eq!(plan("a las 9 del 1º de la lista"), (vec![], "9 1º lista".to_owned()));
    let school = plan("a las 9 del 2º de bachillerato en mayo");
    assert_eq!(school, (vec![("mayo".to_owned(), "XXXX-05".to_owned())], "9 2º bachillerato".to_owned()));
    assert_eq!(plan("a las 9 del 1º y del 2º"), (vec![], "9 1º 2º".to_owned()));
    // A feminine ending and a day no month has are no days either.
    assert_eq!(plan("a las 9 del 1ª de mayo").0, [("mayo".to_owned(), "XXXX-05".to_owned())]);
    assert_eq!(plan("a las 9 del 32º de mayo").0, [("mayo".to_owned(), "XXXX-05".to_owned())]);
    // A quarter keeps its own reading beside the clock.
    let quarter = plan("a las 9 del 3er trimestre").0;
    assert_eq!(quarter[0], ("9".to_owned(), "T09".to_owned()));
    assert_eq!(quarter[1].0, "3er trimestre");
}
