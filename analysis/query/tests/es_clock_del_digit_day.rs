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

#[test]
fn a_day_in_digits_needs_a_year_to_be_a_month() {
    // Only `de` and a year make the second number a month.
    for (query, surface, value) in [
        // The month that is named is the month of the day.
        ("a las 6 del 1 de este mes", "6 del 1 de este mes", "2026-07-01T06"),
        ("a las 6:30 del 1 de este mes", "6:30 del 1 de este mes", "2026-07-01T06:30"),
        ("a las 6 del 1 del próximo mes", "6 del 1 del próximo mes", "2026-08-01T06"),
        ("a las 6 del 5 de cada mes", "6 del 5", "XXXX-XX-05T06"),
        // A day of the week in digits is no day of a month.
        ("a las 9 del 3 de la semana", "9", "T09"),
        ("a las 9 del 3 de la próxima semana", "9", "T09"),
        ("a las 9 del 3 de la pasada semana", "9", "T09"),
        ("a las 9 del 3 de la primera semana de julio", "9", "T09"),
    ] {
        let (rows, _) = plan(query);
        assert_eq!(rows[0], (surface.to_owned(), value.to_owned()), "{query}");
        assert_eq!(document(query)[0], (surface.to_owned(), value.to_owned()), "{query}");
    }
    assert_eq!(document("a las 6 de 8 de 1971"), [("6 de 8 de 1971".to_owned(), "1971-08-06".to_owned())]);
}

#[test]
fn a_date_in_any_form_takes_the_end_of_day_clock() {
    for (query, surface, value) in [
        ("el 15 de mayo de 2026 a las 24h", "15 de mayo de 2026 a las 24h", "2026-05-15T24"),
        ("2026-05-15 a las 24h", "2026-05-15 a las 24h", "2026-05-15T24"),
        ("15/05/2026 a las 24h", "15/05/2026 a las 24h", "2026-05-15T24"),
        ("el lunes 20 a las 24h", "lunes 20 a las 24h", "XXXX-WXX-1T24"),
    ] {
        let want = [(surface.to_owned(), value.to_owned())];
        assert_eq!(plan(query).0, want, "{query}");
        assert_eq!(document(query), want, "{query}");
    }
    // A half after the unit goes on past the hour: no end of the day.
    let lengths =
        [("lunes".to_owned(), "XXXX-WXX-1".to_owned()), ("24 horas y media".to_owned(), "PT24.5H".to_owned())];
    assert_eq!(document("el lunes a las 24 horas y media"), lengths);
    assert_eq!(plan("el lunes a las 24 horas y media").0.len(), 2);
    assert_eq!(plan("el 5 de mayo a las 24 horas y media").0[0].0, "5 de mayo a las 24");
    // A number that is no date leaves the day of hours as it was.
    assert_eq!(document("tengo 20 a las 24h"), [("24h".to_owned(), "PT24H".to_owned())]);
}

#[test]
fn a_bound_takes_the_hour_and_its_day() {
    for (query, value) in [
        ("hasta las 20 del 12", "XXXX-XX-12T20"),
        ("desde las 6 del 15", "XXXX-XX-15T06"),
        ("antes de las 20 del 12", "XXXX-XX-12T20"),
    ] {
        let (rows, free) = plan(query);
        assert_eq!(rows, [(query.to_owned(), value.to_owned())], "{query}");
        assert_eq!(free, "", "{query}");
        assert_eq!(document(query), [(query.to_owned(), value.to_owned())], "{query}");
    }
}
