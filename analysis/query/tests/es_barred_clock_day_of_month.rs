//! A negation bars a Spanish bound on a clock and leaves its day standing
//! (`nunca antes de las 9 del 15`). The day of a month that is named or
//! described after it stands the same way, as the day of that month, in a
//! query and in a document, and no bound is read.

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

fn row(surface: &str, value: &str) -> (String, String) {
    (surface.to_owned(), value.to_owned())
}

#[test]
fn the_day_of_a_named_month_stands_after_a_barred_hour() {
    for (text, surface, value) in [
        ("nunca antes de las 9 del 3 del mes de mayo", "3 del mes de mayo", "XXXX-05-03"),
        ("nunca después de las 9 del 3 del mes de mayo", "3 del mes de mayo", "XXXX-05-03"),
        ("nunca antes de las 9:30 del 15 del mes de agosto", "15 del mes de agosto", "XXXX-08-15"),
        ("nunca antes de las 9 del 3 del mes de febrero de 2025", "3 del mes de febrero de 2025", "2025-02-03"),
        ("nunca antes de las 9 del 29 del mes de febrero de 2024", "29 del mes de febrero de 2024", "2024-02-29"),
    ] {
        let want = [row(surface, value)];
        assert_eq!(plan(text).0, want, "{text}");
        assert_eq!(document(text), want, "{text}");
    }
}

#[test]
fn the_day_of_a_described_month_stands_after_a_barred_hour() {
    for (text, value, month, month_value) in [
        ("nunca antes de las 9 del 3 del muy próximo mes", "2026-08-03", "próximo mes", "2026-08"),
        ("nunca antes de las 9 del 3 del ya pasado mes", "2026-06-03", "pasado mes", "2026-06"),
        ("nunca antes de las 9 del 3 del caluroso mes de agosto", "XXXX-08-03", "agosto", "XXXX-08"),
        ("nunca antes de las 9 del 3 del muy lejano mes de mayo de 2025", "2025-05-03", "mayo de 2025", "2025-05"),
        // A day the month lacks is the day of an open month.
        ("nunca antes de las 9 del 31 del ya pasado mes", "XXXX-XX-31", "pasado mes", "2026-06"),
    ] {
        let day = text.split(' ').nth(6).unwrap();
        let want = [row(day, value), row(month, month_value)];
        assert_eq!(plan(text).0, want, "{text}");
        assert_eq!(document(text), want, "{text}");
    }
}

#[test]
fn a_barred_hour_reads_no_bound_before_a_described_period() {
    for text in [
        "nunca antes de las 9 del 3 del mes de mayo",
        "nunca antes de las 9 del 3 del caluroso mes de agosto",
        "nunca antes de las 9 del 3 de la muy próxima semana",
        "nunca antes de las 9 del 3 del muy próximo año",
        "nunca después de las 20 del 15 del muy próximo mes",
    ] {
        for (surface, value) in document(text) {
            assert!(!surface.contains('9') && !surface.contains("20") && !value.contains('T'), "{text}: {surface}");
        }
        assert!(plan(text).1.starts_with("nunca"), "{text}");
    }
    // A day counted in a described week or year is no day of the month,
    // as with the plain `de la próxima semana`.
    assert_eq!(document("nunca antes de las 9 del 3 de la muy próxima semana"), [row("próxima semana", "2026-W30")]);
    // `no antes de` states its bound, with the day of the named month.
    let (rows, free) = plan("no antes de las 9 del 3 del mes de mayo");
    assert_eq!((rows.len(), free.as_str()), (1, ""));
    assert_eq!(rows[0].0, "no antes de las 9 del 3 del mes de mayo");
}
