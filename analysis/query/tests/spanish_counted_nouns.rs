//! A counted noun after a Spanish bare hour is not a clock in a query.
//! The window has to show the grammar the next word, or `hoy a las 2
//! personas` is still 02:00. An explicit clock and a noun that is not on
//! the list stay times. Punctuation between the hour and the noun keeps
//! the hour.

use turbo_query::{Date, OnePassQueryAnalyzer, StructuredFilterPayload};

fn surfaces(analyzer: &OnePassQueryAnalyzer, query: &str) -> Vec<String> {
    let plan = analyzer.analyze(query).unwrap();
    plan.filters
        .iter()
        .filter(|f| matches!(f.payload, StructuredFilterPayload::Temporal(_)))
        .map(|f| f.surface.clone())
        .collect()
}

#[test]
fn a_query_counted_noun_does_not_keep_the_bare_hour() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    let same = |with_noun: &str, alone: &str| {
        assert_eq!(surfaces(&analyzer, with_noun), surfaces(&analyzer, alone), "{with_noun}");
    };
    same("hoy a las 2 personas", "hoy");
    same("hoy a la 1 persona", "hoy");
    same("lunes a las 2 personas", "lunes");
    same("lunes a las dos personas", "lunes");
    same("mañana a las 3 niñas", "mañana");
    same("a las 2 personas", "personas");
    same("cita a las 2 empresas", "cita");
    same("hoy a las dos y media personas", "hoy");
    same("lunes a las dos menos diez personas", "lunes");
    same("lunes a las dos y treinta y cinco personas", "lunes");
    same("entre las 9 y las 14 personas", "personas");
    same("desde las 2 hasta las 3 personas", "personas");
    // With a day in front the window opens and stops inside the range.
    same("hoy entre las 2 y las 3 personas", "hoy");
    same("hoy de las 2 a las 3 personas", "hoy");
    same("mañana desde las 2 hasta las 3 personas", "mañana");
    same("desde las 2 a las 3 personas", "personas");
    same("hoy a las 3%", "hoy");
    same("hoy a las 3 por ciento", "hoy");

    let keeps_clock = |query: &str| {
        let got = surfaces(&analyzer, query);
        assert!(got.iter().any(|s| s.contains("las") || s.contains(':') || s.contains('.')), "{query}: {got:?}");
    };
    keeps_clock("hoy a las 2");
    keeps_clock("lunes a las dos");
    for phrase in ["lunes a las dos menos diez", "lunes a las dos y treinta y cinco"] {
        assert_eq!(surfaces(&analyzer, phrase), [phrase]);
        assert_eq!(surfaces(&analyzer, &format!("{phrase}, personas")), [phrase]);
    }
    keeps_clock("lunes a las dos puedes llamarme");
    keeps_clock("hoy a las 2 puedes llamarme");
    keeps_clock("hoy a las 2 gatas");
    keeps_clock("hoy a las 2 llamas");
    keeps_clock("lunes a las 2:00 personas");
    keeps_clock("hoy a las 14.45 personas");
    keeps_clock("hoy a las 2, personas");
    keeps_clock("lunes a las 2 EST");
    assert_eq!(surfaces(&analyzer, "hoy entre las 2 y las 3"), ["hoy entre las 2 y las 3"]);

    assert_eq!(surfaces(&analyzer, "lunes > las 3 personas"), surfaces(&analyzer, "lunes"));
}
