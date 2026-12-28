//! A listed adjective between a Spanish bare hour and a counted noun
//! leaves the count a count: `a las dos buenas personas` names two
//! people, as `a las dos personas` does. A verb in the same place starts
//! a clause, so `a las tres tienes personas` keeps its clock.

use turbo_analysis::ViewId;
use turbo_analysis_layers::{DateTime, TimeKind};
use turbo_grammar::TimeAnnotator;

fn mentions(text: &str) -> Vec<(String, TimeKind, String)> {
    let times = TimeAnnotator::spanish().find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T12:00"));
    times
        .spans
        .iter()
        .map(|(ix, span)| {
            let time = times.get(ix);
            (text[span.range()].to_owned(), time.kind, time.timex.to_owned())
        })
        .collect()
}

#[test]
fn an_adjective_before_the_counted_noun_is_no_clock() {
    for text in [
        "a las dos buenas personas",
        "a las 2 buenas personas",
        "las dos buenas personas",
        "dio de comer a las dos buenas personas",
        "a las dos primeras personas",
        "a las dos mismas personas",
        "a las dos nuevas empresas",
        "a las tres grandes ciudades",
        "a las tres mejores opciones",
        "a las dos pequeñas cajas",
        "a las dos pequen\u{0303}as cajas",
        "a las dos jóvenes estudiantes",
        "a las dos jo\u{0301}venes estudiantes",
        "a las dos únicas opciones",
        "a las cuatro viejas amigas",
        "a las cinco malas fotos",
        "a las seis principales instituciones",
        "a las dos BUENAS personas",
        "A LAS DOS BUENAS PERSONAS",
        "a las dos buenas personas llegaron",
        "Se lo entregó a las dos nuevas empresas.",
        // Up to three adjectives.
        "a las dos primeras buenas personas",
        "a las tres primeras grandes ciudades",
        "a las tres primeras grandes nuevas ciudades",
        // After the minutes, as `a las dos y media personas`.
        "a las dos y media buenas personas",
        "a las dos menos diez buenas personas",
        // Each bound of a range, as `entre las 2 y las 3 personas`.
        "entre las 2 y las 3 buenas personas",
        "> las 3 buenas personas",
    ] {
        assert_eq!(mentions(text), [], "{text}");
    }
}

#[test]
fn a_day_before_the_count_stands_alone() {
    for (text, day, timex) in [
        ("hoy a las dos buenas personas", "hoy", "2026-07-14"),
        ("hoy a las dos nuevas tiendas", "hoy", "2026-07-14"),
        ("mañana a las cinco pequeñas tareas", "mañana", "2026-07-15"),
        ("el lunes a las 3 buenas personas", "lunes", "XXXX-WXX-1"),
    ] {
        assert_eq!(mentions(text), [(day.to_owned(), TimeKind::Date, timex.to_owned())], "{text}");
    }
}

#[test]
fn a_verb_or_an_unlisted_word_keeps_the_clock() {
    for (text, hour, timex) in [
        // A verb after the clock starts a clause.
        ("a las tres tienes personas", "tres", "T03"),
        ("a las tres necesitas sillas", "tres", "T03"),
        ("a las tres necesitas buenas sillas", "tres", "T03"),
        ("a las tres puedes llamarme", "tres", "T03"),
        ("a las dos llamas personas", "dos", "T02"),
        // Adjective forms that are also verb forms stay out of the list.
        ("a las tres ultimas tareas", "tres", "T03"),
        ("a las dos últimas veces", "dos", "T02"),
        ("a las dos cortas tareas", "dos", "T02"),
        ("a las dos varias cosas", "dos", "T02"),
        // The adjective alone, or before a noun that is not counted.
        ("a las dos buenas", "dos", "T02"),
        ("a las dos buenas tardes", "dos", "T02"),
        ("a las dos buenas gatas", "dos", "T02"),
        // Punctuation, `y` or a line break in the run ends it.
        ("a las dos buenas, personas", "dos", "T02"),
        ("a las dos grandes y buenas personas", "dos", "T02"),
        ("a las dos buenas\npersonas", "dos", "T02"),
        // More than three adjectives is no count.
        ("a las dos buenas buenas buenas buenas personas", "dos", "T02"),
        // `la una` and `las` with the hour one do not agree with a plural.
        ("a la una buenas personas", "una", "T01"),
        ("a la una buena persona", "una", "T01"),
        ("a las una buenas personas", "una", "T01"),
    ] {
        assert_eq!(mentions(text), [(hour.to_owned(), TimeKind::Time, timex.to_owned())], "{text}");
    }
    assert_eq!(
        mentions("hoy a las tres tienes personas"),
        [("hoy a las tres".to_owned(), TimeKind::DateTime, "2026-07-14T03".to_owned())],
    );
}
