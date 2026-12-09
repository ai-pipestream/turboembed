use turbo_analysis::ViewId;
use turbo_analysis_layers::TimeKind;
use turbo_grammar::TimeAnnotator;
use turbo_grammar::time::zone::Region;

#[test]
fn a_number_before_a_counted_noun_is_no_clock() {
    let annotator = TimeAnnotator::spanish();
    for text in [
        "a las dos personas",
        "dio de comer a las dos personas",
        "a las 2 personas",
        "a las 3 familias",
        "a las dos amigas",
        "a las 3 pacientes",
        "a las cuatro mujeres",
        "a las 5 habitaciones",
        "a las 2 páginas",
        "a las dos centrales",
        "a las dos manos",
        "a las dos motos",
        "a las dos zonas del norte",
        "a las dos zona norte",
        "A LAS DOS NIÑAS",
        "Se lo entregó a las dos empresas.",
        "a las 2\u{a0}organizaciones",
        "a las 3 por ciento",
        "a las 3%",
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        assert!(times.kind.is_empty(), "{text}: {:?}", times.kind);
    }
}

#[test]
fn bare_hours_keep_clock_endings_and_explicit_times() {
    let annotator = TimeAnnotator::spanish().with_time_zones(Region::Unspecified);
    for (text, span, timex) in [
        ("a las dos", "dos", "T02"),
        ("a las dos.", "dos", "T02"),
        ("¿A las 2?", "2", "T02"),
        ("A las dos, salimos.", "dos", "T02"),
        ("a las dos de la tarde", "dos de la tarde", "T14"),
        ("a las dos y media", "dos y media", "T02:30"),
        ("a las dos menos cuarto", "dos menos cuarto", "T01:45"),
        ("a las dos en punto", "dos en punto", "T02"),
        ("a las 14 en Madrid", "14", "T14"),
        ("a las 14.45 llegaron", "14.45", "T14:45"),
        ("a las 2 UTC+2", "2 UTC+2", "T02+02:00"),
        ("a las dos zona horaria del Pacífico", "dos zona horaria del Pacífico", "T02-08:00"),
        ("a las dos EST", "dos EST", "T02-05:00"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, None);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(span, TimeKind::Time, timex)], "{text}");
    }
}

#[test]
fn a_new_phrase_after_a_clock_keeps_the_hour() {
    let annotator = TimeAnnotator::spanish();
    let reference = turbo_analysis_layers::DateTime::parse("2026-07-14T12:00");
    for (text, span, timex) in [
        ("a las 3 con ana", "3", "T03"),
        ("reunión a las 3 con ana", "3", "T03"),
        ("a las 3 para la reunión", "3", "T03"),
        ("a las 3 porque", "3", "T03"),
        ("a las 15 pm", "15", "T15"),
        ("a las 15 p. m.", "15", "T15"),
        ("a la una con Ana", "una", "T01"),
        ("a las tres nos vemos", "tres", "T03"),
        ("a las tres salimos", "tres", "T03"),
        ("a las 3 nosotros vamos", "3", "T03"),
        ("a las tres puedes llamarme", "tres", "T03"),
        ("a las tres tienes que salir", "tres", "T03"),
        ("a las 3 vas a la oficina", "3", "T03"),
        ("a las tres llegas a casa", "tres", "T03"),
        ("a las tres sales del trabajo", "tres", "T03"),
        ("a las 3 debes estar allí", "3", "T03"),
        ("a las 3 vienes a buscarme", "3", "T03"),
        ("a las 3 llamas a Ana", "3", "T03"),
        ("a las 3 preguntas por Ana", "3", "T03"),
        ("a las tres podrás entrar", "tres", "T03"),
        ("a las 3 llegáis al hotel", "3", "T03"),
        ("a las 3 llegan", "3", "T03"),
        ("a las 3 antes de comer", "3", "T03"),
        ("a las 3 más tarde", "3", "T03"),
        ("a las tres después", "tres", "T03"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(span, TimeKind::Time, timex)], "{text}");
    }

    let text = "a las 3 cada día";
    let times = annotator.find(text, ViewId::SOURCE, reference);
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(rows, [("3", TimeKind::Time, "T03"), ("cada día", TimeKind::Set, "P1D")]);
}
