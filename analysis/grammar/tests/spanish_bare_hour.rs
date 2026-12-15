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
        "a las dos zona",
        "a las dos zona horaria",
        "a las dos y media zona horaria",
        "a las dos zona horaria del Atlántico",
        "a las dos zona horaria del Pacifico",
        "A LAS DOS NIÑAS",
        "Se lo entregó a las dos empresas.",
        "a las 2\u{a0}organizaciones",
        "a las\u{a0}2 personas",
        "a las 2\u{202f}personas",
        "a las 3 por ciento",
        "a las 3%",
        "a la una persona",
        "a la 1 persona",
        "Se lo di a la una persona",
        "A LA UNA PERSONA",
        "a las dos pa\u{0301}ginas",
        "a las dos nin\u{0303}as",
        "a la una pa\u{0301}gina",
        "A LAS DOS PA\u{0301}GINAS",
        "a las 10 reuniones",
        "a las dos oficinas",
        "a las 3 casas",
        "a las dos escuelas",
        "a las 2 tareas",
        "a las 0 personas",
        "a las 00 personas",
        "a los dos personas",
        "los dos personas",
        "el 2 personas",
        "a el dos personas",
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
        ("a las 2 zona horaria del Pacífico", "2 zona horaria del Pacífico", "T02-08:00"),
        ("a las dos y media zona horaria del Pacífico", "dos y media zona horaria del Pacífico", "T02:30-08:00"),
        (
            "a las dos y treinta y cinco zona horaria del Pacífico",
            "dos y treinta y cinco zona horaria del Pacífico",
            "T02:35-08:00",
        ),
        ("a las dos menos diez zona horaria del Pacífico", "dos menos diez zona horaria del Pacífico", "T01:50-08:00"),
        ("a las dos EST", "dos EST", "T02-05:00"),
        ("a las 2:00 personas", "2:00", "T02:00"),
        ("a las 2.00 personas", "2.00", "T02:00"),
        ("a las 14.45 personas", "14.45", "T14:45"),
        ("A las dos, personas salen.", "dos", "T02"),
        ("A las dos. Personas llegaron.", "dos", "T02"),
        ("a las 2. personas", "2", "T02"),
        ("a las dos,personas", "dos", "T02"),
        ("a las dos llamas", "dos", "T02"),
        ("a las tres sales", "tres", "T03"),
        ("a las dos gatas", "dos", "T02"),
        ("a las dos EST personas", "dos EST", "T02-05:00"),
        ("a las 2 UTC+2 personas", "2 UTC+2", "T02+02:00"),
        ("a la una", "una", "T01"),
        ("a la una en punto", "una en punto", "T01"),
        ("a la una de la tarde", "una de la tarde", "T13"),
        ("a la una puedes llamarme", "una", "T01"),
        ("a las 10 reunión de equipo", "10", "T10"),
        ("a las 9 oficina", "9", "T09"),
        ("a las 8 escuela", "8", "T08"),
        ("a la una reunión", "una", "T01"),
        ("a la 1 reunión", "1", "T01"),
        ("a la una oficina", "una", "T01"),
        ("a la una escuela", "una", "T01"),
        ("a la una tarea", "una", "T01"),
        ("a la una casa", "una", "T01"),
        ("a las 10 y media reunión", "10 y media", "T10:30"),
        ("a la una y media reunión", "una y media", "T01:30"),
        ("a las diez menos diez reunión", "diez menos diez", "T09:50"),
        ("a las 10 cita con Ana", "10", "T10"),
        ("a las dos persona", "dos", "T02"),
        ("a la una personas", "una", "T01"),
        ("a las 1 personas", "1", "T01"),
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
    for (text, span, kind, timex) in [
        ("a las 3 con ana", "3", TimeKind::Time, "T03"),
        ("reunión a las 3 con ana", "3", TimeKind::Time, "T03"),
        ("a las 3 para la reunión", "3", TimeKind::Time, "T03"),
        ("a las 3 porque", "3", TimeKind::Time, "T03"),
        ("a las 15 pm", "15", TimeKind::Time, "T15"),
        ("a las 15 p. m.", "15", TimeKind::Time, "T15"),
        ("a la una con Ana", "una", TimeKind::Time, "T01"),
        ("a las tres nos vemos", "tres", TimeKind::Time, "T03"),
        ("a las tres salimos", "tres", TimeKind::Time, "T03"),
        ("a las 3 nosotros vamos", "3", TimeKind::Time, "T03"),
        ("a las tres puedes llamarme", "tres", TimeKind::Time, "T03"),
        ("a las tres tienes que salir", "tres", TimeKind::Time, "T03"),
        ("a las 3 vas a la oficina", "3", TimeKind::Time, "T03"),
        ("a las tres llegas a casa", "tres", TimeKind::Time, "T03"),
        ("a las tres sales del trabajo", "tres", TimeKind::Time, "T03"),
        ("a las 3 debes estar allí", "3", TimeKind::Time, "T03"),
        ("a las 3 vienes a buscarme", "3", TimeKind::Time, "T03"),
        ("a las 3 llamas a Ana", "3", TimeKind::Time, "T03"),
        ("a las 3 preguntas por Ana", "3", TimeKind::Time, "T03"),
        ("a las tres podrás entrar", "tres", TimeKind::Time, "T03"),
        ("a las 3 llegáis al hotel", "3", TimeKind::Time, "T03"),
        ("a las 3 llegan", "3", TimeKind::Time, "T03"),
        ("a las 3 antes de comer", "3", TimeKind::Time, "T03"),
        ("a las 3 más tarde", "3", TimeKind::Time, "T03"),
        ("a las tres después", "tres", TimeKind::Time, "T03"),
        ("mañana a las 10 reunión con Ana", "mañana a las 10", TimeKind::DateTime, "2026-07-15T10"),
        ("lunes a las 3 reunión", "lunes a las 3", TimeKind::DateTime, "XXXX-WXX-1T03"),
        ("hoy a las 5 casa de Ana", "hoy a las 5", TimeKind::DateTime, "2026-07-14T05"),
        ("hoy a la una reunión", "hoy a la una", TimeKind::DateTime, "2026-07-14T01"),
        ("hoy a la 1 reunión", "hoy a la 1", TimeKind::DateTime, "2026-07-14T01"),
        ("hoy a las dos persona", "hoy a las dos", TimeKind::DateTime, "2026-07-14T02"),
        ("hoy a la una personas", "hoy a la una", TimeKind::DateTime, "2026-07-14T01"),
    ] {
        let times = annotator.find(text, ViewId::SOURCE, reference);
        let rows: Vec<_> =
            times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
        assert_eq!(rows, [(span, kind, timex)], "{text}");
    }

    let text = "Martes: a las 9 reunión, a las 11 tarea";
    let times = annotator.find(text, ViewId::SOURCE, reference);
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(
        rows,
        [("Martes", TimeKind::Date, "XXXX-WXX-2"), ("9", TimeKind::Time, "T09"), ("11", TimeKind::Time, "T11"),]
    );

    let text = "a las 3 cada día";
    let times = annotator.find(text, ViewId::SOURCE, reference);
    let rows: Vec<_> =
        times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).kind, times.get(i).timex)).collect();
    assert_eq!(rows, [("3", TimeKind::Time, "T03"), ("cada día", TimeKind::Set, "P1D")]);
}

fn rows(text: &str) -> Vec<(String, TimeKind, String)> {
    let reference = turbo_analysis_layers::DateTime::parse("2026-07-14T12:00");
    let annotator = TimeAnnotator::spanish().with_time_zones(Region::Unspecified);
    let times = annotator.find(text, ViewId::SOURCE, reference);
    times
        .spans
        .iter()
        .map(|(i, s)| (text[s.range()].to_owned(), times.get(i).kind, times.get(i).timex.to_owned()))
        .collect()
}

/// A date, a part of the day, or a set in front of the hour must not keep
/// the clock when the number counts a known noun. The hour stays when the
/// next word is not that noun, and an explicit clock stays either way.
#[test]
fn a_counted_noun_does_not_attach_a_bare_hour_to_a_date() {
    for (with_noun, alone) in [
        ("hoy a las dos personas", "hoy"),
        ("hoy a las 2 personas", "hoy"),
        ("hoy a la una persona", "hoy"),
        ("mañana a las 3 niñas", "mañana"),
        ("mañana a las 10 reuniones con Ana", "mañana"),
        ("hoy a las 5 casas de Ana", "hoy"),
        ("el lunes a las dos empresas", "el lunes"),
        ("hoy a las 3%", "hoy"),
        ("hoy a las 3 por ciento", "hoy"),
        ("esta tarde a las dos personas", "esta tarde"),
        ("cada día a las 2 personas", "cada día"),
        ("lunes a las dos personas", "lunes"),
        ("hoy alrededor de las dos personas", "hoy"),
        ("el lunes alrededor de las dos personas", "el lunes"),
        ("hoy cerca de las dos personas", "hoy"),
    ] {
        assert_eq!(rows(with_noun), rows(alone), "{with_noun}");
    }
    assert_eq!(rows("hoy a las dos"), [("hoy a las dos".to_owned(), TimeKind::DateTime, "2026-07-14T02".to_owned())]);
    assert_eq!(
        rows("hoy a las dos puedes llamarme"),
        [("hoy a las dos".to_owned(), TimeKind::DateTime, "2026-07-14T02".to_owned())]
    );
    assert_eq!(
        rows("hoy a las 2:00 personas"),
        [("hoy a las 2:00".to_owned(), TimeKind::DateTime, "2026-07-14T02:00".to_owned())]
    );
    assert_eq!(
        rows("hoy a las 14.45 personas"),
        [("hoy a las 14.45".to_owned(), TimeKind::DateTime, "2026-07-14T14:45".to_owned())]
    );
    assert_eq!(
        rows("hoy a las 2 EST personas"),
        [("hoy a las 2 EST".to_owned(), TimeKind::DateTime, "2026-07-14T02-05:00".to_owned())]
    );
    assert_eq!(rows("alrededor de las dos personas"), Vec::<(String, TimeKind, String)>::new());
    assert_eq!(rows("cerca de las dos personas"), Vec::<(String, TimeKind, String)>::new());
    assert_eq!(
        rows("hoy alrededor de las 14.45 personas"),
        [("hoy alrededor de las 14.45".to_owned(), TimeKind::DateTime, "2026-07-14T14:45".to_owned())]
    );
    assert_eq!(rows("a las dos personas a las tres"), [("tres".to_owned(), TimeKind::Time, "T03".to_owned())]);
    assert_eq!(
        rows("hoy a las dos personas a las tres"),
        [
            ("hoy".to_owned(), TimeKind::Date, "2026-07-14".to_owned()),
            ("tres".to_owned(), TimeKind::Time, "T03".to_owned()),
        ]
    );
}

#[test]
fn counted_compounds_and_ranges_emit_neither_a_clock_nor_a_partial_bound() {
    let reader = TimeAnnotator::spanish();
    let reference = turbo_analysis_layers::DateTime::parse("2026-07-14T12:00");
    let rows = |text: &str| {
        let times = reader.find(text, ViewId::SOURCE, reference);
        times.spans.iter().map(|(i, s)| (text[s.range()].to_owned(), times.get(i).timex.to_owned())).collect::<Vec<_>>()
    };
    let mut leaks = Vec::new();
    for text in [
        "a las dos y media personas",
        "a las dos y cuarto personas",
        "a las dos y veinte personas",
        "a las dos y treinta y cinco personas",
        "a las dos menos veintidós personas",
        "a las dos y media\u{a0}personas",
        "a las dos menos diez personas",
        "a las dos menos cuarto personas",
        "entre las 9 y las 14 personas",
        "desde las 2 hasta las 3 personas",
        "entre las 2 y las 3 personas",
        "entre las dos y las tres personas",
        "de las 2 a las 3 personas",
        "entre las dos y las tres y media personas",
        "de las 2 a las 3 y cuarto personas",
        "de la una a las tres personas",
        "entre la una y las tres personas",
        "entre las 9 y las 14 reuniones",
        "a la una y media persona",
        "hasta las tres familias",
        "desde las cuatro personas",
    ] {
        let found = rows(text);
        if !found.is_empty() {
            leaks.push((text, found));
        }
    }
    assert!(leaks.is_empty(), "{leaks:?}");
    for anchor in ["hoy", "cada día", "mañana por la tarde"] {
        let alone = rows(anchor);
        assert!(!alone.is_empty());
        assert_eq!(rows(&format!("{anchor} a las dos y media personas")), alone, "{anchor}");
    }
    for phrase in ["a las dos y media", "a las dos menos diez", "entre las 2 y las 3", "desde las 2 hasta las 3"] {
        let plain = rows(phrase);
        assert!(!plain.is_empty(), "{phrase}");
        assert_eq!(rows(&format!("{phrase}, personas")), plain);
    }
    for (range, noun) in
        [("entre las 9 y las 11", "reunión"), ("de la una a las tres", "reunión"), ("entre las 2 y las 3", "persona")]
    {
        let plain = rows(range);
        assert!(!plain.is_empty(), "{range}");
        assert_eq!(rows(&format!("{range} {noun}")), plain, "{range} {noun}");
    }
    for explicit in ["entre las 9 y las 14.45", "desde las 2 hasta las 3:00"] {
        let plain = rows(explicit);
        assert!(!plain.is_empty(), "{explicit}");
        assert_eq!(rows(&format!("{explicit} personas")), plain);
    }
}
