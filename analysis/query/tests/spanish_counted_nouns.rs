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
    same("hoy a las 2 reuniones", "hoy");
    same("lunes a las 3 oficinas", "lunes");
    same("hoy entre las 2 y las 3 reuniones", "hoy");
    same("hoy de la una a las 3 personas", "hoy");
    same("hoy a las 3%", "hoy");
    same("hoy a las 3 por ciento", "hoy");
    assert_eq!(surfaces(&analyzer, "hoy a las 3 por favor"), surfaces(&analyzer, "hoy a las 3"));
    // A listed adjective before the noun leaves the count a count.
    same("hoy a las dos buenas personas", "hoy");
    same("hoy a las 2 buenas personas", "hoy");
    same("a las dos buenas personas", "personas");
    same("a las dos primeras personas", "personas");
    same("a las tres grandes ciudades", "ciudades");
    same("a las dos pequeñas cajas", "cajas");
    same("a las dos pequen\u{0303}as cajas", "cajas");
    same("a las dos jo\u{0301}venes estudiantes", "estudiantes");
    same("a las dos BUENAS personas", "personas");
    same("lunes a las 3 nuevas tiendas", "lunes");
    same("mañana a las cinco pequeñas tareas", "mañana");
    same("a las dos primeras buenas personas", "personas");
    same("a las tres primeras grandes nuevas ciudades", "ciudades");
    same("hoy a las dos y media buenas personas", "hoy");
    same("lunes a las dos menos diez buenas personas", "lunes");
    same("entre las 2 y las 3 buenas personas", "personas");
    same("hoy entre las 2 y las 3 buenas personas", "hoy");

    let keeps_clock = |query: &str| {
        let got = surfaces(&analyzer, query);
        assert!(
            got.iter().any(|s| s.contains("las") || s.contains("la ") || s.contains(':') || s.contains('.')),
            "{query}: {got:?}"
        );
    };
    keeps_clock("hoy a las 2");
    keeps_clock("lunes a las dos");
    for phrase in ["lunes a las dos menos diez", "lunes a las dos y treinta y cinco"] {
        assert_eq!(surfaces(&analyzer, phrase), [phrase]);
        assert_eq!(surfaces(&analyzer, &format!("{phrase}, personas")), [phrase]);
    }
    keeps_clock("lunes a las dos puedes llamarme");
    // A verb between the hour and the noun starts a clause, and an
    // adjective form that is also a verb form is not listed.
    for query in [
        "a las tres tienes personas",
        "hoy a las tres tienes personas",
        "a las tres necesitas sillas",
        "a las tres necesitas buenas sillas",
        "a las tres ultimas tareas",
        "a las dos últimas veces",
        "a las dos buenas",
        "a las dos buenas tardes",
        "a las dos buenas, personas",
        "a las dos grandes y buenas personas",
        "a las dos buenas buenas buenas buenas personas",
        "a la una buenas personas",
    ] {
        let plan = analyzer.analyze(query).unwrap();
        let clocks: Vec<_> = plan
            .filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(time) => Some((f.surface.as_str(), time.start_epoch_seconds)),
                _ => None,
            })
            .collect();
        let want = match query {
            "hoy a las tres tienes personas" => ("hoy a las tres", Some(1_783_998_000)),
            q if q.contains("tres") => ("tres", Some(10_800)),
            q if q.contains("una") => ("una", Some(3_600)),
            _ => ("dos", Some(7_200)),
        };
        assert_eq!(clocks, [want], "{query}");
    }
    keeps_clock("hoy a las 2 puedes llamarme");
    keeps_clock("hoy a las 2 gatas");
    keeps_clock("hoy a las 2 llamas");
    keeps_clock("mañana a las 10 reunión con Ana");
    keeps_clock("lunes a las 3 reunión");
    keeps_clock("hoy a las 5 casa de Ana");
    keeps_clock("lunes a la una reunión");
    keeps_clock("hoy a la 1 reunión");
    keeps_clock("lunes a las dos persona");
    keeps_clock("lunes a la una personas");
    keeps_clock("hoy a las 10 y media reunión");
    keeps_clock("lunes a las 10 y media reunión");
    assert_eq!(surfaces(&analyzer, "Martes: a las 9 reunión, a las 11 tarea"), ["Martes", "9", "11"]);
    keeps_clock("lunes a las 2:00 personas");
    keeps_clock("hoy a las 14.45 personas");
    keeps_clock("hoy a las 2, personas");
    keeps_clock("lunes a las 2 EST");
    assert_eq!(surfaces(&analyzer, "hoy entre las 2 y las 3"), ["hoy entre las 2 y las 3"]);
    assert_eq!(surfaces(&analyzer, "hoy entre las 2 y las 3 reunión"), ["hoy entre las 2 y las 3"]);

    assert_eq!(surfaces(&analyzer, "lunes > las 3 personas"), surfaces(&analyzer, "lunes"));
}

/// The full zone name after a bare hour or spelled minutes keeps the
/// clock the document grammar reads. A `zona` that does not complete
/// that name counts as it does without the name.
#[test]
fn a_full_zone_name_after_a_bare_hour_keeps_the_clock() {
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    for (with_zone, plain) in [
        ("lunes a las dos zona horaria del Pacífico", "lunes a las dos"),
        ("lunes a las 2 zona horaria del Pacífico", "lunes a las 2"),
        ("lunes a las dos y media zona horaria del Pacífico", "lunes a las dos y media"),
        ("lunes a las dos y treinta y cinco zona horaria del Pacífico", "lunes a las dos y treinta y cinco"),
        ("lunes a las dos menos diez zona horaria del Pacífico", "lunes a las dos menos diez"),
        ("lunes a la una zona horaria del Pacífico", "lunes a la una"),
        ("hoy a las dos zona horaria del Pacífico", "hoy a las dos"),
        ("hoy a las dos y media zona horaria del Pacífico", "hoy a las dos y media"),
        ("hoy a la una zona horaria del Pacífico", "hoy a la una"),
        ("lunes entre las dos y las tres zona horaria del Pacífico", "lunes entre las dos y las tres"),
        ("lunes > las tres y media zona horaria del Pacífico", "lunes > las tres y media"),
        ("nueve y media zona horaria del Pacífico", "nueve y media"),
    ] {
        let plain_surfaces = surfaces(&analyzer, plain);
        assert!(
            plain_surfaces.iter().any(|s| s.contains("las") || s.contains("la ") || s.contains("media")),
            "{plain}"
        );
        assert_eq!(surfaces(&analyzer, with_zone), plain_surfaces, "{with_zone}");
    }
    for (unrelated, alone) in [
        ("lunes a las dos zona horaria", "lunes"),
        ("lunes a las dos zona norte", "lunes"),
        ("lunes a las dos zonas del norte", "lunes"),
        ("lunes a las dos zona de juegos", "lunes"),
        ("lunes a las dos zona horaria del Atlántico", "lunes"),
        ("lunes a las dos zona horaria del Pacifico", "lunes"),
        ("lunes a las dos y media zona horaria", "lunes"),
        ("hoy a las dos zona norte", "hoy"),
    ] {
        assert_eq!(surfaces(&analyzer, unrelated), surfaces(&analyzer, alone), "{unrelated}");
    }
}

/// Only a bare hour is taken back by a counted noun or a percentage. A
/// written clock after a day and a sign stays one bound over the day with a
/// noun, `por favor` or `%` after it, as it does with nothing after it.
#[test]
fn a_written_clock_before_a_counted_noun_keeps_its_day_and_sign() {
    use turbo_query::QueryComparisonOp::{self, Gt, Lt, Range};
    let analyzer = OnePassQueryAnalyzer::builder()
        .with_reference_date(Date::new(2026, 7, 14).unwrap())
        .with_default_language("es")
        .build()
        .unwrap();
    type Row = (String, QueryComparisonOp, String, Option<i64>, Option<i64>);
    let rows = |query: &str| -> Vec<Row> {
        let plan = analyzer.analyze(query).unwrap();
        plan.filters
            .iter()
            .filter_map(|f| match &f.payload {
                StructuredFilterPayload::Temporal(t) => Some((
                    f.surface.clone(),
                    f.comparison,
                    t.value_text.clone(),
                    t.start_epoch_seconds,
                    t.end_epoch_seconds,
                )),
                _ => None,
            })
            .collect()
    };
    // Monday 2026-07-20 at 15:00 and at 03:00, and that Monday's bounds.
    let (three_pm, three_am) = (Some(1_784_559_600), Some(1_784_516_400));
    let monday = ("lunes".to_string(), Range, "XXXX-WXX-1".to_string(), Some(1_784_505_600), Some(1_784_592_000));
    for (written, timex) in [
        ("lunes > las 15:00", "XXXX-WXX-1T15:00"),
        ("lunes > las 3 pm", "XXXX-WXX-1T15"),
        ("lunes > las 15h", "XXXX-WXX-1T15"),
        ("lunes > las 3 de la tarde", "XXXX-WXX-1T15"),
    ] {
        let want = [(written.to_string(), Gt, timex.to_string(), three_pm, None)];
        for tail in ["", " personas", " por favor", " % de descuento"] {
            assert_eq!(rows(&format!("{written}{tail}")), want, "{written}{tail}");
        }
    }
    // A bare hour is still counted by the noun or the percentage after it.
    assert_eq!(
        rows("lunes antes de las 3"),
        [("lunes antes de las 3".to_string(), Lt, "XXXX-WXX-1T03".to_string(), None, three_am)]
    );
    for counted in [
        "lunes > las 3 personas",
        "lunes antes de las 3 personas",
        "lunes > las 3 %",
        "lunes antes de las 3 %",
        "lunes antes de las dos %",
    ] {
        assert_eq!(rows(counted), std::slice::from_ref(&monday), "{counted}");
    }
}
