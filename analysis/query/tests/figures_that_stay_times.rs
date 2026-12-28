//! Figures that stay times beside the amounts of
//! `figures_that_are_no_times` (#4959). A day after a move cue with its
//! article (`después del 15`, `antes del 20`) is the day whatever word
//! follows, since a counted noun cannot follow the singular article; only
//! an amount, a clock or a length after it takes the number. An hour with
//! glued minutes after `las` keeps its clock before `antes de`, which
//! opens a new phrase as `después de` does. `en punto` and `en adelante`
//! after a dotted figure say a clock in so many words. Each row is held
//! in both query APIs and in the document annotator. Reference:
//! 2026-07-14.

include!("support/three_paths.rs");

/// Any ordinary word, or a bracket, after the day with its article
/// leaves the move counting from that day. A bracket or a colon ends the
/// phrase without the article too.
#[test]
fn a_day_with_its_article_stands_before_any_word() {
    check(
        "es",
        &[
            // The place is a filter of its own, which this harness shows as `?`.
            (
                "9 días después del 15 en madrid",
                (&["9 días después del 15|Range|2026-07-24", "madrid|Eq|?"], ""),
                (&["9 días después del 15|2026-07-24", "madrid|?"], ""),
                &["9 días después del 15|None|2026-07-24"],
            ),
            (
                "9 días después del 15 en casa",
                (&["9 días después del 15|Range|2026-07-24"], "casa"),
                (&["9 días después del 15|2026-07-24"], "casa"),
                &["9 días después del 15|None|2026-07-24"],
            ),
            (
                "pagos 3 días después del 15 pendientes",
                (&["3 días después del 15|Range|2026-07-18"], "pagos pendientes"),
                (&["3 días después del 15|2026-07-18"], "pagos pendientes"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "vence 30 días después del 15 si no paga",
                (&["30 días después del 15|Range|2026-08-14"], "vence si no paga"),
                (&["30 días después del 15|2026-08-14"], "vence si no paga"),
                &["30 días después del 15|None|2026-08-14"],
            ),
            (
                "una semana después del 15 (festivo)",
                (&["una semana después del 15|Range|2026-07-22"], "festivo"),
                (&["una semana después del 15|2026-07-22"], "festivo"),
                &["una semana después del 15|None|2026-07-22"],
            ),
            (
                "entrega 10 días después del 5 sin falta",
                (&["10 días después del 5|Range|2026-08-15"], "entrega falta"),
                (&["10 días después del 5|2026-08-15"], "entrega falta"),
                &["10 días después del 5|None|2026-08-15"],
            ),
            (
                "2 semanas antes del 20 con descuento",
                (&["2 semanas antes del 20|Range|2026-07-06"], "descuento"),
                (&["2 semanas antes del 20|2026-07-06"], "descuento"),
                &["2 semanas antes del 20|None|2026-07-06"],
            ),
            (
                "3 días después de 15 (festivo)",
                (&["3 días después de 15|Range|2026-07-18"], "festivo"),
                (&["3 días después de 15|2026-07-18"], "festivo"),
                &["3 días después de 15|None|2026-07-18"],
            ),
            // A colon before a word ends the phrase with or without the article.
            (
                "3 días después del 15: pagos",
                (&["3 días después del 15|Range|2026-07-18"], "pagos"),
                (&["3 días después del 15|2026-07-18"], "pagos"),
                &["3 días después del 15|None|2026-07-18"],
            ),
            (
                "3 días después de 15: pagos",
                (&["3 días después de 15|Range|2026-07-18"], "pagos"),
                (&["3 días después de 15|2026-07-18"], "pagos"),
                &["3 días después de 15|None|2026-07-18"],
            ),
        ],
    );
}

/// After the article the number is still no day before a currency code,
/// a one-letter unit, a decimal, a scale word, an hour sign, a meridiem
/// in any spelling or a month the day does not fit: the move reads as
/// without the number.
#[test]
fn an_amount_a_clock_or_a_length_after_the_article_is_no_day() {
    check(
        "es",
        &[
            (
                "3 días después del 15 usd",
                (&["3 días después|Range|2026-07-17", "15 usd|Eq|15 USD"], ""),
                (&["3 días después|2026-07-17", "15 usd|15 USD"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 g",
                (&["3 días después|Range|2026-07-17", "15 g|Eq|15 g"], ""),
                (&["3 días después|2026-07-17", "15 g|15 g"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "9 días después del 3 p.m.",
                (&["9 días|Eq|P9D", "después del 3 p.m.|Gt|T15"], ""),
                (&["9 días|P9D", "después del 3 p.m.|T15"], ""),
                &["9 días|None|P9D", "después del 3 p.m.|After|T15"],
            ),
            (
                "9 días después del 3 p. m.",
                (&["9 días|Eq|P9D", "después del 3 p. m.|Gt|T15"], ""),
                (&["9 días|P9D", "después del 3 p. m.|T15"], ""),
                &["9 días|None|P9D", "después del 3 p. m.|After|T15"],
            ),
            // The second word after the number decides these.
            (
                "una semana a partir del quince p. m.",
                (&["una semana|Eq|P1W"], "partir quince p m"),
                (&["una semana|P1W"], "partir quince p m"),
                &["una semana|None|P1W"],
            ),
            (
                "3 días después del 15 y 20",
                (&["3 días después|Range|2026-07-17"], "15 20"),
                (&["3 días después|2026-07-17"], "15 20"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 por ciento",
                (&["3 días después|Range|2026-07-17", "15 por ciento|Eq|15 %"], ""),
                (&["3 días después|2026-07-17", "15 por ciento|15 %"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 horas",
                (&["3 días después|Range|2026-07-17", "15 horas|Eq|PT15H"], ""),
                (&["3 días después|2026-07-17", "15 horas|PT15H"], ""),
                &["3 días después|None|2026-07-17", "15 horas|None|PT15H"],
            ),
            (
                "3 días después del 15,5 %",
                (&["3 días después|Range|2026-07-17", "15,5 %|Eq|15.5 %"], ""),
                (&["3 días después|2026-07-17", "15,5 %|15.5 %"], ""),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 millones",
                (&["3 días después|Range|2026-07-17"], "15 millones"),
                (&["3 días después|2026-07-17"], "15 millones"),
                &["3 días después|None|2026-07-17"],
            ),
            (
                "3 días después del 15 h",
                (&["3 días después|Range|2026-07-17", "15 h|Eq|PT15H"], ""),
                (&["3 días después|2026-07-17", "15 h|PT15H"], ""),
                &["3 días después|None|2026-07-17", "15 h|None|PT15H"],
            ),
            (
                "3 días a partir del quince a m",
                (&["3 días|Eq|P3D"], "partir quince m"),
                (&["3 días|P3D"], "partir quince m"),
                &["3 días|None|P3D"],
            ),
            (
                "3 días después del 31 noviembre",
                (&["3 días después|Range|2026-07-17"], "31 noviembre"),
                (&["3 días después|2026-07-17"], "31 noviembre"),
                &["3 días después|None|2026-07-17", "noviembre|None|XXXX-11"],
            ),
        ],
    );
}

/// `antes de` after hour and minutes opens a new phrase and counts no
/// hours, as `después de` does: the clock after `las` stands.
#[test]
fn a_glued_hour_after_las_keeps_its_clock_before_antes() {
    check(
        "es",
        &[
            (
                "a las 15h30 antes de la cena",
                (&["15h30|Range|T15:30"], "cena"),
                (&["15h30|T15:30"], "cena"),
                &["15h30|None|T15:30"],
            ),
            (
                "mañana a las 15h30 antes de la reunión",
                (&["mañana a las 15h30|Range|2026-07-15T15:30"], "reunión"),
                (&["mañana a las 15h30|2026-07-15T15:30"], "reunión"),
                &["mañana a las 15h30|None|2026-07-15T15:30"],
            ),
            (
                "desde las 9h30 antes de comer",
                (&["desde las 9h30|Gte|T09:30"], "comer"),
                (&["desde las 9h30|T09:30"], "comer"),
                &["desde las 9h30|Since|T09:30"],
            ),
            (
                "a las 15h30 después de la cena",
                (&["15h30|Range|T15:30"], "después cena"),
                (&["15h30|T15:30"], "después cena"),
                &["15h30|None|T15:30"],
            ),
            // Without `las` the figure stays a length before either word.
            ("2h30 antes de la cena", (&[], "2h30 cena"), (&[], "2h30 cena"), &[]),
        ],
    );
}

/// `en punto` and `en adelante` after a dotted figure keep the clock its
/// cue bounds, and a colon before a word ends its phrase. Any other word
/// after `en` leaves an amount.
#[test]
fn en_punto_and_en_adelante_keep_a_dotted_clock() {
    check(
        "es",
        &[
            (
                "desde 3.30 en punto",
                (&["desde 3.30|Gte|T03:30"], "punto"),
                (&["desde 3.30|T03:30"], "punto"),
                &["desde 3.30|Since|T03:30"],
            ),
            (
                "desde 3.30 en adelante",
                (&["desde 3.30|Gte|T03:30"], "adelante"),
                (&["desde 3.30|T03:30"], "adelante"),
                &["desde 3.30|Since|T03:30"],
            ),
            (
                "desde 3.30: precios",
                (&["desde 3.30|Gte|T03:30"], "precios"),
                (&["desde 3.30|T03:30"], "precios"),
                &["desde 3.30|Since|T03:30"],
            ),
            ("desde 3.30 en euros", (&[], "3.30 euros"), (&[], "3.30 euros"), &[]),
        ],
    );
}

/// A day or a part of the day after an hour with glued minutes makes it
/// a clock under a sign, as under a word cue (`después de 15h30 hoy`).
/// Alone after the sign it stays a length (`> 2h30`).
#[test]
fn a_glued_hour_under_a_sign_keeps_its_clock_before_a_day() {
    check(
        "es",
        &[
            (
                "<= 15h30 hoy",
                (&["<= 15h30 hoy|Lte|2026-07-14T15:30"], ""),
                (&["<= 15h30 hoy|2026-07-14T15:30"], ""),
                &["<= 15h30 hoy|Until|2026-07-14T15:30"],
            ),
            (
                "vuelos > 15h30 el viernes",
                (&["> 15h30 el viernes|Gt|XXXX-WXX-5T15:30"], "vuelos"),
                (&["> 15h30 el viernes|XXXX-WXX-5T15:30"], "vuelos"),
                &["> 15h30 el viernes|After|XXXX-WXX-5T15:30"],
            ),
            ("> 2h30", (&[], "2h30"), (&[], "2h30"), &[]),
        ],
    );
}

/// A day after a dotted figure makes it a clock after a word of prose too,
/// and without one a sign reads the figure as a word cue does: an amount
/// of what stands before it, on all three paths.
#[test]
fn a_dotted_figure_after_prose_is_a_clock_only_before_a_day() {
    check(
        "es",
        &[
            (
                "reunión desde 15.30 hoy",
                (&["desde 15.30|Gte|T15:30", "hoy|Range|2026-07-14"], "reunión"),
                (&["desde 15.30|T15:30", "hoy|2026-07-14"], "reunión"),
                &["desde 15.30|Since|T15:30", "hoy|None|2026-07-14"],
            ),
            (
                "abierto hasta 15.30 el viernes",
                (&["hasta 15.30|Lt|T15:30", "viernes|Range|XXXX-WXX-5"], "abierto"),
                (&["hasta 15.30|T15:30", "viernes|XXXX-WXX-5"], "abierto"),
                &["hasta 15.30|Before|T15:30", "viernes|None|XXXX-WXX-5"],
            ),
            (
                "reunión > 15.30 hoy",
                (&["> 15.30|Gt|T15:30", "hoy|Range|2026-07-14"], "reunión"),
                (&["> 15.30|T15:30", "hoy|2026-07-14"], "reunión"),
                &["> 15.30|After|T15:30", "hoy|None|2026-07-14"],
            ),
            ("reunión > 15.30", (&[], "reunión 15.30"), (&[], "reunión 15.30"), &[]),
            ("precio > 15.30", (&[], "precio 15.30"), (&[], "precio 15.30"), &[]),
            (
                "precio desde 3.30 este mes",
                (&["este mes|Range|2026-07"], "precio 3.30"),
                (&["este mes|2026-07"], "precio 3.30"),
                &["este mes|None|2026-07"],
            ),
            ("> 15.30", (&["> 15.30|Gt|T15:30"], ""), (&["> 15.30|T15:30"], ""), &["> 15.30|After|T15:30"]),
        ],
    );
}

/// An hour of 8 or later with glued minutes is a clock after `a` and after
/// something with an hour in a timetable. An earlier one, or one after a
/// trip or a working day, stays a length.
#[test]
fn a_glued_hour_after_an_event_is_its_clock() {
    check(
        "es",
        &[
            ("tren 15h30", (&["15h30|Range|T15:30"], "tren"), (&["15h30|T15:30"], "tren"), &["15h30|None|T15:30"]),
            (
                "reunión a 15h30",
                (&["15h30|Range|T15:30"], "reunión"),
                (&["15h30|T15:30"], "reunión"),
                &["15h30|None|T15:30"],
            ),
            ("cita 8h15", (&["8h15|Range|T08:15"], "cita"), (&["8h15|T08:15"], "cita"), &["8h15|None|T08:15"]),
            ("clase 1h30", (&[], "clase 1h30"), (&[], "clase 1h30"), &[]),
            ("vuelo 11h45", (&[], "vuelo 11h45"), (&[], "vuelo 11h45"), &[]),
            ("reducir la jornada a 7h30", (&[], "reducir jornada 7h30"), (&[], "reducir jornada 7h30"), &[]),
            ("reducir la jornada a 8h30", (&[], "reducir jornada 8h30"), (&[], "reducir jornada 8h30"), &[]),
            ("vuelo a 11h45", (&[], "vuelo 11h45"), (&[], "vuelo 11h45"), &[]),
            ("vuelo a 12h30", (&[], "vuelo 12h30"), (&[], "vuelo 12h30"), &[]),
            ("duración a 15h30", (&[], "duración 15h30"), (&[], "duración 15h30"), &[]),
            // No flight takes that long: it is when it leaves.
            ("vuelo a 13h00", (&["13h00|Range|T13:00"], "vuelo"), (&["13h00|T13:00"], "vuelo"), &["13h00|None|T13:00"]),
            ("vuelo a 15h30", (&["15h30|Range|T15:30"], "vuelo"), (&["15h30|T15:30"], "vuelo"), &["15h30|None|T15:30"]),
            ("jornada solo a 8h30", (&[], "jornada solo 8h30"), (&[], "jornada solo 8h30"), &[]),
            // An adverb before the hour changes nothing.
            (
                "tren solo 15h30",
                (&["15h30|Range|T15:30"], "tren solo"),
                (&["15h30|T15:30"], "tren solo"),
                &["15h30|None|T15:30"],
            ),
            ("tren ya a 15h30", (&["15h30|Range|T15:30"], "tren"), (&["15h30|T15:30"], "tren"), &["15h30|None|T15:30"]),
            ("casi a 15h30", (&["15h30|Range|T15:30"], "casi"), (&["15h30|T15:30"], "casi"), &["15h30|None|T15:30"]),
            // A line break ends the phrase of the noun.
            ("tren\n15h30", (&[], "tren 15h30"), (&[], "tren 15h30"), &[]),
        ],
    );
}

/// A sign and an hour with glued minutes that a day follows: under 8 it is
/// a length and only the day is read, and so is any hour that a thing that
/// lasts measures. From 8 on, or with a part of the day, it is a clock.
#[test]
fn a_signed_glued_hour_before_a_day_is_a_clock_from_eight_on() {
    const TODAY: (&[&str], &[&str], &[&str]) =
        (&["hoy|Range|2026-07-14"], &["hoy|2026-07-14"], &["hoy|None|2026-07-14"]);
    const MONDAY: (&[&str], &[&str], &[&str]) =
        (&["lunes|Range|XXXX-WXX-1"], &["lunes|XXXX-WXX-1"], &["lunes|None|XXXX-WXX-1"]);
    let paths = Paths::new("es");
    for (text, (plan, profile, document), words) in [
        ("< 1h45 hoy", TODAY, "1h45"),
        ("llamadas > 2h30 hoy", TODAY, "llamadas 2h30"),
        ("espera > 2h30 hoy", TODAY, "espera 2h30"),
        ("película >= 7h30 hoy", TODAY, "película 7h30"),
        ("<= 2h30 el lunes", MONDAY, "2h30"),
        ("duración < 1h45 el lunes", MONDAY, "duración 1h45"),
        ("duración < 15h30 el lunes", MONDAY, "duración 15h30"),
        ("jornada > 8h30 el lunes", MONDAY, "jornada 8h30"),
    ] {
        assert_eq!(paths.one_pass(text), (plan.iter().map(|s| s.to_string()).collect(), words.to_owned()), "{text}");
        assert_eq!(paths.profile(text), (profile.iter().map(|s| s.to_string()).collect(), words.to_owned()), "{text}");
        assert_eq!(paths.document(text), document, "{text}");
    }
    for (text, op, relation, value) in [
        ("> 2h30 de la madrugada", "Gt", "After", "T02:30"),
        ("< 7h30 de la mañana", "Lt", "Before", "T07:30"),
        ("> 2h30 hoy por la tarde", "Gt", "After", "2026-07-14T14:30"),
        ("> 8h30 hoy", "Gt", "After", "2026-07-14T08:30"),
        ("< 8h00 hoy", "Lt", "Before", "2026-07-14T08:00"),
        (">= 15h30 hoy", "Gte", "Since", "2026-07-14T15:30"),
        ("<= 15h30 hoy", "Lte", "Until", "2026-07-14T15:30"),
        ("< 8h30 el lunes", "Lt", "Before", "XXXX-WXX-1T08:30"),
    ] {
        assert_eq!(paths.one_pass(text), (vec![format!("{text}|{op}|{value}")], String::new()), "{text}");
        assert_eq!(paths.profile(text), (vec![format!("{text}|{value}")], String::new()), "{text}");
        assert_eq!(paths.document(text), [format!("{text}|{relation}|{value}")], "{text}");
    }
    // A second time after it makes a clock of any hour.
    assert_eq!(paths.document("tren > 7h30 a 16h45"), ["7h30 a 16h45|None|(T07:30,T16:45,PT9H15M)"]);
}

/// `cent` after a Spanish amount is its cents, as `céntimos` is. A
/// capital keeps the name (`50 Cent`).
#[test]
fn spanish_cent_joins_the_amount_before_it() {
    check(
        "es",
        &[
            ("10 $ 30 cent", (&["10 $ 30 cent|Eq|10.3 USD"], ""), (&["10 $ 30 cent|10.3 USD"], ""), &[]),
            ("10 € 30 cents", (&["10 € 30 cents|Eq|10.3 EUR"], ""), (&["10 € 30 cents|10.3 EUR"], ""), &[]),
            ("discos de 50 Cent", (&[], "discos 50 Cent"), (&[], "discos 50 Cent"), &[]),
        ],
    );
}

/// The query profile carries the relation of a length after `the`, with
/// the bound in or out as the relation says.
#[test]
fn the_profile_carries_the_relation_of_a_length_after_the() {
    use turbo_analysis_layers::Relation::{Less, More, Since};
    let paths = Paths::new("en");
    for (text, relation, start_inclusive) in [
        ("after the 2000 mins", More, false),
        ("since the 1500 secs", Since, true),
        ("before the 2000 mins mark", Less, true),
    ] {
        let analysis = paths.profile.analyze(text).unwrap();
        let [filter] = &analysis.filters[..] else { panic!("{text}: {:?}", analysis.filters) };
        let FilterKind::Temporal(t) = &filter.kind else { panic!("{text}: {:?}", filter.kind) };
        assert_eq!((t.modifier.relation, t.start_inclusive), (relation, start_inclusive), "{text}");
        assert!(!t.end_inclusive, "{text}");
    }
}

/// `no later than` keeps the length itself in the bound, a head after
/// another filter is read on its own, and a bound after the length stays
/// out of the profile, as it does with no article.
#[test]
fn the_profile_reads_the_head_of_a_length_after_the_and_nothing_after_it() {
    use turbo_analysis_layers::Relation::{More, None, Until};
    let paths = Paths::new("en");
    for (text, surface, relation, end_inclusive) in [
        ("no later than the 2000 mins", "no later than the 2000 mins", Until, true),
        ("not after the 2000 mins", "not after the 2000 mins", Until, true),
        ("$5 after the 2000 mins", "after the 2000 mins", More, false),
        ("the 2 weeks or more", "2 weeks", None, false),
        ("2 weeks or more", "2 weeks", None, false),
    ] {
        let analysis = paths.profile.analyze(text).unwrap();
        let lengths: Vec<_> = analysis
            .filters
            .iter()
            .filter_map(|f| match &f.kind {
                FilterKind::Temporal(t) => Some((f.surface.as_str(), t.modifier.relation, t.end_inclusive)),
                _ => Option::None,
            })
            .collect();
        assert_eq!(lengths, [(surface, relation, end_inclusive)], "{text}");
    }
}

/// `on or after` and `on or before` a length take the length itself in.
#[test]
fn on_or_before_a_length_includes_the_length() {
    let paths = Paths::new("en");
    for (text, plan, profile) in [
        ("on or after the 2000 mins", "on or after the 2000 mins|Gte|PT2000M", "on or after the 2000 mins|PT2000M"),
        ("on or before the 24 hours", "on or before the 24 hours|Lte|PT24H", "on or before the 24 hours|PT24H"),
        ("not on or after the 2 weeks", "not on or after the 2 weeks|Lt|P2W", "not on or after the 2 weeks|P2W"),
        ("not on or before the 2 weeks", "not on or before the 2 weeks|Gt|P2W", "not on or before the 2 weeks|P2W"),
        ("after the 2000 mins", "after the 2000 mins|Gt|PT2000M", "after the 2000 mins|PT2000M"),
        ("rain or after the 2000 mins", "after the 2000 mins|Gt|PT2000M", "after the 2000 mins|PT2000M"),
        ("on or after 30 days", "on or after 30 days|Gte|P30D", "30 days|P30D"),
    ] {
        assert_eq!(paths.one_pass(text).0, [plan], "{text}");
        assert_eq!(paths.profile(text).0, [profile], "{text}");
    }
}

/// A sign and a dotted figure in a Spanish query is the clock the document
/// reads, or a version after a word of prose. It is not the month and the
/// day that English reads, which stay in an English query.
#[test]
fn a_sign_and_a_dotted_figure_is_no_english_date_in_spanish() {
    check(
        "es",
        &[
            ("> 9.30", (&["> 9.30|Gt|T09:30"], ""), (&["> 9.30|T09:30"], ""), &["> 9.30|After|T09:30"]),
            ("<= 3.10", (&["<= 3.10|Lte|T03:10"], ""), (&["<= 3.10|T03:10"], ""), &["<= 3.10|Until|T03:10"]),
            ("python > 3.10", (&[], "python 3.10"), (&[], "python 3.10"), &[]),
            ("> 9.30 kg", (&["> 9.30 kg|Gt|9.3 kg"], ""), (&["9.30 kg|9.3 kg"], ""), &[]),
            ("vuelos no > 9.30", (&[], "vuelos no 9.30"), (&[], "vuelos no 9.30"), &[]),
            (
                "> 3.10.2026",
                (&["> 3.10.2026|Gte|2026-10-03"], ""),
                (&["> 3.10.2026|2026-10-03"], ""),
                &["> 3.10.2026|After|2026-10-03"],
            ),
        ],
    );
    check(
        "en",
        &[("> 3.10", (&["> 3.10|Gte|XXXX-03-10"], ""), (&["> 3.10|XXXX-03-10"], ""), &["> 3.10|After|XXXX-03-10"])],
    );
}
