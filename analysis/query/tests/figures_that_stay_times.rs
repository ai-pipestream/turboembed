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
