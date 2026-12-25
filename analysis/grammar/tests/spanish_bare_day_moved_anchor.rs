//! A bare day of the month anchors a moved day after a cue (`9 días
//! después de 15`), as `9 days after the 15th` does in English and as
//! `9 días después de el día 15` already does in Spanish. The bare day
//! never stands as a mention of its own: `después de 15` alone reads
//! nothing, like `after the 15th` in English. Invalid days, clocks,
//! durations and the month forms keep their readings. Covers the cases
//! filed as ai-pipestream/turboembed #4179. Holds in both document and
//! query grammars. Without an article the number is a day only where it
//! ends its phrase: a noun, a unit or an amount sign after it makes it a
//! count or an amount. With its article (`del 15`) it is the day before
//! any word that names no amount, clock or length (#4959).

use turbo_analysis::{Layer, ViewId};
use turbo_analysis_layers::DateTime;
use turbo_grammar::TimeAnnotator;

fn check_both(text: &str, expected: &[(&str, &str)]) {
    for annotator in [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()] {
        let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
        assert_eq!(times.check(), Ok(()), "{text}");
        let rows = times.spans.iter().map(|(i, s)| (&text[s.range()], times.get(i).timex)).collect::<Vec<_>>();
        assert_eq!(rows, expected, "{text}");
    }
}

#[test]
fn a_bare_day_of_the_month_anchors_a_moved_day() {
    // Reference 2026-07-14: the 15th is tomorrow, the 3rd and the 10th of
    // July are past, so the next 3rd is 2026-08-03 and the next 10th is
    // 2026-08-10.
    check_both("9 días después de 15", &[("9 días después de 15", "2026-07-24")]);
    check_both("9 días después de 3", &[("9 días después de 3", "2026-08-12")]);
    check_both("9 días después del diez", &[("9 días después del diez", "2026-08-19")]);
    check_both("9 días después del 15", &[("9 días después del 15", "2026-07-24")]);
    check_both("9 días antes de 15", &[("9 días antes de 15", "2026-07-06")]);
    check_both("9 días a partir de 15", &[("9 días a partir de 15", "2026-07-24")]);
    check_both("9 días después de el día 15", &[("9 días después de el día 15", "2026-07-24")]);
}

#[test]
fn a_bare_day_of_the_month_binds_a_moved_day_range_end_to_end() {
    // The window binds as one range, as `de hoy a 9 días después del 15
    // de agosto` does; the timex end is the day the move lands on.
    check_both("de hoy a 9 días después de 15", &[("de hoy a 9 días después de 15", "(2026-07-14,2026-07-24,P10D)")]);
    check_both("de hoy a 9 días después de 3", &[("de hoy a 9 días después de 3", "(2026-07-14,2026-08-12,P29D)")]);
    check_both("de hoy a 9 días a partir de 15", &[("de hoy a 9 días a partir de 15", "(2026-07-14,2026-07-24,P10D)")]);
    check_both(
        "desde hoy hasta 9 días después de 15",
        &[("desde hoy hasta 9 días después de 15", "(2026-07-14,2026-07-24,P10D)")],
    );
    check_both(
        "entre hoy y 9 días después de 15",
        &[("entre hoy y 9 días después de 15", "(2026-07-14,2026-07-24,P10D)")],
    );
    // A backward window plans nothing, as with a relative anchor: nine
    // days before the next 15th precedes today.
    check_both("de hoy a 9 días antes de 15", &[]);
    check_both("de hoy a 9 días antes de hoy", &[]);
}

#[test]
fn a_bare_day_after_a_cue_never_stands_alone() {
    for text in ["después de 15", "después del 15", "después del diez", "después de 3"] {
        check_both(text, &[]);
    }
}

#[test]
fn invalid_days_clocks_durations_and_month_forms_keep_their_readings() {
    // No day of the month in 32: the move has no anchor, so the length
    // reads alone and keeps its own day, as it did before.
    check_both("9 días después de 32", &[("9 días después", "2026-07-23")]);
    // A clock object after the cue is no day anchor.
    check_both("9 días después de 15:30", &[("9 días", "P9D"), ("después de 15:30", "T15:30")]);
    check_both("9 días después de 3 pm", &[("9 días", "P9D"), ("después de 3 pm", "T15")]);
    check_both("9 días después de las 3", &[("9 días", "P9D"), ("después de las 3", "T03")]);
    // A clock complement after the bare hour keeps the clock reading.
    check_both("9 días después de 3 en punto", &[("9 días", "P9D"), ("después de 3 en punto", "T03")]);
    check_both("9 días después de 3 y cuarto", &[("9 días", "P9D"), ("después de 3 y cuarto", "T03:15")]);
    // So do minutes counted to or past the hour.
    check_both("9 días después de tres menos diez", &[("9 días", "P9D"), ("después de tres menos diez", "T02:50")]);
    check_both("9 días después de 3 menos cuarto", &[("9 días", "P9D"), ("después de 3 menos cuarto", "T02:45")]);
    check_both("9 días después de tres y diez", &[("9 días", "P9D"), ("después de tres y diez", "T03:10")]);
    check_both("9 días después de 3 de la tarde", &[("9 días", "P9D"), ("después de 3 de la tarde", "T15")]);
    // With its article the hour keeps the same clocks, in every
    // spelling of the meridiem.
    check_both("9 días después del 3 pm", &[("9 días", "P9D"), ("después del 3 pm", "T15")]);
    check_both("9 días después del 3 p.m.", &[("9 días", "P9D"), ("después del 3 p.m.", "T15")]);
    check_both("9 días después del 3 a. m.", &[("9 días", "P9D"), ("después del 3 a. m.", "T03")]);
    check_both("9 días después del 3 a m", &[("9 días", "P9D"), ("después del 3 a m", "T03")]);
    check_both("9 días después del 15:30", &[("9 días", "P9D"), ("después del 15:30", "T15:30")]);
    check_both("9 días después del 3 en punto", &[("9 días", "P9D"), ("después del 3 en punto", "T03")]);
    check_both("9 días después del 3 y cuarto", &[("9 días", "P9D"), ("después del 3 y cuarto", "T03:15")]);
    check_both("9 días después del tres menos diez", &[("9 días", "P9D"), ("después del tres menos diez", "T02:50")]);
    check_both("9 días después del 3 de la tarde", &[("9 días", "P9D"), ("después del 3 de la tarde", "T15")]);
    // A counted length after the cue is no day anchor: the move keeps the
    // default-day reading it has without an anchor, and the length reads
    // on its own, as before.
    check_both("9 días después de 3 días", &[("9 días después", "2026-07-23"), ("3 días", "P3D")]);
    check_both("9 días después del 3 días", &[("9 días después", "2026-07-23"), ("3 días", "P3D")]);
    // Inside a window the clock and the length keep the number too.
    check_both(
        "de hoy a 9 días después del 3 en punto",
        &[("hoy", "2026-07-14"), ("9 días", "P9D"), ("después del 3 en punto", "T03")],
    );
    check_both(
        "de hoy a 9 días después del 3 de la tarde",
        &[("hoy", "2026-07-14"), ("9 días", "P9D"), ("después del 3 de la tarde", "T15")],
    );
    check_both(
        "de hoy a 9 días después del 3 días",
        &[("de hoy a 9 días después", "(2026-07-14,2026-07-23,P9D)"), ("3 días", "P3D")],
    );
    // The month forms bind end to end, with the month, unchanged.
    check_both("9 días después de 15 de agosto", &[("9 días después de 15 de agosto", "2026-08-24")]);
    check_both("9 días después del 15 de agosto", &[("9 días después del 15 de agosto", "2026-08-24")]);
    // Relative days and weekdays keep their moved-day readings.
    check_both("9 días después de hoy", &[("9 días después de hoy", "2026-07-23")]);
    check_both("9 días después del lunes", &[("9 días después del lunes", "2026-07-29")]);
}

/// A noun, a unit, a currency or a percent sign after the number makes
/// it a count or an amount, and so does an amount, an hour sign or a
/// month after the number with its article: the move reads as it does
/// without the number (#4959).
#[test]
fn a_number_before_a_noun_or_an_amount_is_no_day_anchor() {
    for text in [
        "3 días después de 15 personas",
        "3 días después de 8 sesiones",
        "3 días después de quince ataques",
        "3 días después de 15 euros",
        "3 días después de 15 €",
        "3 días después de 15 kilómetros",
        "3 días después de 15 %",
        "3 días después del 15 %",
        "3 días después del 15 por ciento",
        "3 días después del 15 por cien",
        "3 días después del 15 por mil",
        "3 días después del 15 €",
        "3 días después del 15 $",
        "3 días después del 15 £",
        "3 días después del 15 ¥",
        "3 días después del 15 ₹",
        "3 días después del 15 ¢",
        "3 días después del 15 ‰",
        "3 días después del 15 º",
        "3 días después del 15 °C",
        "3 días después del 15 euros",
        "3 días después del 15 usd",
        "3 días después del 15,5 %",
        "3 días después del quince,5 %",
        "3 días después del quince.5 km",
        "3 días después del 15 kg",
        "3 días después del 15 g",
        "3 días después del 15 m",
        "3 días después del 15 millones",
        "3 días después del 15 h",
        "3 días después del 31 noviembre",
        "3 días después del 15 horas",
        "3 días después del 15 min",
        "3 días después del 15 RON",
        "3 días después del 15 y 20",
        "3 días después del 15 menos 20",
        "3 días después de 15 llegó",
        "3 días después de 15 a 20 personas",
        "3 días después de 15 de 5000",
    ] {
        let both = [TimeAnnotator::spanish(), TimeAnnotator::spanish_for_queries()];
        for annotator in both {
            let times = annotator.find(text, ViewId::SOURCE, DateTime::parse("2026-07-14T00:00"));
            assert_eq!(times.check(), Ok(()), "{text}");
            let first = times.spans.iter().next().map(|(i, s)| (&text[s.range()], times.get(i).timex));
            assert_eq!(first, Some(("3 días después", "2026-07-17")), "{text}");
        }
    }
    check_both("dos semanas antes de 2 partidos", &[("dos semanas", "P2W")]);
    check_both("dos semanas antes de 15 %", &[("dos semanas", "P2W")]);
    check_both("dos semanas antes de 2 a 4 partidos", &[("dos semanas", "P2W")]);
    check_both(
        "de hoy a 9 días después de 31 capítulos",
        &[("de hoy a 9 días después", "(2026-07-14,2026-07-23,P9D)")],
    );
}

/// With its article the number is the day whatever word follows, since
/// a counted noun cannot follow the singular article.
#[test]
fn a_day_with_its_article_is_the_anchor_before_any_word() {
    for (text, span, day) in [
        ("9 días después del 15 en madrid", "9 días después del 15", "2026-07-24"),
        ("pagos 3 días después del 15 pendientes", "3 días después del 15", "2026-07-18"),
        ("vence 30 días después del 15 si no paga", "30 días después del 15", "2026-08-14"),
        ("una semana después del 15 (festivo)", "una semana después del 15", "2026-07-22"),
        ("entrega 10 días después del 5 sin falta", "10 días después del 5", "2026-08-15"),
        ("2 semanas antes del 20 con descuento", "2 semanas antes del 20", "2026-07-06"),
        ("3 días después del 15 personas", "3 días después del 15", "2026-07-18"),
        ("3 días después del 15 a 20", "3 días después del 15", "2026-07-18"),
        ("3 días después del 15: pagos", "3 días después del 15", "2026-07-18"),
        // `ron` is a currency code only in capitals, and `o` no unit.
        ("3 días después del 15 ron y cola", "3 días después del 15", "2026-07-18"),
        ("3 días después del 15 o 20", "3 días después del 15", "2026-07-18"),
        // `a m` is a meridiem only where the `m` ends its word.
        ("3 días después del 15 a madrid", "3 días después del 15", "2026-07-18"),
        ("3 días después del 15 amigos", "3 días después del 15", "2026-07-18"),
    ] {
        check_both(text, &[(span, day)]);
    }
}

/// A word that is written like a unit but is here another Spanish word
/// leaves the day with its article (#4974): the possessive `mi` before a
/// word, the `in` of a Latin phrase, `ok` without its degree sign, `MI`
/// in capitals, a chat `tb`, and `peso`, `marco` or `franco` in the
/// singular after a day above the first.
#[test]
fn a_word_written_like_a_unit_leaves_the_day_with_its_article() {
    for text in [
        "llega 3 días después del 15 mi hermana",
        "3 días después del 15 Mi hermana",
        "3 días después del 15 MI",
        "3 días después del 15 in situ",
        "informe 3 días después del 15 in vitro",
        "nos vemos 3 días después del 15 ok",
        "nos vemos 3 días después del 15 tb",
        "llega 3 días después del 15 Marco",
        "3 días después del 15 marco legal",
        "3 días después del 15 Franco sale",
        "3 días después del 15 peso ideal",
    ] {
        check_both(text, &[("3 días después del 15", "2026-07-18")]);
    }
    check_both("3 días después del quince peso ideal", &[("3 días después del quince", "2026-07-18")]);
}

/// The amounts beside those words keep the number: a plural money word,
/// the singular after the first, `mi` and `in` at the end of a phrase or
/// before a word that goes on after a measure, `in` before the noun of a
/// listing, `mi` before a line break, a degree sign and the capital
/// scale letters of a number.
#[test]
fn an_amount_after_the_day_with_its_article_keeps_the_number() {
    for text in [
        "3 días después del 15 pesos",
        "3 días después del 15 marcos",
        "3 días después del 15 francos",
        "3 días después del 1 peso",
        "3 días después del 15 mi",
        "3 días después del 15 mi.",
        "3 días después del 15 mi por hora",
        "3 días después del 15 mi de distancia",
        "3 días después del 15 mi\nhermana",
        "3 días después del 15 in",
        "3 días después del 15 in de ancho",
        "3 días después del 15 in acero",
        "3 días después del 15 ºK",
        "3 días después del 15 M€",
        "3 días después del 15 MM",
        "3 días después del 15 G",
        "3 días después del 15 T",
    ] {
        check_both(text, &[("3 días después", "2026-07-17")]);
    }
}

/// Where the number ends its phrase it is the day: before punctuation,
/// a bracket, a line break, a second bound with its article, and `de`
/// with a year or a period.
#[test]
fn a_number_that_ends_its_phrase_is_the_day_anchor() {
    check_both("3 días después de 15, luego", &[("3 días después de 15", "2026-07-18")]);
    check_both("3 días después de 15: pagos", &[("3 días después de 15", "2026-07-18")]);
    check_both("3 días después de 15 (festivo)", &[("3 días después de 15", "2026-07-18")]);
    check_both("3 días después de 15 [festivo]", &[("3 días después de 15", "2026-07-18")]);
    check_both("3 días después de 15 {festivo}", &[("3 días después de 15", "2026-07-18")]);
    check_both("(3 días después de 15)", &[("3 días después de 15", "2026-07-18")]);
    check_both("3 días después de 15\notra línea", &[("3 días después de 15", "2026-07-18")]);
    check_both("3 días después de 15 a las 3", &[("3 días después de 15 a las 3", "2026-07-18T03:00:00")]);
    check_both("3 días después de 15 de 2020", &[("3 días después de 15", "2026-07-18"), ("2020", "2020")]);
    check_both("3 días después de 15 de este mes", &[("3 días después de 15", "2026-07-18"), ("este mes", "2026-07")]);
}
