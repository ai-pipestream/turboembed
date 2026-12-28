//! Whether `alrededor de` or `cerca de` opens an approximate Spanish time.

use super::{folded_word_eq, is_day_part};
use crate::lang_model::{is_es_number_word, with_lowercase};

/// Whether `alrededor de` or `cerca de` at `i` opens an approximate time.
/// The grammar reads the cue onto a bare clock, so three shapes keep the
/// reading they have without it: a count (`cerca de las dos semanas`,
/// `cerca de las 15 horas`), a choice of hours (`alrededor de las 3 o 4 de
/// la tarde`) and the bound after a clock (`entre las 2 y alrededor de las
/// 4`). The last two would give a query two filters with no time in common.
pub(crate) fn approximate_cue(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let n = starts.len();
    let token = |j: usize| &text[starts[j] as usize..ends[j] as usize];
    let word = |j: usize, w: &str| j < n && token(j).eq_ignore_ascii_case(w);
    let any = |j: usize, words: &[&str]| words.iter().any(|w| word(j, w));
    let number = |j: usize| {
        j < n && (token(j).bytes().any(|b| b.is_ascii_digit()) || with_lowercase(token(j), is_es_number_word))
    };
    if !(any(i, &["alrededor", "cerca"]) && any(i + 1, &["de", "del"])) {
        return false;
    }
    let amount = if any(i + 2, &["el", "la", "las", "los", "unos", "unas"]) { i + 3 } else { i + 2 };
    let count = number(amount) && amount + 1 < n && COUNT_UNITS.iter().any(|u| folded_word_eq(token(amount + 1), u));
    let choice = any(i + 2, &["la", "las"])
        && number(i + 3)
        && word(i + 4, "o")
        && (number(i + 5) || any(i + 5, &["la", "las"]));
    // The clock before the connector ends in its hour, a meridiem or a
    // part of the day (`2 de la tarde`).
    let clock_end = |j: usize| {
        number(j)
            || any(j, &["am", "pm", "media", "cuarto", "punto"])
            || (word(j, "m") && j >= 1 && any(j - 1, &["a", "p"]))
            || (j >= 2 && word(j - 1, "la") && word(j - 2, "de") && is_day_part(token(j)))
    };
    let second_bound = i >= 2 && any(i - 1, &["y", "a", "o"]) && clock_end(i - 2);
    !count && !choice && !second_bound
}

/// Units that count a number of periods, as the grammar reads them after
/// a number: `las 15 horas` and `las 15 h` are each a count of hours.
#[rustfmt::skip]
const COUNT_UNITS: &[&str] = &[
    "segundo", "segundos", "seg", "segs", "minuto", "minutos", "min", "mins", "hora", "horas", "h", "hr", "hrs",
    "hs", "hra", "hras", "dia", "dias", "noche", "noches", "finde", "findes", "semana", "semanas", "quincena",
    "quincenas", "mes", "meses", "trimestre", "trimestres", "semestre", "semestres", "año", "años", "anos",
    "decada", "decadas", "decenio", "decenios",
];
