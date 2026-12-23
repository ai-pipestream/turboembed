//! The words after a Spanish move cue that the cue cut reads past to find
//! the day the move starts from: the article of a holiday (`de la
//! navidad`, `de la próxima navidad`), the word that picks which day is
//! meant (`del próximo lunes`, `próxima navidad`), and a date in figures
//! (`de 2026-07-20`).

use super::compose_es_accents;

/// Where a same-unit pair joined by `y` right before a cut cue at
/// `k` splits, at its last counted length: a cue whose object
/// anchors no move (`después del parto`) takes that length on its
/// own in the grammar, but in one window the grammar would never
/// see the cue and could sum the pair under its head. A length
/// ending in a working-day qualifier keeps its window whole, as
/// the grammar reads the pair there as it does in the full text.
pub(super) fn pair_split(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    k: usize,
    spanish: bool,
) -> Option<usize> {
    use crate::lang_model::{is_es_number_word, with_lowercase};
    if !spanish || k < lo + 5 {
        return None;
    }
    let token = |j: usize| super::token_at(text, starts, ends, j);
    let counts = |j: usize| {
        token(j).bytes().any(|b| b.is_ascii_digit())
            || with_lowercase(token(j), |w| w == "un" || w == "una" || is_es_number_word(w))
    };
    let same_unit = with_lowercase(token(k - 4), |a| {
        with_lowercase(token(k - 1), |b| same_es_unit(a, b) && super::is_es_duration_unit(b))
    });
    (token(k - 3).eq_ignore_ascii_case("y") && counts(k - 5) && counts(k - 2) && same_unit).then_some(k - 2)
}

/// Whether two lowercase Spanish unit words state one whole-day
/// unit, singular or plural: `día` and `días`, `mes` and `meses`.
pub(super) fn same_es_unit(a: &str, b: &str) -> bool {
    let stem = |w: &str| {
        let c = compose_es_accents(w);
        match c.as_ref() {
            "días" => "día".to_owned(),
            "dias" => "dia".to_owned(),
            "semanas" => "semana".to_owned(),
            "quincenas" => "quincena".to_owned(),
            "meses" => "mes".to_owned(),
            "trimestres" => "trimestre".to_owned(),
            "semestres" => "semestre".to_owned(),
            "años" => "año".to_owned(),
            _ => c.into_owned(),
        }
    };
    stem(a) == stem(b)
}

/// A holiday of one word, which may follow `la`: `después de la navidad`.
pub(super) fn is_es_holiday(lower: &str) -> bool {
    matches!(lower, "navidad" | "nochebuena" | "nochevieja" | "pascua" | "halloween")
}

/// A word before a weekday that picks which one is meant: `el próximo
/// lunes`, `este viernes`, `el pasado lunes`.
pub(super) fn is_es_day_picker(lower: &str) -> bool {
    matches!(compose_es_accents(lower).as_ref(), "este" | "pasado" | "proximo" | "próximo" | "siguiente")
}

/// A word before a holiday that picks which one is meant, as the grammar
/// reads it: `la próxima navidad`, `el pasado halloween`, `la última
/// navidad`. `este` and `esta` are not among them: the grammar reads no
/// `esta navidad` as a dated day, so the cue cut stays before it.
#[rustfmt::skip]
fn is_es_holiday_picker(lower: &str) -> bool {
    matches!(
        compose_es_accents(lower).as_ref(),
        "anterior" | "pasada" | "pasado" | "proxima" | "proximo" | "próxima" | "próximo" | "siguiente"
            | "ultima" | "ultimo" | "última" | "último"
    )
}

/// Whether `la` at `o` opens a holiday, with or without a picking word
/// between them: `de la navidad`, `de la próxima navidad`.
pub(super) fn la_opens_holiday(text: &str, starts: &[u32], ends: &[u32], o: usize, hi: usize) -> bool {
    use crate::lang_model::with_lowercase;
    if o >= hi {
        return false;
    }
    let at = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    if !with_lowercase(at(o), |w| w == "la") {
        return false;
    }
    if o + 1 < hi && with_lowercase(at(o + 1), is_es_holiday) {
        return true;
    }
    o + 2 < hi && with_lowercase(at(o + 1), is_es_holiday_picker) && with_lowercase(at(o + 2), is_es_holiday)
}

/// Whether a picking word at `o` opens a holiday: `próxima navidad`.
pub(super) fn picker_opens_holiday(text: &str, starts: &[u32], ends: &[u32], o: usize, hi: usize) -> bool {
    use crate::lang_model::with_lowercase;
    o + 1 < hi
        && with_lowercase(&text[starts[o] as usize..ends[o] as usize], is_es_holiday_picker)
        && with_lowercase(&text[starts[o + 1] as usize..ends[o + 1] as usize], is_es_holiday)
}

/// Whether a date in figures starts at token `o` and ends before `hi`:
/// `2026-07-20` or `2026/07/20`, which the tokenizer cuts at its hyphens
/// or slashes. Figures that name no day of the calendar (`2026-13-45`,
/// `2026-02-30`) anchor nothing.
pub(super) fn iso_date_at(text: &str, starts: &[u32], ends: &[u32], o: usize, hi: usize) -> bool {
    let number = |k: usize, most: usize| {
        let w = &text[starts[k] as usize..ends[k] as usize];
        if w.len() <= most && w.bytes().all(|b| b.is_ascii_digit()) { w.parse::<u16>().ok() } else { None }
    };
    let gap = |k: usize| &text[ends[k] as usize..starts[k + 1] as usize];
    o + 2 < hi
        && ends[o] - starts[o] == 4
        && matches!(gap(o), "-" | "/")
        && matches!(gap(o + 1), "-" | "/")
        && matches!(
            (number(o, 4), number(o + 1, 2), number(o + 2, 2)),
            (Some(y), Some(m), Some(d)) if turbo_analysis_layers::Date::new(i32::from(y), m as u8, d as u8).is_some()
        )
}
