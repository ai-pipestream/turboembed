//! The last of two Spanish lengths in one unit right before an event:
//! `más de 2 días y 3 días después del parto`.

use super::{token_at, token_has_digit, token_is};
use crate::lang_model::{compose_es_accents, is_despues, is_es_number_word, with_lowercase};

/// Where the last length of `<length> y <length>` starts, when both state
/// one unit, end the window at `end` and stand before a cue that takes the
/// last one alone. The words of the cue lie past the window, so the
/// grammar would add both up under the head of the first (`más de 5
/// días`). A cue that moves the sum (`después del lunes`) is inside the
/// window. No cut under `entre`, which opens a range of the two.
pub(super) fn last_length(text: &str, starts: &[u32], ends: &[u32], lo: usize, end: usize) -> Option<usize> {
    if end < lo + 5 || end >= starts.len() || !cue_follows(text, starts, ends, end) {
        return None;
    }
    let token = |k: usize| token_at(text, starts, ends, k);
    let is = |k: usize, word: &str| token_is(text, starts, ends, k, word);
    let y = (lo + 2..end - 2).rev().find(|&y| {
        is(y, "y")
            && (token_has_digit(text, starts, ends, y + 1)
                || with_lowercase(token(y + 1), |w| matches!(w, "un" | "una") || is_es_number_word(w)))
            && (y + 2..end).any(|k| same_unit(token(y - 1), token(k)))
    })?;
    (!(lo..y).any(|k| is(k, "entre"))).then_some(y + 1)
}

/// Whether `después de`, `antes de`, `a partir de` or `tras` starts at
/// `cue`, in the sentence of the length before it.
fn cue_follows(text: &str, starts: &[u32], ends: &[u32], cue: usize) -> bool {
    let is = |k: usize, word: &str| k < starts.len() && token_is(text, starts, ends, k, word);
    let de = |k: usize| is(k, "de") || is(k, "del");
    let gap = &text[ends[cue - 1] as usize..starts[cue] as usize];
    (is(cue, "tras")
        || is(cue, "a") && is(cue + 1, "partir") && de(cue + 2)
        || de(cue + 1) && with_lowercase(token_at(text, starts, ends, cue), |w| w == "antes" || is_despues(w)))
        && gap.chars().all(char::is_whitespace)
        && !turbo_grammar::engine::paragraph_break_in(gap)
}

/// Whether two tokens are one unit word, singular or plural: `día` and
/// `días`, `mes` and `meses`.
fn same_unit(a: &str, b: &str) -> bool {
    let unit = |w: &str| {
        with_lowercase(w, |w| {
            super::is_es_duration_unit(w)
                || matches!(
                    compose_es_accents(w).as_ref(),
                    "hora" | "horas" | "minuto" | "minutos" | "segundo" | "segundos" | "noche" | "noches"
                )
        })
    };
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    unit(a)
        && long.get(..short.len()).is_some_and(|head| head.eq_ignore_ascii_case(short))
        && matches!(&long[short.len()..], "" | "s" | "S" | "es" | "ES")
}
