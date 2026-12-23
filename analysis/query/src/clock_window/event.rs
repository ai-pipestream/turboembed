//! The last of two Spanish lengths in one unit right before an event:
//! `más de 2 días y 3 días después del parto`.

use super::{token_at, token_has_digit, token_is};
use crate::lang_model::{compose_es_accents, is_despues, is_es_number_word, with_lowercase};

/// Where the last length of `<length> y <length>` starts, when both state
/// one unit, end the window at `end` and stand before an event. The event
/// takes that length alone, but its words lie past the window, so the
/// grammar would add both up under the head of the first (`más de 5
/// días`). No cut where a time follows (`antes de la semana santa`) or
/// `entre` opens a range of the two.
pub(super) fn last_length(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    lo: usize,
    end: usize,
    is_trig: &[bool],
) -> Option<usize> {
    if end < lo + 5 || end >= starts.len() || !before_event(text, starts, ends, end, is_trig) {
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

/// Whether a cue that moves a length from an event starts at `cue`, in
/// the sentence of the length before it, with no time after it.
fn before_event(text: &str, starts: &[u32], ends: &[u32], cue: usize, is_trig: &[bool]) -> bool {
    let n = starts.len();
    let token = |k: usize| token_at(text, starts, ends, k);
    let is = |k: usize, words: &[&str]| k < n && words.iter().any(|word| token_is(text, starts, ends, k, word));
    let de = |k: usize| is(k, &["de", "del"]);
    let mut at = if with_lowercase(token(cue), |w| w == "antes" || is_despues(w)) && de(cue + 1) {
        cue + 2
    } else if is(cue, &["a"]) && is(cue + 1, &["partir"]) && de(cue + 2) {
        cue + 3
    } else if is(cue, &["tras"]) {
        cue + 1
    } else {
        return false;
    };
    let gap = &text[ends[cue - 1] as usize..starts[cue] as usize];
    if !gap.chars().all(char::is_whitespace) || turbo_grammar::engine::paragraph_break_in(gap) {
        return false;
    }
    let clock = is(at, &["la", "las"]).then_some(at + 1);
    // `del fin de semana`, `de principios de la semana`.
    while is(at, &["de", "del", "el", "fin", "final", "finales", "la", "las", "los", "mediados", "principios"]) {
        at += 1;
    }
    if at >= n {
        return true;
    }
    let year = token(at).len() == 4 && token(at).bytes().all(|b| b.is_ascii_digit());
    // `las 5`, but not the count of `las 3 reuniones`.
    let hour = clock == Some(at)
        && crate::spanish_clock::is_bare_hour_token(token(at))
        && (at + 1 >= n
            || !text[ends[at] as usize..starts[at + 1] as usize].chars().all(char::is_whitespace)
            || crate::lang_model::is_time_ctx(text, starts[at + 1] as usize, ends[at + 1] as usize, is_trig[at + 1]));
    // `del 20 de julio`, but not the count of `de 3 reuniones`.
    let day = token_has_digit(text, starts, ends, at) && is(at + 1, &["de", "del"]) && at + 2 < n && is_trig[at + 2];
    !(is_trig[at] || year || hour || day)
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
