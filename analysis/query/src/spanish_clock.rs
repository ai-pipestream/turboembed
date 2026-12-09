//! Helpers for Spanish symbolic clock windows (`> las 3`, `<= la una`, `en punto`, `p. m.`).

use crate::lang_model::signed_window_start;

pub(crate) fn is_signed_clock_article(text: &str, start: usize, end: usize) -> bool {
    let word = &text[start..end];
    (word.eq_ignore_ascii_case("la") || word.eq_ignore_ascii_case("las")) && signed_window_start(text, start) < start
}

/// Include the first following word and intervening punctuation so the
/// grammar can tell a clause boundary from a noun following the hour.
pub(crate) fn spanish_signed_window_end(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> usize {
    if !(lo..hi).any(|i| is_signed_clock_article(text, starts[i] as usize, ends[i] as usize)) {
        return ends[hi - 1] as usize;
    }
    let is_word = |i: usize, word: &str| {
        starts.get(i).is_some_and(|&start| text[start as usize..ends[i] as usize].eq_ignore_ascii_case(word))
    };
    // A two-word qualifier (`en punto`, `p. m.`) can start at the window
    // boundary.
    let two_words = (is_word(hi, "en") && is_word(hi + 1, "punto"))
        || ((is_word(hi, "p") || is_word(hi, "a")) && is_word(hi + 1, "m"));
    let extra = if two_words { 2 } else { 1 };
    starts.get(hi + extra).map_or(text.len(), |&start| start as usize)
}
