//! The move word before a comparator head: `in at most 3 days`, `en por
//! lo menos 3 días`, `hace un máximo de 2 semanas`. The grammar reads the
//! move word, the head and the duration as one mention, so the query
//! keeps the three together.

use crate::lang_model::with_lowercase;

/// Whether `lower` is a word the grammar reads a comparator head after,
/// moving the point by the duration that follows the head.
pub(crate) fn is_move_word(lower: &str) -> bool {
    matches!(lower, "in" | "en" | "hace")
}

/// Whether the move word just before `lo` opens a comparator head that
/// starts at `lo` and ends before `end`: the window that starts at the
/// head then takes the move word, whatever the head's length.
pub(crate) fn move_word_before_head<'t>(token: impl Fn(usize) -> &'t str, lo: usize, end: usize) -> bool {
    lo > 0 && with_lowercase(token(lo - 1), is_move_word) && head_at(&token, lo, end, &[])
}

/// The most tokens the window reaches back from its trigger, and so the
/// most words a head inside it can have.
const REACH: usize = 4;

/// Whether `prefix`, the lowercased words from `lo`, and the words after
/// it complete one head of the cue table before `end`.
fn head_at<'t>(token: &impl Fn(usize) -> &'t str, lo: usize, end: usize, prefix: &[&str]) -> bool {
    let at = lo + prefix.len();
    if prefix.len() == REACH || at >= end {
        return false;
    }
    with_lowercase(token(at), |w| {
        let mut words = [""; REACH];
        words[..prefix.len()].copy_from_slice(prefix);
        words[prefix.len()] = w;
        let words = &words[..=prefix.len()];
        matches!(turbo_grammar::time::comparison_cue(words), Some((n, _)) if n == words.len())
            || head_at(token, lo, end, words)
    })
}

/// Match both accent encodings without changing source offsets.
pub(crate) fn is_mas(lower: &str) -> bool {
    matches!(lower, "mas" | "más" | "ma\u{0301}s")
}
