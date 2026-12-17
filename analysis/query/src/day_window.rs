//! A word that picks a day before `day before <date>` or `day after
//! <date>` in a query time window. The grammar reads a bare `day before
//! christmas` as the one day before it, but not after a word that counts
//! or picks the day (`any day before christmas` is any day until then),
//! also one word further back (`a rainy day before christmas`). Words such
//! as `any`, `other` or `rainy` are no time words, so the window must take
//! them for the grammar to see them.

use crate::lang_model::with_lowercase;

/// Whether token `k` is a word that counts or picks the day of a following
/// `day before` or `day after`, right before `day` or with one word between
/// (`any rainy day before`), or is that word between itself.
pub(crate) fn picks_adjacent_day(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i: usize| text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default();
    let day_then_cue = |d: usize| {
        d + 1 < starts.len()
            && token(d).eq_ignore_ascii_case("day")
            && (token(d + 1).eq_ignore_ascii_case("before") || token(d + 1).eq_ignore_ascii_case("after"))
    };
    let word = |i: usize| !token(i).is_empty() && token(i).chars().all(char::is_alphabetic);
    counts_day(token(k)) && (day_then_cue(k + 1) || day_then_cue(k + 2) && word(k + 1))
        || k > 0 && day_then_cue(k + 1) && word(k) && counts_day(token(k - 1))
}

/// Whether `token` counts or picks a day as the grammar reads it before
/// `day`: a word of its `picks_day` (`any`, `second`), a numeral (`3`) or
/// a numeral with an ordinal suffix (`2nd`).
fn counts_day(token: &str) -> bool {
    let numeral = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let ordinal = |s: &str| {
        ["st", "nd", "rd", "th"].iter().any(|suffix| {
            s.len() > 2
                && s.is_char_boundary(s.len() - 2)
                && s[s.len() - 2..].eq_ignore_ascii_case(suffix)
                && numeral(&s[..s.len() - 2])
        })
    };
    numeral(token) || ordinal(token) || with_lowercase(token, turbo_grammar::lang::en::picks_day)
}
