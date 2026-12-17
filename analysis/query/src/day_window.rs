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
    let word = |s: &str| !s.is_empty() && s.chars().all(char::is_alphabetic);
    // The word tokenizer keeps some invisible joiners inside a token, so a
    // picking word joined to the word before `day` (`any\u{ad}rainy day`)
    // is one token here, while the grammar reads the two words.
    let joined_pick = |i: usize| {
        let parts: Vec<&str> = token(i).split(JOINERS).filter(|part| !part.is_empty()).collect();
        matches!(parts.as_slice(), [.., pick, middle] if counts_day(pick) && word(middle))
    };
    counts_day(token(k)) && (day_then_cue(k + 1) || day_then_cue(k + 2) && word(token(k + 1)))
        || k > 0 && day_then_cue(k + 1) && word(token(k)) && counts_day(token(k - 1))
        || day_then_cue(k + 1) && joined_pick(k)
}

/// The invisible separators the grammar reads as joining a word to the
/// next one, as before `day` (`any\u{ad}day`): a soft hyphen, a zero-width
/// space, non-joiner or joiner, a word joiner and a zero-width no-break
/// space.
const JOINERS: &[char] = &['\u{ad}', '\u{200b}', '\u{200c}', '\u{200d}', '\u{2060}', '\u{feff}'];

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
