//! A Roman numeral after `siglo` belongs to the Spanish time window: `el
//! siglo XXI`. The grammar reads the numeral's value and refuses one past
//! its range; the window only needs to know the token is written as one.

use crate::lang_model::with_lowercase;

/// Whether token `k` is written in Roman numeral letters, all in one case,
/// right after `siglo`.
pub(crate) fn numeral_after_siglo(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    k > 0 && with_lowercase(token(k - 1), |w| w == "siglo") && roman_letters(token(k))
}

fn roman_letters(tok: &str) -> bool {
    (1..=8).contains(&tok.len())
        && (tok.bytes().all(|b| b"IVXLCDM".contains(&b)) || tok.bytes().all(|b| b"ivxlcdm".contains(&b)))
}
