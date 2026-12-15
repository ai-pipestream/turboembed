//! A number after `siglo` belongs to the Spanish time window: `el siglo
//! XXI`, `el siglo vigésimo primero`. The grammar reads the number's
//! value and refuses one past its range; the window only needs to know
//! the token is written as one.
//!
//! The word after `siglo` and a spelled number only disambiguates, so the
//! window shows it to the grammar past its end, as context only.

use crate::lang_model::{is_es_number_word, with_lowercase};

/// Whether token `k` is written in Roman numeral letters, all in one case,
/// right after `siglo`, or is a spelled ordinal after `siglo` or after
/// such an ordinal (`siglo vigésimo primero`).
pub(crate) fn numeral_after_siglo(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    let siglo = |i: usize| with_lowercase(token(i), |w| w == "siglo");
    let ordinal = |i: usize| with_lowercase(token(i), century_ordinal);
    k > 0
        && (siglo(k - 1) && roman_letters(token(k))
            || ordinal(k) && (siglo(k - 1) || k > 1 && ordinal(k - 1) && siglo(k - 2)))
}

fn roman_letters(tok: &str) -> bool {
    (1..=8).contains(&tok.len())
        && (tok.bytes().all(|b| b"IVXLCDM".contains(&b)) || tok.bytes().all(|b| b"ivxlcdm".contains(&b)))
}

<<<<<<< HEAD
/// Whether the window `[lo, hi)` ends on `siglo` and a spelled number
/// whose reading the next token decides: `mil` continues the number, so
/// `el siglo dos mil` is no century, and a word after `un` or `una` is
/// the article's noun, as in `el siglo un cambio`.
pub(crate) fn peek_after_century(text: &str, starts: &[u32], ends: &[u32], lo: usize, hi: usize) -> bool {
    if hi == ends.len() || hi < lo + 2 {
        return false;
    }
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    if !token(hi - 2).eq_ignore_ascii_case("siglo") {
        return false;
    }
    let head = token(hi - 1);
    let next = token(hi);
    let scale = next.eq_ignore_ascii_case("mil") && with_lowercase(head, is_es_number_word);
    let noun = with_lowercase(head, |w| matches!(w, "un" | "una"))
        && !next.is_empty()
        && next.chars().all(|c| c.is_alphabetic());
    (scale || noun) && !turbo_grammar::engine::lexer::in_address(text, starts[hi] as usize, ends[hi] as usize)
}

/// The spelled ordinal words of the centuries `siglo` reads, with and
/// without their accent.
#[rustfmt::skip]
fn century_ordinal(w: &str) -> bool {
    matches!(w,
        "primero" | "primer" | "segundo" | "tercero" | "tercer" | "cuarto" | "quinto" | "sexto" | "séptimo"
            | "septimo" | "octavo" | "noveno" | "décimo" | "decimo" | "undécimo" | "undecimo" | "duodécimo"
            | "duodecimo" | "vigésimo" | "vigesimo" | "trigésimo" | "trigesimo"
    )
}
