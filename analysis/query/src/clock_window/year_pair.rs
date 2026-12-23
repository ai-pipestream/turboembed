//! Spanish four-digit pairs: years, or prices and measures. A pair
//! framed by `de/del ... a/al` or `entre ... y` opens a time window
//! only when no currency or unit word claims the second number and
//! both endpoints are plausible years near the reference date.

use super::{token_at, token_is};
use crate::lang_model::with_lowercase;

/// Whether a price sign or a currency or measure word the amount
/// reader claims stands right after the second number of a pair:
/// `pisos de 1500 a 2000 euros`, `entre 1200 y 1500 dólares`,
/// `de 1000 a 2000 metros`, `de 1500 a 2000€`. The refusal uses the
/// Spanish unit grammar's own lexicon and the money reader's sign
/// table, the same vocabulary the extraction layers claim the amount
/// with, not an ad-hoc word list.
fn claimed_as_amount(text: &str, starts: &[u32], ends: &[u32], second: usize) -> bool {
    let end = ends[second] as usize;
    if text.get(end..).and_then(|s| s.chars().next()).is_some_and(crate::extract::is_price_sign) {
        return true;
    }
    second + 1 < starts.len()
        && with_lowercase(token_at(text, starts, ends, second + 1), turbo_grammar::lang::es::is_amount_unit_word)
}

/// A four-digit token names a year of a search only within a century
/// of the reference date; page and street numbers (`páginas de 1200 a
/// 1300`, `calle de 1500 a 1600`) lie outside it. The date grammar's
/// own year span stays 1000..3000: this gate bounds only the pair
/// frame that newly opens a window, so history far from now keeps its
/// single-year readings and no valid near-reference year is dropped.
fn plausible_year(token: &str, ref_year: i64) -> bool {
    let Ok(year) = token.parse::<i64>() else { return false };
    ref_year - 100 <= year && year <= ref_year + 100
}

/// Bare years do not normally open Spanish windows. Keep a year with
/// its quarter or range frame, without making every `de` a trigger.
/// A pair opens no window when a price or measure claims its second
/// number, or when an endpoint lies more than a century from the
/// reference year (1970, the grammar's neutral date, when none is set).
pub(crate) fn spanish_year(text: &str, starts: &[u32], ends: &[u32], i: usize, ref_year: i64) -> bool {
    let token = |k| token_at(text, starts, ends, k);
    let year = |k| token(k).len() == 4 && token(k).bytes().all(|b| b.is_ascii_digit());
    if !year(i) {
        return false;
    }
    let quarter = |k| matches!(token(k).as_bytes(), [b't' | b'T', b'1'..=b'4']);
    if (i > 0 && quarter(i - 1)) || (i + 1 < starts.len() && quarter(i + 1)) {
        return true;
    }
    if i == 0 || i + 2 >= starts.len() || !year(i + 2) {
        return false;
    }
    let is = |k, word| token_is(text, starts, ends, k, word);
    let framed = ((is(i - 1, "de") || is(i - 1, "del")) && (is(i + 1, "a") || is(i + 1, "al")))
        || (is(i - 1, "entre") && is(i + 1, "y"));
    framed
        && !claimed_as_amount(text, starts, ends, i + 2)
        && plausible_year(token(i), ref_year)
        && plausible_year(token(i + 2), ref_year)
}
