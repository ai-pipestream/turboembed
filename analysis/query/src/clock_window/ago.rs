//! `ago` is an English word (`2 hours ago`) and the short form of the
//! Spanish month `agosto` (`15 de ago`). The words beside it say which.

use super::token_has_digit;
use crate::lang_model::with_lowercase;

/// Whether the token before `ago` at `i` is an English duration unit in
/// the same paragraph (`hour ago`, `2 hours ago`): the word is then the
/// English `ago`, never the Spanish month abbreviation, in every
/// profile. A Spanish date holds `ago` with a day or a year instead
/// (`15 de ago`, `ago 2025`), never with an English unit.
pub(crate) fn english_unit_before_ago(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let Some(prev) = i.checked_sub(1) else { return false };
    // Only whitespace joins the unit to `ago`: sentence punctuation
    // between them (`hour. ago`, `hour - ago`) ends the English phrase.
    let gap = &text[ends[prev] as usize..starts[i] as usize];
    gap.chars().all(char::is_whitespace)
        && !turbo_grammar::engine::paragraph_break_in(gap)
        && with_lowercase(&text[starts[prev] as usize..ends[prev] as usize], |w| {
            matches!(
                w,
                "second"
                    | "seconds"
                    | "sec"
                    | "secs"
                    | "minute"
                    | "minutes"
                    | "min"
                    | "mins"
                    | "hour"
                    | "hours"
                    | "hr"
                    | "hrs"
                    | "day"
                    | "days"
                    | "week"
                    | "weeks"
                    | "wk"
                    | "wks"
                    | "month"
                    | "months"
                    | "mo"
                    | "mos"
                    | "year"
                    | "years"
                    | "yr"
                    | "yrs"
            )
        })
}

/// A digit or a spelled day holds `ago` in a Spanish date (`15 de ago`,
/// `ago 2025`). The denominator in `€5 1/2 ago` supplies no day.
pub(crate) fn beside_number(text: &str, starts: &[u32], ends: &[u32], i: usize) -> bool {
    let tok = |k: usize| &text[starts[k] as usize..ends[k] as usize];
    let joiner = |k: usize| matches!(tok(k), "-" | "/" | ".") || with_lowercase(tok(k), |w| w == "de" || w == "del");
    let number = |k: usize| {
        token_has_digit(text, starts, ends, k) && !crate::extract::follows_priced_amount(text, starts[k] as usize)
            || with_lowercase(tok(k), crate::lang_model::is_es_day_number)
    };
    (0..i).rev().find(|&k| !joiner(k)).is_some_and(number)
        || (i + 1..starts.len()).find(|&k| !joiner(k)).is_some_and(number)
}
