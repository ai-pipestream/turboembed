//! Widows of an impossible named day: a window, sub-parse or unit peek
//! that starts on the day must see the month that owns it, or the chart
//! binds a reading the full context refuses.

use crate::lang_model::with_lowercase;

use super::token_at;

/// `April 31 May 2`: a window or sub-parse starting on the impossible
/// day hides the month that owns it, and the chart binds the day-first
/// reading. Walk the start back over the impossible pair so the grammar
/// refuses it and the valid reading beside it survives.
pub(crate) fn include_impossible_pair(text: &str, starts: &[u32], ends: &[u32], mut lo: usize) -> usize {
    while lo >= 1
        && with_lowercase(token_at(text, starts, ends, lo - 1), |m| {
            with_lowercase(token_at(text, starts, ends, lo), |d| turbo_grammar::lang::impossible_month_day(m, d))
        })
    {
        lo -= 1;
    }
    lo
}

/// Let the English grammar inspect the next word after a suffix
/// such as `or earlier` or `and later`. After an impossible day
/// (`April 31 kg`, with an ordinal ending or on day 30 too) also show
/// the unit, even when it is a trailing sign such as `%` outside Tokens:
/// the range can end on April.
pub(crate) fn peek_after_english_pair(head: &str, tail: &str, has_next_token: bool) -> bool {
    with_lowercase(head, |head| {
        turbo_grammar::lang::impossible_month_day(head, tail)
            || has_next_token
                && matches!(head, "or" | "and")
                && with_lowercase(tail, |s| {
                    s == "later"
                        || (head == "and" && s == "greater")
                        || (head == "or" && (s == "earlier" || crate::lang_model::glued_bound_suffix(s)))
                })
    })
}
