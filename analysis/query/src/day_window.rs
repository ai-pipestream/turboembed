//! A word that picks a day before `day before <date>` or `day after
//! <date>` in a query time window. The grammar reads a bare `day before
//! christmas` as the one day before it, but not after a word that counts
//! or picks the day (`any day before christmas` is any day until then).
//! Words such as `any` or `other` are no time words, so the window must
//! take them for the grammar to see them.

use crate::lang_model::with_lowercase;

/// Whether token `k` is a word the grammar's `picks_day` takes (a word of
/// `PICKS_DAY` or a spelled ordinal) followed by `day` and then `before`
/// or `after`.
pub(crate) fn picks_adjacent_day(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i: usize| text.get(starts[i] as usize..ends[i] as usize).unwrap_or_default();
    k + 2 < starts.len()
        && token(k + 1).eq_ignore_ascii_case("day")
        && (token(k + 2).eq_ignore_ascii_case("before") || token(k + 2).eq_ignore_ascii_case("after"))
        && with_lowercase(token(k), turbo_grammar::lang::en::picks_day)
}
