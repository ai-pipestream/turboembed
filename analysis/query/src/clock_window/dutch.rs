use super::{token_at, token_is};

/// The English window can stop at `week 31` in a Dutch query. Let
/// Dutch handle the week when the following phrase supplies its year.
pub(crate) fn splits_dutch_week(text: &str, starts: &[u32], ends: &[u32], end: u32) -> bool {
    let i = ends.partition_point(|&e| e <= end);
    let is = |k, w| token_is(text, starts, ends, k, w);
    i >= 2
        && i + 3 < ends.len()
        && is(i - 2, "week")
        && token_at(text, starts, ends, i - 1).bytes().all(|b| b.is_ascii_digit())
        && is(i, "van")
        && is(i + 1, "het")
        && (is(i + 2, "jaar") || is(i + 2, "jr"))
        && is(i + 3, "van")
        && (i..=i + 3).all(|k| {
            let gap = &text[ends[k - 1] as usize..starts[k] as usize];
            let gap = if k == i + 3 && is(k - 1, "jr") { gap.strip_prefix('.').unwrap_or(gap) } else { gap };
            gap.chars().all(char::is_whitespace) && !turbo_grammar::engine::rule::gap_has_paragraph_break(gap)
        })
}
