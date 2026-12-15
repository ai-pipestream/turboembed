//! The negated English less heads at the start of a query time window:
//! `no less than` and `not less than`, spaced or joined by hyphens and
//! invisible separators.

use super::token_is;

/// Whether token `k` splits on invisible separators and hyphens into
/// exactly `want`, case-insensitively. The negated less heads join
/// with either character in either gap (`no-less-than`,
/// `no<U+2060>less-than`), so the window test reads both.
pub(super) fn token_joins_to(text: &str, starts: &[u32], ends: &[u32], k: usize, want: &[&str]) -> bool {
    let token = &text[starts[k] as usize..ends[k] as usize];
    let parts: Vec<&str> = token
        .split(|c: char| crate::one_pass_filters::CUE_SEPARATORS.contains(&c) || c == '-')
        .filter(|p| !p.is_empty())
        .collect();
    parts.len() == want.len() && parts.iter().zip(want).all(|(part, word)| part.eq_ignore_ascii_case(word))
}

/// A negated lower bound must reach the grammar intact even when the
/// count and its unit use the full look-back window. The negation and
/// the head can be spaced or one token, joined by a hyphen or an
/// invisible separator (U+200B, U+2060, U+FEFF) in either gap
/// (`no-less`, `no<U+2060>less-than`, `no-less-than`).
pub(crate) fn extend_less_than(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let word = |i, w| token_is(text, starts, ends, i, w);
    let less = if lo > 0 && word(lo, "than") { lo - 1 } else { lo };
    if less == 0 {
        return lo;
    }
    // One token can hold the whole head (`no-less-than`,
    // `no<U+2060>less<U+2060>than`): the negation is already inside it.
    if token_joins_to(text, starts, ends, less, &["no", "less", "than"])
        || token_joins_to(text, starts, ends, less, &["not", "less", "than"])
    {
        return less;
    }
    let joined_head = token_joins_to(text, starts, ends, less, &["less", "than"])
        || (word(less, "less") && less + 1 < starts.len() && word(less + 1, "than"));
    if !joined_head {
        return lo;
    }
    // A hyphen lexed as its own token, touching both words (`no-less`),
    // joins the negation to the head too.
    let (neg, glued_hyphen) = if less >= 2 && word(less - 1, "-") {
        let g1 = &text[ends[less - 2] as usize..starts[less - 1] as usize];
        let g2 = &text[ends[less - 1] as usize..starts[less] as usize];
        if g1.is_empty() && g2.is_empty() { (less - 2, true) } else { (less - 1, false) }
    } else {
        (less - 1, false)
    };
    // The negation: `no`/`not` spaced before the head, or one token
    // with `less` (`no-less`, `no<U+2060>less`), in either joining.
    let neg_joins = token_joins_to(text, starts, ends, neg, &["no", "less"])
        || token_joins_to(text, starts, ends, neg, &["not", "less"]);
    let gap = &text[ends[neg] as usize..starts[less] as usize];
    let joined = neg_joins
        || glued_hyphen
        || gap == "-"
        || (!gap.is_empty()
            && gap.chars().all(|c| {
                crate::one_pass_filters::CUE_SEPARATORS.contains(&c)
                    || (c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
            }));
    if (neg_joins || word(neg, "no") || word(neg, "not"))
        && joined
        && !turbo_grammar::engine::lexer::in_address(text, starts[neg] as usize, ends[neg] as usize)
    {
        neg
    } else {
        lo
    }
}
