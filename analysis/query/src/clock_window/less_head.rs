//! The negated less heads at the start of a query time window: English
//! `no less than` and `not less than` and Spanish `no menos de`, spaced
//! or joined by hyphens and invisible separators.

use super::{token_at, token_is};

/// Whether token `k` splits on invisible separators and hyphens into
/// exactly `want`, case-insensitively. The negated less heads join
/// with either character in either gap (`no-less-than`,
/// `no<U+2060>less-than`), so the window test reads both.
pub(super) fn token_joins_to(text: &str, starts: &[u32], ends: &[u32], k: usize, want: &[&str]) -> bool {
    let token = &text[starts[k] as usize..ends[k] as usize];
    let parts: Vec<&str> = token
        .split(|c: char| {
            crate::one_pass_filters::CUE_SEPARATORS.contains(&c) || turbo_grammar::engine::lexer::comparison_dash(c)
        })
        .filter(|p| !p.is_empty())
        .collect();
    parts.len() == want.len() && parts.iter().zip(want).all(|(part, word)| part.eq_ignore_ascii_case(word))
}

/// U+3030 can be a token of its own between the two words.
fn before_head(text: &str, starts: &[u32], ends: &[u32], head: usize) -> Option<usize> {
    if head >= 2 && crate::one_pass_temporal::comparison_dash_gap(&text[ends[head - 2] as usize..starts[head] as usize])
    {
        Some(head - 2)
    } else {
        head.checked_sub(1)
    }
}

/// A negated lower bound must reach the grammar intact even when the
/// count and its unit use the full look-back window. The negation and
/// the head can be spaced or one token, joined by a hyphen or an
/// invisible separator (U+200B, U+2060, U+FEFF) in either gap
/// (`no-less`, `no<U+2060>less-than`, `no-less-than`).
pub(crate) fn extend_less_than(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let word = |i, w| token_is(text, starts, ends, i, w);
    let less = if lo > 0 && word(lo, "than") { lo - 1 } else { lo };
    if lo > less
        && (token_joins_to(text, starts, ends, less, &["no", "less"])
            || token_joins_to(text, starts, ends, less, &["not", "less"]))
    {
        return less;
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
    let Some(neg) = before_head(text, starts, ends, less) else { return lo };
    // The negation: `no`/`not` spaced before the head, or one token
    // with `less` (`no-less`, `no<U+2060>less`), in either joining.
    let neg_joins = token_joins_to(text, starts, ends, neg, &["no", "less"])
        || token_joins_to(text, starts, ends, neg, &["not", "less"]);
    let gap = &text[ends[neg] as usize..starts[less] as usize];
    let joined = neg_joins
        || crate::one_pass_temporal::comparison_dash_gap(gap)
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

/// Keep `no menos de` together even when a spelled count leaves only
/// `de` inside the four-token window before the unit. The head can be
/// spaced or one token, with a separator or a hyphen in either joining
/// (`no-menos`, `no menos-de`, `no-menos-de`), as the window admission
/// and the grammar's rule both accept.
pub(crate) fn extend_menos_head(text: &str, starts: &[u32], ends: &[u32], lo: usize) -> usize {
    let word = |i: usize, w: &str| {
        let (s, e) = (starts[i] as usize, ends[i] as usize);
        token_is(text, starts, ends, i, w) && !turbo_grammar::engine::lexer::in_address(text, s, e)
    };
    let dash_at = |k: usize| {
        k > 0
            && k + 1 < starts.len()
            && ends[k - 1] == starts[k]
            && ends[k] == starts[k + 1]
            && crate::one_pass_temporal::comparison_dash_gap(&text[starts[k] as usize..ends[k] as usize])
    };
    let no_before = |m: usize| {
        if m >= 1 && word(m - 1, "no") {
            Some(m - 1)
        } else if m >= 2 && dash_at(m - 1) && word(m - 2, "no") {
            Some(m - 2)
        } else {
            None
        }
    };
    if dash_at(lo) {
        if word(lo + 1, "de") {
            if token_joins_to(text, starts, ends, lo - 1, &["no", "menos"]) {
                return lo - 1;
            }
            if word(lo - 1, "menos") {
                return no_before(lo - 1).unwrap_or(lo - 1);
            }
        }
        if word(lo - 1, "no") && (word(lo + 1, "menos") || token_joins_to(text, starts, ends, lo + 1, &["menos", "de"]))
        {
            return lo - 1;
        }
    }
    if lo >= 2 && word(lo, "de") && dash_at(lo - 1) {
        let m = lo - 2;
        if token_joins_to(text, starts, ends, m, &["no", "menos"]) {
            return m;
        }
        if word(m, "menos")
            && let Some(neg) = no_before(m)
        {
            return neg;
        }
        let tok = &text[starts[m] as usize..ends[m] as usize];
        let mas = crate::move_head::is_mas(&tok.to_lowercase())
            || crate::lang_model::joined_negation(tok)
                .is_some_and(|at| crate::move_head::is_mas(&tok[at..].to_lowercase()));
        if mas {
            return no_before(m).unwrap_or(m);
        }
    }
    let head = if lo > 0 && (word(lo, "de") || token_joins_to(text, starts, ends, lo - 1, &["menos", "de"])) {
        lo - 1
    } else {
        lo
    };
    if token_joins_to(text, starts, ends, head, &["no", "menos", "de"]) {
        return head;
    }
    if word(head, "menos") {
        return before_head(text, starts, ends, head).filter(|&neg| word(neg, "no")).unwrap_or(head);
    }
    if token_joins_to(text, starts, ends, head, &["no", "menos"]) {
        return head;
    }
    if token_joins_to(text, starts, ends, head, &["menos", "de"]) {
        return before_head(text, starts, ends, head).filter(|&neg| word(neg, "no")).unwrap_or(lo);
    }
    lo
}

/// Whether the joined token at `k` is admitted with its negation: a
/// comparison cue on its own, or a negated head (`no less than`, Spanish
/// `no menos de`) whose link word is the token after it.
pub(crate) fn joined_keeps_negation(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let after = (k + 1 < starts.len()).then(|| &text[starts[k + 1] as usize..ends[k + 1] as usize]);
    crate::one_pass_filters::joined_comparison(token_at(text, starts, ends, k))
        || crate::one_pass_filters::joined_negated_head(token_at(text, starts, ends, k), after)
}
