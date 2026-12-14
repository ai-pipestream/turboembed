//! An English possessive year heading a counted quarter: `next year's first
//! quarter`, `2027's first quarter`. UAX #29 keeps `year's` in one token,
//! which is no trigger, and splits `2027's` into `2027` and `s`, so the
//! window around `next` or `2027` stopped before the possessive and the
//! grammar's `period_years_quarter` never saw the phrase.

use crate::lang_model::with_lowercase;

/// Whether token `k` is `year` with a possessive `'s` or `’s`
/// followed by an ordinal and `quarter` on the same paragraph, so it
/// belongs to the window.
/// Any other possessive (`today's news`, `next year's budget`, `next
/// week's first quarter`) stays out, as the grammar reads a possessive
/// only from a year to a counted quarter.
pub(crate) fn heads_counted_quarter(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    k + 2 < starts.len()
        && (possessive_stem(token(k)).is_some_and(|stem| stem.eq_ignore_ascii_case("year"))
            || split_suffix(text, starts, ends, k))
        && is_ordinal(token(k + 1))
        && token(k + 2).eq_ignore_ascii_case("quarter")
        && (k..k + 2).all(|i| line_space(&text[ends[i] as usize..starts[i + 1] as usize]))
}

/// Whitespace within a paragraph: a comma or a blank line between the
/// possessive and its quarter parts them.
fn line_space(gap: &str) -> bool {
    !gap.is_empty() && gap.chars().all(char::is_whitespace) && gap.matches('\n').count() < 2
}

/// Whether token `k` is the `s` of a possessive that UAX #29 split from
/// a number: `2027's`, where the apostrophe joins the two tokens.
fn split_suffix(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let (s, prev_end) = (starts[k] as usize, k.checked_sub(1).map(|p| ends[p] as usize));
    text[s..ends[k] as usize].eq_ignore_ascii_case("s")
        && prev_end.is_some_and(|e| matches!(&text[e..s], "'" | "\u{2019}"))
}

/// The word before a final `'s` or `’s`, in any case.
fn possessive_stem(tok: &str) -> Option<&str> {
    let stem = tok.strip_suffix(['s', 'S'])?;
    stem.strip_suffix('\'').or_else(|| stem.strip_suffix('\u{2019}')).filter(|s| !s.is_empty())
}

/// An ordinal that can count a quarter, in words or in digits with its
/// ending: `first`, `4th`. The grammar refuses one past the fourth.
fn is_ordinal(tok: &str) -> bool {
    with_lowercase(tok, |l| {
        matches!(l, "first" | "second" | "third" | "fourth")
            || ["st", "nd", "rd", "th"]
                .iter()
                .find_map(|end| l.strip_suffix(end))
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
    })
}
