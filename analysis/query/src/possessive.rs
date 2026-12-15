//! An English possessive year heading a counted quarter: `next year's first
//! quarter`, `2027's first quarter`. UAX #29 keeps `year's` in one token,
//! which is no trigger, and splits `2027's` into `2027` and `s`, so the
//! window around `next` or `2027` stopped before the possessive and the
//! grammar's `period_years_quarter` never saw the phrase.

use turbo_analysis::Span;
use turbo_analysis_layers::{TimeGrain, TimeKind, Times};

use crate::lang_model::with_lowercase;

/// Whether token `k` is `year` with a possessive `'s` or `’s`
/// followed by an ordinal and `quarter` (or `quarter's`) on the same
/// paragraph, so it belongs to the window.
/// Any other possessive (`today's news`, `next year's budget`, `next
/// week's first quarter`) stays out, as the grammar reads a possessive
/// only from a year to a counted quarter.
pub(crate) fn heads_counted_quarter(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    let token = |i: usize| &text[starts[i] as usize..ends[i] as usize];
    k + 2 < starts.len()
        && (possessive_stem(token(k)).is_some_and(|stem| stem.eq_ignore_ascii_case("year"))
            || split_suffix(text, starts, ends, k))
        && (k == 0 || !token(k - 1).eq_ignore_ascii_case("a"))
        && is_ordinal(token(k + 1))
        && is_quarter(token(k + 2))
        && (k..k + 2).all(|i| line_space(&text[ends[i] as usize..starts[i + 1] as usize]))
}

/// Whether token `k` is a possessive `quarter's` or `quarter’s` that
/// ends a quarter a possessive year heads (`next year's first quarter's
/// results`). UAX #29 keeps it in one token, which is no trigger, so the
/// window takes it in here or stops before the quarter.
pub(crate) fn ends_counted_quarter(text: &str, starts: &[u32], ends: &[u32], k: usize) -> bool {
    k >= 2
        && possessive_stem(&text[starts[k] as usize..ends[k] as usize])
            .is_some_and(|stem| stem.eq_ignore_ascii_case("quarter"))
        && heads_counted_quarter(text, starts, ends, k - 2)
}

/// `quarter`, or its possessive `quarter's`, in any case.
fn is_quarter(tok: &str) -> bool {
    possessive_stem(tok).unwrap_or(tok).eq_ignore_ascii_case("quarter")
}

/// Whitespace within a paragraph: a comma or a blank line between the
/// possessive and its quarter parts them.
fn line_space(gap: &str) -> bool {
    !gap.is_empty()
        && gap.chars().all(char::is_whitespace)
        && !turbo_grammar::engine::rule::gap_has_paragraph_break(gap)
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
    with_lowercase(tok, |l| matches!(l, "first" | "second" | "third" | "fourth" | "1st" | "2nd" | "3rd" | "4th"))
}

/// If a length starting at a quarter has no combined reading, keep
/// the duration and the quarter. A resolved range always takes priority.
pub(crate) fn separate_duration(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    window: Span,
    find: impl Fn(&str) -> Times,
) -> Option<Times> {
    let lo = starts.partition_point(|&s| s < window.start);
    let hi = ends.partition_point(|&e| e <= window.end);
    let cue = (lo + 1..hi).find(|&k| {
        k + 4 < hi
            && text[starts[k] as usize..ends[k] as usize].eq_ignore_ascii_case("starting")
            && heads_counted_quarter(text, starts, ends, k + 2)
    })?;
    let mut length = find(&text[window.start as usize..starts[cue] as usize]);
    if length.kind.last() != Some(&TimeKind::Duration) {
        return None;
    }
    let start = starts[cue + 1];
    let quarter = find(&text[start as usize..window.end as usize]);
    if quarter.grain.first() != Some(&TimeGrain::Quarter) {
        return None;
    }
    let offset = start - window.start;
    for (i, span) in quarter.spans.iter() {
        let mut m = quarter.get(i);
        m.span = Span::new(span.start + offset, span.end + offset);
        length.push(m);
    }
    Some(length)
}
