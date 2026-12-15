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

/// Find the start of `starting [from] [on]`, `beginning [on]`, or
/// `from` immediately before the year.
fn start_cue(lo: usize, year: usize, word: impl Fn(usize, &str) -> bool) -> Option<usize> {
    let mut i = year.checked_sub(1)?;
    if i > lo && word(i, "on") {
        i -= 1;
    }
    if i > lo && word(i, "from") {
        return Some(if word(i - 1, "starting") { i - 1 } else { i });
    }
    (i > lo && (word(i, "starting") || word(i, "beginning"))).then_some(i)
}

/// A combined range takes priority. If the grammar found no reading
/// over the quarter, retry without its start cue so the duration and
/// quarter can stand on their own. Preserve the original byte offsets.
pub(crate) fn separate_duration(
    text: &str,
    starts: &[u32],
    ends: &[u32],
    window: Span,
    parsed: &Times,
    find: impl Fn(&str) -> Times,
) -> Option<Times> {
    let input = &text[window.range()];
    if !input.contains(['\'', '’']) {
        return None;
    }
    let lo = starts.partition_point(|&s| s < window.start);
    let hi = ends.partition_point(|&e| e <= window.end);
    let word = |i: usize, w: &str| text[starts[i] as usize..ends[i] as usize].eq_ignore_ascii_case(w);
    let mut cuts = Vec::new();
    for k in lo + 2..hi.saturating_sub(2) {
        if !heads_counted_quarter(text, starts, ends, k) {
            continue;
        }
        let year = k - 1;
        let Some(cue) = start_cue(lo, year, word) else { continue };
        let start = starts[cue] - window.start;
        let end = ends[k + 2] - window.start;
        if parsed.spans.iter().any(|(_, s)| s.overlaps(Span::new(start, end))) {
            continue;
        }
        let gap = Span::new(start, ends[year - 1] - window.start).range();
        cuts.push((gap, starts[year] - window.start));
    }
    if cuts.is_empty() {
        return None;
    }
    let mut masked = input.to_owned();
    for (gap, _) in &cuts {
        masked.replace_range(gap.clone(), &" ".repeat(gap.len()));
    }
    let restored = crate::move_head::find_comparisons(&masked, find);
    let (from, to) = restored.spans.columns();
    let recovered = cuts.iter().all(|(gap, year)| {
        let i = from.partition_point(|&start| start < *year);
        i > 0
            && from.get(i) == Some(year)
            && restored.grain[i] == TimeGrain::Quarter
            && restored.kind[i - 1] == TimeKind::Duration
            && input
                .get(to[i - 1] as usize..gap.start)
                .is_some_and(|s| s.trim_matches(|c: char| c.is_whitespace() || c == ',').is_empty())
    });
    recovered.then_some(restored)
}
