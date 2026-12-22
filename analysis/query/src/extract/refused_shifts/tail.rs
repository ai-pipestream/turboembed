//! Half-tail lengths separated by punctuation or a single line break before
//! `ago` or `geleden`, such as `1 maand, en een half geleden`.

use turbo_analysis::Span;
use turbo_analysis_layers::TimeKind;
use turbo_grammar::engine::paragraph_break_in;

use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};

use super::words::{is_ago, is_joining_word, is_unit, joins_phrase, strip_trailing_fraction};

/// Whether the filter is a length of `unit` that a half tail may follow
/// within one paragraph: `1 maand` in `1 maand, en een half geleden`. The
/// time pass takes a day unit, the quantity pass any time unit: a
/// half-tailed clock length keeps its duration in the time pass and is
/// refused only as a quantity before `ago`.
pub(super) fn may_precede_tail(src: &str, filter: &QueryFilter, unit: fn(&str) -> bool) -> bool {
    let length = match &filter.kind {
        FilterKind::Temporal(t) => t.kind == TimeKind::Duration,
        FilterKind::Quantity(_) => true,
        _ => false,
    };
    if !length {
        return false;
    }
    let last = filter.surface.rsplit(super::word_break).next().unwrap_or_default();
    if !with_lowercase(last, unit) {
        return false;
    }
    let after = src[filter.span.end as usize..]
        .trim_start_matches(|c: char| c.is_whitespace() || c == ',' || turbo_unicode::props::dash(c));
    let word = after.split(super::word_break).next().unwrap_or_default();
    with_lowercase(word, is_joining_word)
}

/// Last unit before a half tail, allowing punctuation and one line break.
pub(super) fn half_tail_unit(src: &str, toks: &[Span], end: usize) -> Option<usize> {
    let (tail, has_fraction) = strip_trailing_fraction(src, toks, end);
    let unit = tail.checked_sub(1)?;
    (has_fraction
        && with_lowercase(&src[toks[end - 1].range()], |w| matches!(w, "half" | "medio" | "media"))
        && with_lowercase(&src[toks[unit].range()], is_unit)
        && (unit..end).all(|k| {
            let gap = &src[toks[k].end as usize..toks[k + 1].start as usize];
            joins_phrase(gap) && !paragraph_break_in(gap)
        }))
    .then_some(unit)
}

/// The end of `ago` or `geleden` after a half tail that follows the
/// length ending at `end` within one paragraph, if any: `1 maand` in `1 maand,
/// en een half geleden`, where a comma or dash before the joining word
/// keeps the spaced tail reading from holding.
pub(super) fn postposed_after_tail(src: &str, toks: &[Span], end: u32) -> Option<u32> {
    let unit = toks.partition_point(|t| t.end <= end).checked_sub(1)?;
    if toks[unit].end != end || !with_lowercase(&src[toks[unit].range()], is_unit) {
        return None;
    }
    (unit + 3..=unit + 4).find_map(|post| {
        toks.get(post)
            .filter(|span| half_tail_unit(src, toks, post) == Some(unit) && with_lowercase(&src[span.range()], is_ago))
            .map(|span| span.end)
    })
}
