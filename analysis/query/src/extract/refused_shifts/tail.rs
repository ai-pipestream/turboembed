//! Half-tail lengths separated by punctuation or a single line break before
//! `ago` or `geleden`, such as `1 maand, en een half geleden`.

use turbo_analysis::Span;
use turbo_analysis_layers::TimeKind;
use turbo_analysis_layers::unit::Unit;
use turbo_grammar::engine::paragraph_break_in;

use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};

use super::words::{is_ago, is_joining_word, is_unit, joins_phrase, strip_trailing_fraction, with_folded};

/// Whether the filter is a length of `unit` that a half tail may follow
/// within one paragraph: `1 maand` in `1 maand, en een half geleden`. The
/// time pass takes a day unit, the quantity pass any time unit: a
/// half-tailed clock length keeps its duration in the time pass and is
/// refused only as a quantity before `ago`. A speed or a distance whose
/// unit ends in a time word (`50 km/hr`, `10 light years`) is no length.
pub(super) fn may_precede_tail(src: &str, filter: &QueryFilter, unit: fn(&str) -> bool) -> bool {
    let length = match &filter.kind {
        FilterKind::Temporal(t) => t.kind == TimeKind::Duration,
        FilterKind::Quantity(q) => match Unit::from_symbol(&q.unit) {
            Some(known) => matches!(known, Unit::Duration(_)),
            None => with_lowercase(&q.unit, unit),
        },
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
    with_folded(word, is_joining_word)
}

/// Last unit before a half tail, allowing punctuation and one line break.
pub(super) fn half_tail_unit(src: &str, toks: &[Span], end: usize) -> Option<usize> {
    let (tail, has_fraction) = strip_trailing_fraction(src, toks, end);
    let unit = tail.checked_sub(1)?;
    (has_fraction
        && with_folded(&src[toks[end - 1].range()], |w| matches!(w, "half" | "medio" | "media"))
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
            .filter(|span| half_tail_unit(src, toks, post) == Some(unit) && with_folded(&src[span.range()], is_ago))
            .map(|span| span.end)
    })
}

/// A combining mark of any class stays inside its word, so the unit
/// before a half tail and the joining word after it are read whole: an
/// acute or a tilde as before, and a grave, a circumflex, a diaeresis
/// or a cedilla the same way. A space, a digit and a sign still break.
#[test]
fn a_combining_mark_never_breaks_a_word() {
    for mark in ['\u{300}', '\u{301}', '\u{302}', '\u{303}', '\u{308}', '\u{327}'] {
        let unit = format!("di{mark}a");
        let surface = format!("1 {unit}");
        assert_eq!(surface.rsplit(super::word_break).next(), Some(unit.as_str()), "{surface:?}");
        let joining = format!("e{mark}n");
        let after = format!("{joining} een half geleden");
        assert_eq!(after.split(super::word_break).next(), Some(joining.as_str()), "{after:?}");
    }
    for c in [' ', '1', ',', '-', '\n'] {
        assert!(super::word_break(c), "{c:?}");
    }
}
