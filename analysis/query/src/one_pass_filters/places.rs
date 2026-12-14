//! Resolve a possible place name at the start of a temporal comparison.

use turbo_analysis::Span;

use super::prev_tokens;
use crate::model::{FilterKind, QueryAnalysis};

/// A prior mention owns its words. A bare place candidate may be part
/// of the comparison itself (`Como mínimo`). A location phrase such as
/// `near Como` already identifies the city and ends the search.
pub(super) fn cue_start(src: &str, toks: &[Span], base: &QueryAnalysis, value: Span) -> usize {
    let floor = base
        .filters
        .iter()
        .filter(|f| f.span.end <= value.start)
        .filter(|f| !matches!(f.kind, FilterKind::Place(_)) || explicit_location(src, toks, f.span))
        .map(|f| f.span.end)
        .max();
    floor.map_or(0, |floor| toks.partition_point(|token| token.start < floor))
}

fn explicit_location(src: &str, toks: &[Span], place: Span) -> bool {
    let (Some((_, word)), prior, _) = prev_tokens(src, toks, place.start) else { return false };
    is_preposition(word)
        || word.eq_ignore_ascii_case("en")
        || word.eq_ignore_ascii_case("to")
        || word.eq_ignore_ascii_case("de") && prior.is_some_and(|(_, w)| w.eq_ignore_ascii_case("cerca"))
}

fn is_preposition(word: &str) -> bool {
    ["in", "at", "near", "around", "within"].iter().any(|p| word.eq_ignore_ascii_case(p))
}

pub(super) fn widen_place_preposition(src: &str, toks: &[Span], val_span: Span) -> Span {
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, val_span.start)
        && is_preposition(w1)
    {
        return Span::new(sp1.start, val_span.end);
    }
    val_span
}
