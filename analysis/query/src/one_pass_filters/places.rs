//! Resolve a possible place name at the start of a temporal comparison.

use turbo_analysis::Span;
use turbo_analysis_layers::TimeKind;

use super::prev_tokens;
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryAnalysis, QueryFilter};

/// A prior mention owns its words. A bare place candidate may be part
/// of the comparison itself (`Como mínimo`). A location phrase such as
/// `near Como` already identifies the city and ends the search. An
/// article unit owns nothing: its unit word is only its article's count,
/// so a comparator head after it may still read that word (`a min 3
/// days`), and the yield in `build_structured_filters` drops the unit.
pub(super) fn cue_start(src: &str, toks: &[Span], base: &QueryAnalysis, value: Span) -> usize {
    let floor = base
        .filters
        .iter()
        .filter(|f| f.span.end <= value.start)
        .filter(|f| !matches!(f.kind, FilterKind::Place(_)) || explicit_location(src, toks, f.span))
        .filter(|f| !article_unit_filter(src, toks, f))
        .map(|f| f.span.end)
        .max();
    floor.map_or(0, |floor| toks.partition_point(|token| token.start < floor))
}

/// Whether a raw filter is one duration spelled as an article and one
/// word (`a min`, `un min`). It owns no word a later comparator head
/// can share.
fn article_unit_filter(src: &str, toks: &[Span], f: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &f.kind else { return false };
    t.kind == TimeKind::Duration && article_span(src, toks, f.span).is_some()
}

/// The [article, unit] token pair when `span` is exactly an article
/// (`a`, `an`, `un`, `una`) and one word.
pub(super) fn article_span(src: &str, toks: &[Span], span: Span) -> Option<[Span; 2]> {
    let first = toks.partition_point(|s| s.start < span.start);
    let window = toks.get(first..toks.partition_point(|s| s.end <= span.end))?;
    let [article, unit]: [Span; 2] = window.try_into().ok()?;
    with_lowercase(&src[article.range()], |w| matches!(w, "a" | "an" | "un" | "una")).then_some([article, unit])
}

fn explicit_location(src: &str, toks: &[Span], place: Span) -> bool {
    let (Some((_, word)), prior, _) = prev_tokens(src, toks, place.start) else { return false };
    is_preposition(word)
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
