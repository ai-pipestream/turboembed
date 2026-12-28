//! A length the time grammar read together with its comparison head.
//!
//! The rules that extract, mask and refuse filters read a length from its
//! number, or from the `more than` right before it, so they see it that way
//! ([`without_head`]), and a length that still stands after them gets its
//! whole head back ([`restore_heads`]).

use turbo_analysis::{Document, Key, Span};
use turbo_analysis_layers::{Relation, TimeKind, TimeMention, Times};
use turbo_grammar::engine::lexer::comparison_dash;
use turbo_grammar::time::{ComparisonCue, length_head};

use super::places::{cue_start, explicit_location};
use super::{CUE_SEPARATORS, prev_tokens, same_line_gap_char, source_word_spans};
use crate::extract::{ES_TIMES, NL_TIMES};
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter, TemporalFilter};
use crate::move_head::is_mas;
use crate::one_pass_temporal::enrich_temporal;
use crate::one_pass_types::QueryComparisonOp;

/// The byte of `surface` its length starts at and what its head states,
/// when the mention is a length the grammar read under a head.
fn head_of(surface: &str, kind: TimeKind, relation: Relation) -> Option<(usize, ComparisonCue)> {
    (kind == TimeKind::Duration && relation != Relation::None).then(|| length_head(surface))?
}

/// The comparison a negation stands before in `head` (`more than` in `no
/// more than`, `menos de`, `meer dan`), which reads with its length alone:
/// its byte and its relation.
fn negated_comparison(head: &str) -> Option<(usize, Relation)> {
    let end = head.find(|c: char| !c.is_ascii_alphabetic())?;
    ["no", "not", "niet"].iter().any(|n| head[..end].eq_ignore_ascii_case(n)).then_some(())?;
    let at = end + head[end..].find(char::is_alphabetic)?;
    let mut words = head[at..].split_whitespace();
    let (cue, link) = (words.next()?, words.next()?);
    let relation = with_lowercase(cue, |cue| {
        with_lowercase(link, |link| match (cue, link) {
            ("more", "than") | ("meer" | "langer", "dan") => Some(Relation::More),
            ("less", "than") | ("menos", "de") | ("minder" | "korter", "dan") => Some(Relation::Less),
            (cue, "de") if is_mas(cue) => Some(Relation::More),
            _ => None,
        })
    })?;
    Some((at, relation))
}

/// The byte a headed length starts at for the rules that read it without
/// its head, and the relation it has there.
fn reading_without_head(surface: &str, kind: TimeKind, relation: Relation) -> Option<(usize, Relation)> {
    let (at, _) = head_of(surface, kind, relation)?;
    Some(negated_comparison(&surface[..at]).unwrap_or((at, Relation::None)))
}

/// The span and surface of a mention with no comparison head before its
/// length, or with the comparison a negation stands before, and `m` as that
/// reading. Any other mention is unchanged.
pub(crate) fn without_head(span: Span, surface: String, m: &mut TimeMention<'_>) -> (Span, String) {
    let Some((at, relation)) = reading_without_head(&surface, m.kind, m.modifier.relation) else {
        return (span, surface);
    };
    m.modifier.relation = relation;
    (Span::new(span.start + at as u32, span.end), surface[at..].to_owned())
}

/// Whether the head at `start` goes on to its left with a word the time
/// window left out: the negation of `not at most 3 days`, spaced or joined,
/// or the article of `a maximum of 3 days`. The words before a plain length
/// state the whole head there.
fn opens_mid_head(src: &str, start: u32) -> bool {
    let before = src[..start as usize]
        .trim_end_matches(|c: char| same_line_gap_char(c) || CUE_SEPARATORS.contains(&c) || comparison_dash(c));
    let word = before.rfind(|c: char| !c.is_alphabetic()).map_or(before, |at| {
        let next = at + before[at..].chars().next().map_or(0, char::len_utf8);
        &before[next..]
    });
    ["no", "not", "niet", "a", "un"].iter().any(|w| word.eq_ignore_ascii_case(w))
}

/// Gives each length in `filters` the head the grammar read before it: the
/// filter covers the head and states its relation. A place the head names
/// (`Como minimo`) goes, unless a location phrase owns it (`near Como
/// minimo 3 days`): there, where another value ends in the head, and where
/// the head [opens in its middle](opens_mid_head), the length stays plain.
pub(crate) fn restore_heads(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    for key in [Key::<Times>::DEFAULT, Key::<Times>::named(ES_TIMES), Key::<Times>::named(NL_TIMES)] {
        let Some(times) = doc.get_key(&key) else { continue };
        for (ix, raw) in times.spans.iter() {
            let m = times.get(ix);
            if m.kind != TimeKind::Duration || m.modifier.relation == Relation::None {
                continue;
            }
            let span = doc.to_source(times.spans.view(), raw);
            let Some((at, _)) = reading_without_head(&src[span.range()], m.kind, m.modifier.relation) else { continue };
            if opens_mid_head(src, span.start) {
                continue;
            }
            let length = Span::new(span.start + at as u32, span.end);
            let in_head = |f: &QueryFilter| f.span.start < length.start && span.start < f.span.end;
            if filters.iter().filter(|f| in_head(f)).any(|f| match f.kind {
                FilterKind::Place(_) => explicit_location(src, &source_word_spans(doc), f.span),
                FilterKind::Temporal(_) | FilterKind::Money(_) | FilterKind::Quantity(_) => true,
                _ => false,
            }) {
                continue;
            }
            let plain = filters.iter_mut().find_map(|f| match &mut f.kind {
                FilterKind::Temporal(t) if f.span == length && t.kind == TimeKind::Duration => {
                    Some((&mut f.span, &mut f.surface, t))
                }
                _ => None,
            });
            let Some((covered, surface, t)) = plain else { continue };
            *covered = span;
            *surface = src[span.range()].to_owned();
            t.modifier.relation = m.modifier.relation;
            // A length has no end to leave out: `no more than 3 days` takes
            // 3 days in.
            t.start_inclusive = true;
            t.end_inclusive = m.modifier.relation == Relation::Until;
            filters.retain(|f| !(matches!(f.kind, FilterKind::Place(_)) && in_head(f)));
        }
    }
}

/// Gives a length after `the` the relation word before the article (`after
/// the 2000 mins`), as the one-pass plan reads it. The article makes the
/// number a length and no year, and without its relation the query profile
/// would ask for exactly 2000 minutes. A head that another value ends in
/// stays that value's.
pub(crate) fn add_article_heads(doc: &Document, filters: &mut [QueryFilter]) {
    let src = doc.source();
    let the = |f: &QueryFilter| src[..f.span.start as usize].trim_end_matches(same_line_gap_char).ends_with(['e', 'E']);
    let plain = |f: &QueryFilter| {
        matches!(&f.kind, FilterKind::Temporal(t)
            if t.kind == TimeKind::Duration && t.modifier.relation == Relation::None && the(f))
    };
    if !filters.iter().any(plain) {
        return;
    }
    let toks = source_word_spans(doc);
    for i in 0..filters.len() {
        let f = &filters[i];
        let FilterKind::Temporal(t) = &f.kind else { continue };
        let article = prev_tokens(src, &toks, f.span.start).0;
        if !plain(f) || !article.is_some_and(|(_, word)| word.eq_ignore_ascii_case("the")) {
            continue;
        }
        let free = cue_start(src, &toks, filters, f.span);
        let Some((span, _, op, _)) = enrich_temporal(src, &toks[free..], f.span, t.clone(), None, false) else {
            continue;
        };
        let relation = match op {
            QueryComparisonOp::Gt => Relation::More,
            QueryComparisonOp::Gte => Relation::Since,
            QueryComparisonOp::Lt => Relation::Less,
            QueryComparisonOp::Lte => Relation::Until,
            _ => continue,
        };
        // A bound after the length (`the 2 weeks or more`) stays out of the
        // profile, as it does with no article.
        if span.start >= f.span.start
            || filters.iter().any(|other| other.span.start < f.span.start && span.start < other.span.end)
        {
            continue;
        }
        let f = &mut filters[i];
        f.span = span;
        f.surface = src[span.range()].to_owned();
        if let FilterKind::Temporal(t) = &mut f.kind {
            t.modifier.relation = relation;
            t.start_inclusive = op != QueryComparisonOp::Gt;
            t.end_inclusive = op == QueryComparisonOp::Lte;
        }
    }
}

/// The filter of a length mention that starts with its head (`no more
/// than 3 days`, `niet meer dan 3 dagen`): the mention is the whole
/// filter and the value starts after the head. The operator names the
/// inequality, so the filter carries no relation, as when the head is
/// read from the words before a plain length.
pub(super) fn headed_length(
    src: &str,
    mention: Span,
    t: &TemporalFilter,
) -> Option<(Span, Span, QueryComparisonOp, TemporalFilter)> {
    let (at, cue) = head_of(&src[mention.range()], t.kind, t.modifier.relation)?;
    let op = match cue {
        ComparisonCue::Gt => QueryComparisonOp::Gt,
        ComparisonCue::Gte => QueryComparisonOp::Gte,
        ComparisonCue::Lt => QueryComparisonOp::Lt,
        ComparisonCue::Lte => QueryComparisonOp::Lte,
    };
    let mut t = t.clone();
    t.modifier.relation = Relation::None;
    t.start_inclusive = op != QueryComparisonOp::Gt;
    t.end_inclusive = op == QueryComparisonOp::Lte;
    Some((mention, Span::new(mention.start + at as u32, mention.end), op, t))
}
