//! Structured filter enrichment (ECB money, SI quantities, geo bounding boxes
//! and containment spines, KB entity linking, and relational cue widening) for
//! [`crate::OnePassQueryAnalyzer`] (`#2339`).

mod places;

use std::collections::HashMap;
use std::sync::Arc;

use turbo_analysis::{Annotator, Document, Error, Ix, Key, Layer, Span, View};
use turbo_analysis_layers::{Currency, Date, DecimalRef, Entities, Quantities, Relation, Sentences, Tokens};
use turbo_entity_linker::EntityLinker;
use turbo_geo::{GeoBoundingBox, Locations};
use turbo_grammar::GRAMMAR_PERCENTS;
use turbo_numeric::money::{Decimal, EcbRates, FxRates};

use crate::extract::{DICT_ENTITIES, REGEX_ENTITIES};
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, PlaceFilter, QuantityFilter, QueryAnalysis, TemporalFilter};
use crate::one_pass_temporal::enrich_temporal;
use crate::one_pass_types::{ConvertedMoneyValue, QueryComparisonOp, StructuredFilterPayload, StructuredFilterPlan};

pub(crate) struct FilterEnricherConfig<'a> {
    pub(crate) ecb: Option<(&'a EcbRates, Currency, Date)>,
    pub(crate) entity_linker: Option<&'a Arc<EntityLinker>>,
}

pub(crate) fn build_structured_filters(
    doc: &Document,
    base: &QueryAnalysis,
    cfg: &FilterEnricherConfig<'_>,
) -> Result<Vec<StructuredFilterPlan>, Error> {
    let src = doc.source();
    let src_tokens = source_word_spans(doc);
    let linked_by_span = link_entity_spans(doc, cfg.entity_linker)?;
    let mut out = Vec::with_capacity(base.filters.len());

    for f in &base.filters {
        let value_span = f.span;
        match &f.kind {
            FilterKind::Temporal(t) => {
                let free = places::cue_start(src, &src_tokens, base, value_span);
                let (span, value_span, comparison, adjusted) =
                    enrich_temporal(src, &src_tokens[free..], value_span, t.clone());
                out.push(StructuredFilterPlan {
                    span,
                    value_span,
                    surface: src[span.range()].to_owned(),
                    comparison,
                    evidence: f.evidence.clone(),
                    payload: StructuredFilterPayload::Temporal(adjusted),
                });
            }
            FilterKind::Money(m) => {
                let (span, comparison) = widen_numeric_cue(src, &src_tokens, value_span);
                let amount_f64 = m.decimal_text.parse::<f64>().unwrap_or(0.0);
                let ecb_converted = convert_money_ecb(m, amount_f64, cfg.ecb);
                out.push(StructuredFilterPlan {
                    span,
                    value_span,
                    surface: src[span.range()].to_owned(),
                    comparison,
                    evidence: f.evidence.clone(),
                    payload: StructuredFilterPayload::Money { raw: m.clone(), amount_f64, ecb_converted },
                });
            }
            FilterKind::Quantity(q) => {
                let (span, comparison) = widen_numeric_cue(src, &src_tokens, value_span);
                let (si_base_unit, si_plain_value, si_value_f64) = lookup_si_quantity(doc, value_span, q);
                out.push(StructuredFilterPlan {
                    span,
                    value_span,
                    surface: src[span.range()].to_owned(),
                    comparison,
                    evidence: f.evidence.clone(),
                    payload: StructuredFilterPayload::Quantity {
                        raw: q.clone(),
                        si_base_unit,
                        si_plain_value,
                        si_value_f64,
                    },
                });
            }
            FilterKind::Place(p) => {
                let span = places::widen_place_preposition(src, &src_tokens, value_span);
                let (bbox, spine_path) = lookup_place_geo(doc, value_span, p);
                out.push(StructuredFilterPlan {
                    span,
                    value_span,
                    surface: src[span.range()].to_owned(),
                    comparison: QueryComparisonOp::Eq,
                    evidence: f.evidence.clone(),
                    payload: StructuredFilterPayload::Place { raw: p.clone(), bbox, spine_path },
                });
            }
            FilterKind::Glossary(g) => {
                out.push(StructuredFilterPlan {
                    span: value_span,
                    value_span,
                    surface: f.surface.clone(),
                    comparison: QueryComparisonOp::Eq,
                    evidence: f.evidence.clone(),
                    payload: StructuredFilterPayload::Glossary(g.clone()),
                });
            }
            FilterKind::Entity(e) => {
                let (kb_id, provider_id, canonical_name) =
                    linked_by_span.get(&(value_span.start, value_span.end)).cloned().unwrap_or((None, None, None));
                out.push(StructuredFilterPlan {
                    span: value_span,
                    value_span,
                    surface: f.surface.clone(),
                    comparison: QueryComparisonOp::Eq,
                    evidence: f.evidence.clone(),
                    payload: StructuredFilterPayload::Entity { raw: e.clone(), kb_id, provider_id, canonical_name },
                });
            }
        }
    }
    // Widening can turn a gazetteer hit into part of a comparison
    // (`Como mínimo 3 días`). Use the actual cue span, so a separate
    // clause (`Como. Mínimo 3 días`) keeps the city.
    if out.iter().any(|f| matches!(f.payload, StructuredFilterPayload::Place { .. })) {
        let cues: Vec<_> = out
            .iter()
            .filter(|f| f.comparison != QueryComparisonOp::Eq && f.span.start < f.value_span.start)
            .map(|f| Span::new(f.span.start, f.value_span.start))
            .collect();
        out.retain(|f| {
            !matches!(f.payload, StructuredFilterPayload::Place { .. })
                || !cues.iter().any(|cue| cue.start <= f.value_span.start && f.value_span.end <= cue.end)
        });
    }
    out.sort_by_key(|f| (f.span.start, f.span.end));
    Ok(out)
}

pub(crate) fn source_word_spans(doc: &Document) -> Vec<Span> {
    let Some(tokens) = doc.get::<Tokens>() else { return Vec::new() };
    let view = tokens.spans.view();
    tokens.spans.iter().map(|(_, s)| doc.to_source(view, s)).collect()
}

/// Whether `c` can sit in a gap between two adjacent tokens on one line.
pub(crate) fn same_line_gap_char(c: char) -> bool {
    c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32)
}

/// Whether `gap` keeps two tokens adjacent on one line.
pub(crate) fn same_line_whitespace_gap(gap: &str) -> bool {
    gap.chars().all(same_line_gap_char)
}

pub(crate) type PrevToken<'a> = Option<(Span, &'a str)>;

pub(crate) fn prev_tokens<'a>(
    src: &'a str,
    toks: &[Span],
    before_start: u32,
) -> (PrevToken<'a>, PrevToken<'a>, PrevToken<'a>) {
    let idx = toks.partition_point(|s| s.end <= before_start);
    let preceding = |offset: usize, end: u32| -> PrevToken<'a> {
        let sp = toks[idx.checked_sub(offset)?];
        if turbo_grammar::engine::lexer::in_address(src, sp.start as usize, sp.end as usize) {
            return None;
        }
        let gap = &src[sp.end as usize..end as usize];
        same_line_whitespace_gap(gap).then_some((sp, &src[sp.range()]))
    };
    let p1 = preceding(1, before_start);
    let p2 = p1.and_then(|(sp, _)| preceding(2, sp.start));
    let p3 = p2.and_then(|(sp, _)| preceding(3, sp.start));
    (p1, p2, p3)
}

/// Invisible separators that can join the words of a cue inside one
/// token or between two. The window admission and the filter widening
/// split on these same characters, so the two cannot drift apart.
pub(crate) const CUE_SEPARATORS: [char; 3] = ['\u{200b}', '\u{2060}', '\u{feff}'];

/// The words inside a token joined by [`CUE_SEPARATORS`], each with its
/// byte offset in the token. Empty parts at a doubled separator drop out.
pub(crate) fn cue_parts(token: &str) -> Vec<(usize, &str)> {
    let mut parts = Vec::new();
    let mut offset = 0;
    for part in token.split(CUE_SEPARATORS) {
        if !part.is_empty() {
            parts.push((offset, part));
        }
        offset += part.len() + token[offset + part.len()..].chars().next().map_or(0, char::len_utf8);
    }
    parts
}

/// Up to three cue words before the value, oldest first, paired with their
/// source starts. Invisible separators can join cue words inside a token
/// or attach the last cue word to the value in the same token.
pub(crate) fn prev_cue_words(src: &str, toks: &[Span], before_start: u32) -> Vec<(u32, String)> {
    let idx = toks.partition_point(|s| s.end <= before_start);
    let cue_prefix = toks.get(idx).filter(|s| s.start < before_start).and_then(|s| {
        src[s.start as usize..before_start as usize]
            .ends_with(CUE_SEPARATORS)
            .then_some(Span::new(s.start, before_start))
    });
    let mut words: Vec<(u32, String)> = Vec::new();
    let mut next_start = before_start;
    for sp in cue_prefix.into_iter().chain(toks[..idx].iter().rev().copied()) {
        if words.len() >= 3 || turbo_grammar::engine::lexer::in_address(src, sp.start as usize, sp.end as usize) {
            break;
        }
        let gap = &src[sp.end as usize..next_start as usize];
        // A hyphen joins two cue words, but never a cue word and the value.
        if !(gap.chars().all(|c| c.is_whitespace() || CUE_SEPARATORS.contains(&c)) || (gap == "-" && !words.is_empty()))
        {
            break;
        }
        let parts: Vec<(u32, String)> = cue_parts(&src[sp.range()])
            .into_iter()
            .map(|(at, p)| (sp.start + at as u32, p.to_ascii_lowercase()))
            .collect();
        for part in parts.into_iter().rev() {
            if words.len() < 3 {
                words.push(part);
            }
        }
        next_start = sp.start;
    }
    words.reverse();
    words
}

/// Whether the gap between a negation word and the cue or sign after it
/// joins them: a hyphen, or same-line whitespace and invisible
/// separators. A gap with a line or paragraph break does not join.
fn negation_gap_joins(src: &str, negation: (u32, &str), cue_start: u32) -> bool {
    let gap = &src[negation.0 as usize + negation.1.len()..cue_start as usize];
    gap == "-" || gap.chars().all(|c| same_line_gap_char(c) || CUE_SEPARATORS.contains(&c))
}

/// Whether `words`, lowercased and oldest first, are exactly one
/// comparator head: one comparison cue in the shared cue table, with
/// no word to spare, or a negated head over the `than` link the
/// duration rules also accept. The window admission and the annotator
/// exception both read a joined token through this one test, so the
/// two cannot drift apart.
pub(crate) fn words_form_cue(words: &[&str]) -> bool {
    matches!(turbo_grammar::time::comparison_cue(words), Some((taken, _)) if taken == words.len())
        || matches!(words, ["no" | "not", rel, "than"] if crate::lang_model::is_negatable_relation(rel))
}

/// The lowercased words of one joined token, by the same split the
/// widening above reads.
fn joined_words(token: &str) -> Vec<String> {
    cue_parts(token).into_iter().map(|(_, p)| p.to_lowercase()).collect()
}

/// Whether the words of one joined token form a comparison cue on
/// their own. Such a token reaches the grammar whole instead of
/// having its negation stripped like a joined time relation.
pub(crate) fn joined_comparison(token: &str) -> bool {
    let lower = joined_words(token);
    let strs: Vec<&str> = lower.iter().map(String::as_str).collect();
    words_form_cue(&strs)
}

/// Whether the words end in a comparative head the duration rules
/// accept, the joined form a token's parts can spell.
pub(crate) fn words_form_duration_head(words: &[&str]) -> bool {
    let (Some(w2), Some(w1)) = (words.get(words.len().wrapping_sub(2)), words.last()) else { return false };
    crate::one_pass_temporal::duration_head_relation(w2, w1).is_some()
}

/// Applies the duration head the cue_parts of a joined token spell
/// before `val_span` to `t`: parts ending at the value, newest first,
/// absolute offsets, when the last two form a duration head and the
/// shared cue table does not claim the token whole (so
/// `no<U+2060>less<U+2060>than` keeps its cue reading). The caller
/// owns the gap discipline (whitespace only, no line breaks, no
/// addresses), as in `prev_tokens`.
pub(crate) fn joined_duration_head(
    parts: &[(u32, &str)],
    val_span: Span,
    t: &mut TemporalFilter,
    neg_before: Option<&str>,
) -> Option<(Span, QueryComparisonOp)> {
    // A negation before the joined head (`no longer<U+2060>than 3 days`)
    // owns it: the duration rules read no head there, and the pinned
    // rows keep the plain duration beside the day end.
    if neg_before.is_some_and(|word| with_lowercase(word, |word| matches!(word, "no" | "not"))) {
        return None;
    }
    let [(_, connector), (start, cue), rest @ ..] = parts else { return None };
    let (relation, op) = with_lowercase(cue, |cue| {
        with_lowercase(connector, |link| {
            // The shared table owns complete cues, including uppercase
            // joined negations. Keep offsets in the original source.
            let complete = match rest {
                [] => words_form_cue(&[cue, link]),
                [(_, first)] => with_lowercase(first, |first| words_form_cue(&[first, cue, link])),
                _ => false,
            };
            if complete { None } else { crate::one_pass_temporal::duration_head_relation(cue, link) }
        })
    })?;
    t.modifier.relation = relation;
    t.start_inclusive = op != QueryComparisonOp::Gt;
    Some((Span::new(*start, val_span.end), op))
}

/// [`joined_duration_head`] for a head joined with its value into the
/// token the value starts (`longer<U+2060>than<U+2060>3 days`), which
/// `prev_tokens` cannot reach; the token's parts ending at the value
/// read with the same gap discipline as the walk-back in
/// `widen_numeric_cue`.
pub(crate) fn joined_duration_head_at_value(
    src: &str,
    toks: &[Span],
    val_span: Span,
    t: &mut TemporalFilter,
    neg_before: Option<&str>,
) -> Option<(Span, QueryComparisonOp)> {
    let idx = toks.partition_point(|s| s.end <= val_span.start);
    let sp = *toks.get(idx).filter(|s| s.start < val_span.start)?;
    let parts: Vec<(u32, &str)> = cue_parts(&src[sp.range()])
        .into_iter()
        .filter(|(at, part)| sp.start as usize + at + part.len() <= val_span.start as usize)
        .rev()
        .map(|(at, part)| (sp.start + at as u32, part))
        .collect();
    joined_duration_head(&parts, val_span, t, neg_before)
}

/// Whether a joined token may enter a time window: its own words are
/// a comparator head, or they become one with the negation just
/// before the token or the `than` just after it, the two neighbours
/// that can complete a negated head. The same [`words_form_cue`]
/// test decides every form.
pub(crate) fn joined_window_comparison(token: &str, before: Option<&str>, after: Option<&str>) -> bool {
    let base = joined_words(token);
    let neg = before.filter(|w| w.eq_ignore_ascii_case("no") || w.eq_ignore_ascii_case("not")).map(str::to_lowercase);
    let than = after.filter(|w| w.eq_ignore_ascii_case("than")).map(str::to_lowercase);
    let mut forms = vec![base.clone()];
    if let Some(neg) = &neg {
        forms.push(std::iter::once(neg.clone()).chain(base.iter().cloned()).collect());
    }
    if let Some(than) = &than {
        forms.push(base.iter().cloned().chain(std::iter::once(than.clone())).collect());
        if let Some(neg) = &neg {
            forms.push(
                std::iter::once(neg.clone()).chain(base.iter().cloned()).chain(std::iter::once(than.clone())).collect(),
            );
        }
    }
    forms.iter().any(|form| words_form_cue(&form.iter().map(String::as_str).collect::<Vec<_>>()))
        || words_form_duration_head(&base.iter().map(String::as_str).collect::<Vec<_>>())
}

/// Where the operand starts when a mention's leading `<` or `>` compares
/// nothing in the whole text. A window that starts inside a bracketed
/// field or a markup tag (`ago> 2017` of `<2 days ago> 2017`, `5">2016`
/// of `<td class="c 5">2016`) shows the grammar the closing sign without
/// its opening one.
///
/// The mention holds one sign: a `<` or `>` with its own `=`, glued or
/// spaced, or a Unicode sign. After an ASCII sign, a second `=` belongs
/// to the operand: English reads `=2016` as a year, so `>= =2016` is
/// `>=` before that year, and the whole text is asked about the sign
/// before `=2016`.
pub(crate) fn refused_sign_operand(text: &str, start: u32, end: u32) -> Option<u32> {
    let surface = &text[start as usize..end as usize];
    let mut rest = surface.chars();
    let sign = rest.next().filter(|c| matches!(c, '<' | '>' | '\u{2264}' | '\u{2265}' | '\u{2a7d}' | '\u{2a7e}'))?;
    let mut operand = rest.as_str().trim_start();
    if matches!(sign, '<' | '>')
        && let Some(after_equals) = operand.strip_prefix('=')
    {
        operand = after_equals.trim_start();
    }
    let operand = end - operand.len() as u32;
    let sign = turbo_grammar::time::comparison_sign(text, operand as usize, end as usize);
    sign.is_none_or(|(at, _)| at != start as usize).then_some(operand)
}

fn cue_op(cue: turbo_grammar::time::ComparisonCue) -> QueryComparisonOp {
    use turbo_grammar::time::ComparisonCue::{Gt, Gte, Lt, Lte};
    match cue {
        Gt => QueryComparisonOp::Gt,
        Gte => QueryComparisonOp::Gte,
        Lt => QueryComparisonOp::Lt,
        Lte => QueryComparisonOp::Lte,
    }
}

/// A negated bound (`no more than`, `not over`) joined by a hyphen, an
/// invisible separator, or same-line whitespace between the negation
/// and its cue. A separator can also join the negation and its cue
/// inside a single token.
fn widen_negated_cue(src: &str, toks: &[Span], val_span: Span) -> Option<(Span, QueryComparisonOp)> {
    let words = prev_cue_words(src, toks, val_span.start);
    let strs: Vec<&str> = words.iter().map(|(_, w)| w.as_str()).collect();
    let (taken, cue) = turbo_grammar::time::comparison_cue(&strs)?;
    // This joined reading is only for a head that starts with its
    // negation, as it was before the cue table was shared.
    let first = words.len().checked_sub(taken)?;
    if !matches!(strs[first], "no" | "not") {
        return None;
    }
    // The negation joins its cue only across a hyphen, same-line
    // whitespace or an invisible separator, not a line break.
    if let Some((next, _)) = words.get(first + 1)
        && !negation_gap_joins(src, (words[first].0, words[first].1.as_str()), *next)
    {
        return None;
    }
    Some((Span::new(words[first].0, val_span.end), cue_op(cue)))
}

pub(crate) fn widen_numeric_cue(src: &str, toks: &[Span], val_span: Span) -> (Span, QueryComparisonOp) {
    if let Some(negated) = widen_negated_cue(src, toks, val_span) {
        return negated;
    }
    let (p1, p2, p3) = prev_tokens(src, toks, val_span.start);
    // Split each word on the invisible separators, as the negated path
    // does: a head joined into one token (`at<U+2060>least`) is a cue
    // its parts spell, not a word the table cannot know.
    let prev: Vec<(Span, String)> = [p3, p2, p1]
        .into_iter()
        .flatten()
        .flat_map(|(sp, w)| {
            cue_parts(w).into_iter().map(move |(at, part)| {
                (Span::new(sp.start + at as u32, sp.start + (at + part.len()) as u32), part.to_lowercase())
            })
        })
        .collect();
    let strs: Vec<&str> = prev.iter().map(|(_, w)| w.as_str()).collect();
    if let Some((taken, cue)) = turbo_grammar::time::comparison_cue(&strs)
        && let Some((sp, _)) = prev.get(prev.len() - taken)
    {
        return (Span::new(sp.start, val_span.end), cue_op(cue));
    }
    // A head joined with its value into one token (`over<U+2060>3`)
    // keeps its cue in the token the value starts, which prev_tokens
    // cannot reach: walk back from there with the same gap discipline
    // (whitespace, no line breaks), splitting joined words as the
    // negated path does. Words are newest first; the cue reads at the
    // tail, as in prev_cue_words.
    let idx = toks.partition_point(|s| s.end <= val_span.start);
    let mut joined: Vec<(u32, String)> = Vec::new();
    let mut end = val_span.start;
    if let Some(sp) = toks.get(idx).filter(|s| s.start < val_span.start) {
        for (at, part) in cue_parts(&src[sp.range()]).into_iter().rev() {
            if sp.start as usize + at + part.len() > val_span.start as usize {
                continue;
            }
            if joined.len() < 3 {
                joined.push((sp.start + at as u32, part.to_lowercase()));
            }
        }
        end = sp.start;
    }
    for sp in toks[..idx].iter().rev().copied() {
        if joined.len() >= 3 || turbo_grammar::engine::lexer::in_address(src, sp.start as usize, sp.end as usize) {
            break;
        }
        let gap = &src[sp.end as usize..end as usize];
        if !gap.chars().all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32)) {
            break;
        }
        for (at, part) in cue_parts(&src[sp.range()]).into_iter().rev() {
            if joined.len() < 3 {
                joined.push((sp.start + at as u32, part.to_lowercase()));
            }
        }
        end = sp.start;
    }
    joined.reverse();
    let jstrs: Vec<&str> = joined.iter().map(|(_, w)| w.as_str()).collect();
    if jstrs != strs
        && let Some((taken, cue)) = turbo_grammar::time::comparison_cue(&jstrs)
        && let Some(&(start, _)) = joined.get(joined.len() - taken)
    {
        return (Span::new(start, val_span.end), cue_op(cue));
    }
    let idx = toks.partition_point(|s| s.end <= val_span.start);
    let floor = toks[..idx].last().map_or(0, |s| s.end as usize);
    if let Some((at, relation)) =
        turbo_grammar::time::comparison_sign(src, val_span.start as usize, val_span.end as usize)
        && at >= floor
        && !turbo_grammar::engine::lexer::in_address(src, at, val_span.start as usize)
        // A negated sign (`not < $50`) is left as a plain value, as a
        // negated word cue with no flip of its own is.
        && !toks[..toks.partition_point(|t| t.end as usize <= at)].last().is_some_and(|t| {
            let w = &src[t.range()];
            !turbo_grammar::engine::lexer::in_address(src, t.start as usize, t.end as usize)
                && (w.eq_ignore_ascii_case("no") || w.eq_ignore_ascii_case("not"))
                && negation_gap_joins(src, (t.start, w), at as u32)
        })
    {
        let op = match relation {
            Relation::Until => QueryComparisonOp::Lte,
            Relation::Since => QueryComparisonOp::Gte,
            Relation::After => QueryComparisonOp::Gt,
            _ => QueryComparisonOp::Lt,
        };
        return (Span::new(at as u32, val_span.end), op);
    }
    (val_span, QueryComparisonOp::Eq)
}

fn convert_money_ecb(
    m: &crate::model::MoneyFilter,
    raw_f64: f64,
    ecb: Option<(&EcbRates, Currency, Date)>,
) -> Option<ConvertedMoneyValue> {
    let (rates, target, as_of) = ecb?;
    if m.currency == target {
        return Some(ConvertedMoneyValue {
            currency: target,
            decimal_text: m.decimal_text.clone(),
            amount_f64: raw_f64,
        });
    }
    let dec_ref = DecimalRef { negative: m.negative, digits: &m.coefficient, scale: i64::from(m.scale) };
    let mut out = Decimal::default();
    let ok = FxRates::convert(rates, dec_ref, m.currency, target, as_of, &mut out).ok()?;
    if !ok {
        return None;
    }
    let decimal_text = out.as_ref().to_plain_string();
    let amount_f64 = decimal_text.parse::<f64>().unwrap_or(0.0);
    Some(ConvertedMoneyValue { currency: target, decimal_text, amount_f64 })
}

fn lookup_si_quantity(doc: &Document, val_span: Span, q: &QuantityFilter) -> (String, String, f64) {
    for key in [Key::<Quantities>::DEFAULT, GRAMMAR_PERCENTS] {
        let Some(layer) = doc.get_key(&key) else { continue };
        let view = layer.spans.view();
        for (ix, raw) in layer.spans.iter() {
            if doc.to_source(view, raw) == val_span {
                let i = ix.get();
                let base = layer.base_unit.get(i);
                let (u, dref) = if base.is_empty() {
                    (layer.unit(ix), layer.value(ix))
                } else {
                    (base, layer.normalized_value(ix))
                };
                let plain = dref.to_plain_string();
                let f = plain.parse::<f64>().unwrap_or(0.0);
                return (u.to_owned(), plain, f);
            }
        }
    }
    let f = q.decimal_text.parse::<f64>().unwrap_or(0.0);
    (q.unit.clone(), q.decimal_text.clone(), f)
}

fn lookup_place_geo(doc: &Document, val_span: Span, p: &PlaceFilter) -> (Option<GeoBoundingBox>, String) {
    let mut bbox = None;
    if let Some(locs) = doc.get::<Locations>() {
        let view = locs.spans.view();
        for i in 0..locs.len() {
            let ix = Ix::new(i as u32);
            if doc.to_source(view, locs.spans.get(ix)) == val_span {
                let (_, entry, _) = locs.resolution(ix);
                bbox = entry.bounding_box();
                break;
            }
        }
    }
    let mut parts = Vec::new();
    if let Some(cc) = p.country_code {
        parts.push(cc.as_str().to_owned());
    }
    parts.extend(p.containment.iter().cloned());
    parts.push(p.canonical_name.clone());
    (bbox, parts.join("/"))
}

type LinkedSpanMap = HashMap<(u32, u32), (Option<String>, Option<String>, Option<String>)>;

fn link_entity_spans(doc: &Document, linker: Option<&Arc<EntityLinker>>) -> Result<LinkedSpanMap, Error> {
    let mut map = HashMap::new();
    let Some(linker) = linker else { return Ok(map) };
    let view = doc.require(&Key::<View>::DEFAULT)?;
    let sentences = doc.get::<Sentences>();
    let tokens = doc.get::<Tokens>();
    for key in [Key::<Entities>::named(DICT_ENTITIES), Key::<Entities>::named(REGEX_ENTITIES), Key::<Entities>::DEFAULT]
    {
        let Some(entities) = doc.get_key(&key) else { continue };
        if entities.spans.is_empty() {
            continue;
        }
        let (linked,) = linker.annotate((view, entities, sentences, tokens, None, None, None, None))?;
        let eview = entities.spans.view();
        for (ix, raw) in entities.spans.iter() {
            let sp = doc.to_source(eview, raw);
            let row = linked.get(Ix::new(ix.get() as u32));
            if let Some(kb_id) = row.kb_id {
                let provider = (!row.provider_id.is_empty()).then(|| row.provider_id.to_owned());
                let canonical = (!row.canonical_name.is_empty()).then(|| row.canonical_name.to_owned());
                map.entry((sp.start, sp.end)).or_insert((Some(kb_id.to_owned()), provider, canonical));
            }
        }
    }
    Ok(map)
}
