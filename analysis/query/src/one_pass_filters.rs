//! Structured filter enrichment (ECB money, SI quantities, geo bounding boxes
//! and containment spines, KB entity linking, and relational cue widening) for
//! [`crate::OnePassQueryAnalyzer`] (`#2339`).

mod headed_length;
mod joined_cue;
mod places;

use std::collections::HashMap;
use std::sync::Arc;

use turbo_analysis::{Annotator, Document, Error, Ix, Key, Layer, Span, View};
use turbo_analysis_layers::{Currency, Date, DecimalRef, Entities, Quantities, Relation, Sentences, TimeKind, Tokens};
use turbo_entity_linker::EntityLinker;
use turbo_geo::{GeoBoundingBox, Locations};
use turbo_grammar::GRAMMAR_PERCENTS;
use turbo_numeric::money::{Decimal, EcbRates, FxRates};

use crate::extract::{DICT_ENTITIES, REGEX_ENTITIES};
use crate::model::{FilterKind, PlaceFilter, QuantityFilter, QueryFilter};
use crate::one_pass_temporal::{comparison_dash_gap, enrich_temporal};
use crate::one_pass_types::{ConvertedMoneyValue, QueryComparisonOp, StructuredFilterPayload, StructuredFilterPlan};
pub(crate) use headed_length::{add_article_heads, restore_heads, without_head};
pub(crate) use joined_cue::{
    CUE_SEPARATORS, comma_duration_cue, cue_parts, joined_comparison, joined_duration_head,
    joined_duration_head_at_value, joined_negated_head, joined_window_comparison, words_form_cue,
};

pub(crate) struct FilterEnricherConfig<'a> {
    pub(crate) ecb: Option<(&'a EcbRates, Currency, Date)>,
    pub(crate) entity_linker: Option<&'a Arc<EntityLinker>>,
}

pub(crate) fn build_structured_filters(
    doc: &Document,
    base: &[QueryFilter],
    src_tokens: &[Span],
    cfg: &FilterEnricherConfig<'_>,
) -> Result<Vec<StructuredFilterPlan>, Error> {
    let src = doc.source();
    let linked_by_span = link_entity_spans(doc, cfg.entity_linker)?;
    let mut out: Vec<StructuredFilterPlan> = Vec::with_capacity(base.len());

    for f in base {
        let unit = article_unit_word(src, src_tokens, out.last());
        let Some(plan) = plan_filter(doc, f, src_tokens, base, &linked_by_span, cfg, unit) else { continue };
        // A cue word can already be the last word of the filter before
        // it (`a min 3 days`, `3 min 5 kg`). Only one of them keeps it.
        // A place, glossary or entity mention owns nothing here: a cue
        // may still read across it (`Como mínimo 3 días`).
        let Some(prev) = out.last().filter(|p| {
            plan.span.start < p.span.end
                && p.span.end <= f.span.start
                && matches!(
                    p.payload,
                    StructuredFilterPayload::Temporal(_)
                        | StructuredFilterPayload::Money { .. }
                        | StructuredFilterPayload::Quantity { .. }
                )
        }) else {
            out.push(plan);
            continue;
        };
        if article_unit(src, src_tokens, prev, plan.span.start) {
            out.pop();
            out.push(plan);
        } else {
            let after = src_tokens.partition_point(|t| t.start < prev.span.end);
            if let Some(replanned) = plan_filter(doc, f, &src_tokens[after..], base, &linked_by_span, cfg, None) {
                out.push(replanned);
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

/// The unit word of the last planned filter when that filter is an
/// article unit (`a min`, `un min`): one duration spelled as an article
/// and one word, kept as a plain Eq unit. Its word is only its
/// article's count, so it may head this filter's comparison instead.
fn article_unit_word(src: &str, toks: &[Span], prev: Option<&StructuredFilterPlan>) -> Option<Span> {
    let prev = prev?;
    let StructuredFilterPayload::Temporal(t) = &prev.payload else { return None };
    if t.kind != TimeKind::Duration || prev.comparison != QueryComparisonOp::Eq {
        return None;
    }
    let [_, unit] = places::article_span(src, toks, prev.span)?;
    Some(unit)
}

/// Whether `prev` is an article and one unit word (`a min`, `un min`)
/// whose unit word starts at `cue`. Read alone it is one unit, but the
/// count it has is only its article, so the word it shares with the
/// next filter is that filter's comparator head (`a min 3 days`). A
/// counted unit (`3 min`) keeps its word instead.
fn article_unit(src: &str, toks: &[Span], prev: &StructuredFilterPlan, cue: u32) -> bool {
    let StructuredFilterPayload::Temporal(t) = &prev.payload else { return false };
    let Some([article, unit]) = places::article_span(src, toks, prev.span) else { return false };
    t.kind == TimeKind::Duration
        && prev.comparison == QueryComparisonOp::Eq
        && article.start == prev.span.start
        && unit.start == cue
}

/// One query filter with its comparison cue, its preposition and its
/// resolved value. Cue words are read from `toks` only, so replanning
/// on the tokens after a previous filter cannot see that filter's words.
/// `unit` is the article-unit word planned just before this filter, if
/// that is what the previous filter is; it admits the `min of` head
/// only this filter can take (see [`widen_numeric_cue`]).
fn plan_filter(
    doc: &Document,
    f: &QueryFilter,
    toks: &[Span],
    base: &[QueryFilter],
    linked_by_span: &LinkedSpanMap,
    cfg: &FilterEnricherConfig<'_>,
    unit: Option<Span>,
) -> Option<StructuredFilterPlan> {
    let src = doc.source();
    let value_span = f.span;
    match &f.kind {
        FilterKind::Temporal(t) => {
            let free = places::cue_start(src, toks, base, value_span);
            let dutch = f.evidence.instance.as_deref() == Some(crate::extract::NL_TIMES);
            let (span, value_span, comparison, adjusted) = if f.evidence.instance.as_deref()
                == Some(crate::extract::ES_TIMES)
                && crate::one_pass_temporal::recovered_day(doc, value_span, t)
            {
                (value_span, value_span, QueryComparisonOp::Range, t.clone())
            } else if let Some(headed) = headed_length::headed_length(src, value_span, t) {
                headed
            } else {
                enrich_temporal(src, &toks[free..], value_span, t.clone(), unit, dutch)?
            };
            Some(StructuredFilterPlan {
                span,
                value_span,
                surface: src[span.range()].to_owned(),
                comparison,
                evidence: f.evidence.clone(),
                payload: StructuredFilterPayload::Temporal(adjusted),
            })
        }
        FilterKind::Money(m) => {
            let (span, comparison) = widen_numeric_cue(src, toks, value_span, unit);
            let amount_f64 = m.decimal_text.parse::<f64>().unwrap_or(0.0);
            let ecb_converted = convert_money_ecb(m, amount_f64, cfg.ecb);
            Some(StructuredFilterPlan {
                span,
                value_span,
                surface: src[span.range()].to_owned(),
                comparison,
                evidence: f.evidence.clone(),
                payload: StructuredFilterPayload::Money {
                    raw: m.clone(),
                    amount_f64,
                    ecb_converted,
                    upper: None,
                    approximate: false,
                },
            })
        }
        FilterKind::Quantity(q) => {
            let (span, comparison) = widen_numeric_cue(src, toks, value_span, unit);
            let (si_base_unit, si_plain_value, si_value_f64) = lookup_si_quantity(doc, value_span, q);
            Some(StructuredFilterPlan {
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
                    upper: None,
                    approximate: false,
                },
            })
        }
        FilterKind::Place(p) => {
            let span = places::widen_place_preposition(src, toks, value_span);
            let (bbox, spine_path) = lookup_place_geo(doc, value_span, p);
            Some(StructuredFilterPlan {
                span,
                value_span,
                surface: src[span.range()].to_owned(),
                comparison: QueryComparisonOp::Eq,
                evidence: f.evidence.clone(),
                payload: StructuredFilterPayload::Place { raw: p.clone(), bbox, spine_path },
            })
        }
        FilterKind::Glossary(g) => Some(StructuredFilterPlan {
            span: value_span,
            value_span,
            surface: f.surface.clone(),
            comparison: QueryComparisonOp::Eq,
            evidence: f.evidence.clone(),
            payload: StructuredFilterPayload::Glossary(g.clone()),
        }),
        FilterKind::Entity(e) => {
            let (kb_id, provider_id, canonical_name) =
                linked_by_span.get(&(value_span.start, value_span.end)).cloned().unwrap_or((None, None, None));
            Some(StructuredFilterPlan {
                span: value_span,
                value_span,
                surface: f.surface.clone(),
                comparison: QueryComparisonOp::Eq,
                evidence: f.evidence.clone(),
                payload: StructuredFilterPayload::Entity { raw: e.clone(), kb_id, provider_id, canonical_name },
            })
        }
    }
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
        // Leave a separate dash token (U+3030) in the gap for the
        // following check, just as if the tokenizer had skipped it.
        if !words.is_empty() && gap.is_empty() && comparison_dash_gap(&src[sp.range()]) {
            continue;
        }
        // A hyphen joins two cue words, but never a cue word and the value.
        let joined = words.last().is_some_and(|(_, head)| {
            gap == "-" || (comparison_dash_gap(gap) && turbo_grammar::time::negated_less(&src[sp.range()], head))
        });
        if !joined && !gap.chars().all(|c| c.is_whitespace() || CUE_SEPARATORS.contains(&c)) {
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
    gap == "-"
        || gap.chars().all(|c| same_line_gap_char(c) || CUE_SEPARATORS.contains(&c))
        || (comparison_dash_gap(gap)
            && crate::one_pass_temporal::joins_temporal_negation(negation.1, gap, &src[cue_start as usize..], false))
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

pub(crate) fn cue_op(cue: turbo_grammar::time::ComparisonCue) -> QueryComparisonOp {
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

fn numeric_cue_words(src: &str, toks: &[Span], end: u32) -> Vec<(Span, String)> {
    let (p1, p2, p3) = prev_tokens(src, toks, end);
    // Split each word on the invisible separators, as the negated path
    // does: a head joined into one token (`at<U+2060>least`) is a cue
    // its parts spell, not a word the table cannot know.
    [p3, p2, p1]
        .into_iter()
        .flatten()
        .flat_map(|(sp, w)| {
            cue_parts(w).into_iter().map(move |(at, part)| {
                (Span::new(sp.start + at as u32, sp.start + (at + part.len()) as u32), part.to_lowercase())
            })
        })
        .collect()
}

/// Where the operand starts when a comparison head widens a numeric or
/// temporal value. `unit` is the word of an article unit planned just
/// before the value (`a min`): it admits the shared `min of` head
/// (`a min of 3 days` is `min of 3 days` Gte). The shared cue table
/// leaves `min of` to `minimum of` so a counted `5 min of 3 hours`
/// keeps its minute, so the pair is admitted here, only behind that
/// exact unit word and only from the yield path.
pub(crate) fn widen_numeric_cue(
    src: &str,
    toks: &[Span],
    val_span: Span,
    unit: Option<Span>,
) -> (Span, QueryComparisonOp) {
    if let Some(negated) = widen_negated_cue(src, toks, val_span) {
        return negated;
    }
    let prev = numeric_cue_words(src, toks, val_span.start);
    let strs: Vec<&str> = prev.iter().map(|(_, w)| w.as_str()).collect();
    if let Some((taken, cue)) = turbo_grammar::time::comparison_cue(&strs)
        && let Some((sp, _)) = prev.get(prev.len() - taken)
    {
        return (Span::new(sp.start, val_span.end), cue_op(cue));
    }
    if let Some(unit) = unit
        && prev.len() >= 2
        && let Some((sp, word)) = prev.get(prev.len() - 2)
        && word == "min"
        && sp.start == unit.start
        && prev.last().is_some_and(|(_, w)| w == "of")
    {
        return (Span::new(sp.start, val_span.end), QueryComparisonOp::Gte);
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

pub(crate) fn convert_money_ecb(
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

pub(crate) fn lookup_si_quantity(doc: &Document, val_span: Span, q: &QuantityFilter) -> (String, String, f64) {
    for key in [GRAMMAR_PERCENTS, Key::<Quantities>::DEFAULT] {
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
