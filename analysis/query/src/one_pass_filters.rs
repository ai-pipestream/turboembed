//! Structured filter enrichment (ECB money, SI quantities, geo bounding boxes
//! and containment spines, KB entity linking, and relational cue widening) for
//! [`crate::OnePassQueryAnalyzer`] (`#2339`).

use std::collections::HashMap;
use std::sync::Arc;

use turbo_analysis::{Annotator, Document, Error, Ix, Key, Layer, Span, View};
use turbo_analysis_layers::{Currency, Date, DecimalRef, Entities, Quantities, Relation, Sentences, Tokens};
use turbo_entity_linker::EntityLinker;
use turbo_geo::{GeoBoundingBox, Locations};
use turbo_grammar::GRAMMAR_PERCENTS;
use turbo_numeric::money::{Decimal, EcbRates, FxRates};

use crate::extract::{DICT_ENTITIES, REGEX_ENTITIES};
use crate::model::{FilterKind, PlaceFilter, QuantityFilter, QueryAnalysis};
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
                let (span, value_span, comparison, adjusted) = enrich_temporal(src, &src_tokens, value_span, t.clone());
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
                let span = widen_place_preposition(src, &src_tokens, value_span);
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

const INVISIBLE_CUE_SEPARATORS: [char; 3] = ['\u{200b}', '\u{2060}', '\u{feff}'];

/// Up to three cue words before the value, oldest first, paired with their
/// source starts. Invisible separators can join cue words inside a token
/// or attach the last cue word to the value in the same token.
fn prev_cue_words(src: &str, toks: &[Span], before_start: u32) -> Vec<(u32, String)> {
    let idx = toks.partition_point(|s| s.end <= before_start);
    let cue_prefix = toks.get(idx).filter(|s| s.start < before_start).and_then(|s| {
        src[s.start as usize..before_start as usize]
            .ends_with(INVISIBLE_CUE_SEPARATORS)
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
        if !(gap.chars().all(|c| c.is_whitespace() || INVISIBLE_CUE_SEPARATORS.contains(&c))
            || (gap == "-" && !words.is_empty()))
        {
            break;
        }
        let text = &src[sp.range()];
        let mut parts: Vec<(u32, String)> = Vec::new();
        let mut offset = 0usize;
        for part in text.split(INVISIBLE_CUE_SEPARATORS) {
            if !part.is_empty() {
                parts.push((sp.start + offset as u32, part.to_ascii_lowercase()));
            }
            offset += part.len();
            if offset < text.len() {
                offset += text[offset..].chars().next().map_or(0, char::len_utf8);
            }
        }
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
    gap == "-" || gap.chars().all(|c| same_line_gap_char(c) || INVISIBLE_CUE_SEPARATORS.contains(&c))
}

/// A negated bound (`no more than`, `not over`) joined by a hyphen, an
/// invisible separator, or same-line whitespace between the negation
/// and its cue. A separator can also join the negation and its cue
/// inside a single token.
fn widen_negated_cue(src: &str, toks: &[Span], val_span: Span) -> Option<(Span, QueryComparisonOp)> {
    let words = prev_cue_words(src, toks, val_span.start);
    if let [(sp3, w3), (sp2, w2), (_, w1)] = words.as_slice() {
        let op = match (w3.as_str(), w2.as_str(), w1.as_str()) {
            ("no" | "not", "less" | "fewer" | "lower", "than") => Some(QueryComparisonOp::Gte),
            ("no" | "not", "more" | "greater" | "higher", "than") => Some(QueryComparisonOp::Lte),
            _ => None,
        };
        if let Some(op) = op.filter(|_| negation_gap_joins(src, (*sp3, w3), *sp2)) {
            return Some((Span::new(*sp3, val_span.end), op));
        }
    }
    if let [(sp2, w2), (sp1, w1)] = &words[words.len().saturating_sub(2)..] {
        let op = match (w2.as_str(), w1.as_str()) {
            ("no" | "not", "over" | "above" | "exceeding") => Some(QueryComparisonOp::Lte),
            ("no" | "not", "under" | "below") => Some(QueryComparisonOp::Gte),
            ("no", "less") => Some(QueryComparisonOp::Gte),
            ("no", "more") => Some(QueryComparisonOp::Lte),
            _ => None,
        };
        if let Some(op) = op.filter(|_| negation_gap_joins(src, (*sp2, w2), *sp1)) {
            return Some((Span::new(*sp2, val_span.end), op));
        }
    }
    None
}

pub(crate) fn widen_numeric_cue(src: &str, toks: &[Span], val_span: Span) -> (Span, QueryComparisonOp) {
    if let Some(negated) = widen_negated_cue(src, toks, val_span) {
        return negated;
    }
    let (p1, p2, p3) = prev_tokens(src, toks, val_span.start);
    if let (Some((_, w1)), Some((_, w2)), Some((sp3, w3))) = (p1, p2, p3) {
        let l1 = w1.to_lowercase();
        let l2 = w2.to_lowercase();
        let l3 = w3.to_lowercase();
        let three_word = match (l3.as_str(), l2.as_str(), l1.as_str()) {
            ("no" | "not", "less" | "fewer" | "lower", "than") | ("por", "lo", "menos") => Some(QueryComparisonOp::Gte),
            ("no" | "not", "more" | "greater" | "higher", "than") => Some(QueryComparisonOp::Lte),
            _ => None,
        };
        if let Some(op) = three_word {
            return (Span::new(sp3.start, val_span.end), op);
        }
    }
    if let (Some((_, w1)), Some((sp2, w2))) = (p1, p2) {
        let l1 = w1.to_lowercase();
        let l2 = w2.to_lowercase();
        let two_word = match (l2.as_str(), l1.as_str()) {
            ("no" | "not", "over" | "above" | "exceeding") => Some(QueryComparisonOp::Lte),
            ("no" | "not", "under" | "below") => Some(QueryComparisonOp::Gte),
            ("more" | "greater" | "higher", "than") => Some(QueryComparisonOp::Gt),
            ("less" | "fewer" | "lower", "than") => Some(QueryComparisonOp::Lt),
            ("at", "least") | ("no", "less") | ("al", "menos") | ("como", "mínimo" | "minimo") => {
                Some(QueryComparisonOp::Gte)
            }
            ("at", "most") | ("up", "to") | ("no", "more") | ("como", "máximo" | "maximo") => {
                Some(QueryComparisonOp::Lte)
            }
            _ => None,
        };
        if let Some(op) = two_word {
            return (Span::new(sp2.start, val_span.end), op);
        }
    }
    if let Some((sp1, w1)) = p1 {
        let l1 = w1.to_ascii_lowercase();
        let one_word = match l1.as_str() {
            "over" | "above" | "exceeding" | ">" => Some(QueryComparisonOp::Gt),
            "min" | "minimum" | ">=" | "\u{2265}" | "\u{2a7e}" => Some(QueryComparisonOp::Gte),
            "under" | "below" | "<" => Some(QueryComparisonOp::Lt),
            "max" | "maximum" | "<=" | "\u{2264}" | "\u{2a7d}" => Some(QueryComparisonOp::Lte),
            _ => None,
        };
        if let Some(op) = one_word {
            return (Span::new(sp1.start, val_span.end), op);
        }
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

fn widen_place_preposition(src: &str, toks: &[Span], val_span: Span) -> Span {
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, val_span.start)
        && matches!(w1.to_ascii_lowercase().as_str(), "in" | "at" | "near" | "around" | "within")
    {
        return Span::new(sp1.start, val_span.end);
    }
    val_span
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
