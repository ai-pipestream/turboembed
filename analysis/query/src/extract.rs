//! Extracts a [`QueryAnalysis`] with source-byte spans and [`FilterEvidence`]
//! from an analyzed [`Document`].

use turbo_analysis::{Annotator as _, Document, Error, Ix, Key, Layer, Span, View, ViewId};
use turbo_analysis_layers::{
    Entities, Language, LanguageSpans, Money, Quantities, Terms as LinguisticTerms, Tokens, unit::Unit,
};
use turbo_chunker::terms::{IndexedTerms, Vocabulary};
use turbo_geo::Locations;
use turbo_glossary_layers::GlossaryTerms;
use turbo_grammar::{GRAMMAR_MONEY, GRAMMAR_PERCENTS};
use turbo_stopword::Stopwords;

use crate::model::{
    EntityFilter, FilterEvidence, FilterKind, GlossaryFilter, LanguageEvidence, LanguageSpanEvidence, MoneyFilter,
    PlaceFilter, QuantityFilter, QueryAnalysis, QueryFilter, QueryTerm,
};

mod business_ranges;
mod currency;
mod day_pairs;
mod halved_money;
mod impossible_months;
mod offset_clock_tail;
mod offset_clock_text;
mod offset_day_words;
mod offset_named_day;
mod offset_periods;
mod offset_pointed_day;
mod refused_counts;
mod refused_shifts;
mod temporals;
mod written_amounts;

use currency::rejected_price;
pub(crate) use currency::{unspaced_letter, word_end};
pub(crate) use refused_counts::find_counted_ranges;
pub(crate) use refused_shifts::is_unit;
pub(crate) use written_amounts::{
    follows_bare_priced_fraction, follows_priced_amount, include_fraction, is_currency_adjacent, is_number_word,
    is_price_sign, is_vulgar, min_after_price, number_start,
};

#[cfg(test)]
use temporals::filter_bounds;

pub(crate) const REGEX_ENTITIES: &str = "regex";
pub(crate) const DICT_ENTITIES: &str = "dict";
pub(crate) const ES_TIMES: &str = "es";
pub(crate) const NL_TIMES: &str = "nl";

fn evidence_for<L: Layer>(doc: &Document, key: &Key<L>) -> FilterEvidence {
    let key_id = key.id();
    let annotator = doc.provenance(key_id).map(|p| p.annotator.to_owned()).unwrap_or_default();
    let instance = (!key.name.is_empty()).then(|| key.name.to_owned());
    FilterEvidence { layer_id: L::ID, instance, annotator }
}

fn source_span_and_surface(doc: &Document, view: ViewId, span: Span) -> (Span, String) {
    let src_span = doc.to_source(view, span);
    let surface = doc.source()[src_span.range()].to_owned();
    (src_span, surface)
}

/// Return the accepted filters in source order for both query planners.
pub(crate) fn extract_filters(doc: &Document) -> Vec<QueryFilter> {
    let mut filters = Vec::new();
    let pairs = day_pairs::from_document(doc);
    let mut temporal_filters = temporals::extract_temporals(doc, &pairs);
    let money_filters = extract_money(doc, &temporal_filters);
    let mut quantity_filters = extract_quantities(doc, &temporal_filters, &money_filters);
    quantity_filters.retain(|f| !pairs.iter().any(|p| p.span.contains(f.span)));
    // A quantity can read the same length when no time filter covers it.
    let refused = refused_shifts::drop_refused_shifts(doc, &mut temporal_filters, &mut quantity_filters);
    // Empty windows also exclude quantities such as "0 hours" inside
    // "less than 0 hours ago". The full phrase stays in free text.
    temporal_filters
        .retain(|f| !matches!(&f.kind, FilterKind::Temporal(t) if crate::one_pass_temporal::is_unanchored(t)));
    let place_filters = extract_places(doc, &temporal_filters, &money_filters, &quantity_filters);
    let glossary_filters = extract_glossary(doc);

    filters.extend(temporal_filters);
    filters.extend(money_filters);
    filters.extend(quantity_filters);
    written_amounts::drop_cut_priced_ranges(doc.source(), &mut filters);
    filters.extend(place_filters);
    filters.extend(glossary_filters);

    let entity_filters = extract_entities(doc, &filters);
    filters.extend(entity_filters);
    business_ranges::remove_rejected_suffixes(doc, &mut filters);
    crate::refused_comparison::drop_refused_moves(doc, &mut filters);
    refused_counts::drop_refused_counted_moves(doc, &mut filters, &refused);
    crate::one_pass_filters::restore_heads(doc, &mut filters);

    filters.sort_by_key(|f| (f.span.start, f.span.end));
    impossible_months::drop_impossible_months(doc, &mut filters);
    filters
}

/// Reads the analysis out of an annotated query. `terms_of` is the
/// annotator that wrote the lexical layers.
pub(crate) fn extract_query_analysis(
    doc: &Document,
    terms_of: &crate::QueryTermAnnotator,
) -> Result<QueryAnalysis, Error> {
    let language = extract_language(doc);
    let mut filters = extract_filters(doc);
    crate::one_pass_filters::add_article_heads(doc, &mut filters);

    let tokens = doc.get::<Tokens>();
    let ling_terms = doc.get::<LinguisticTerms>();
    let vocab = doc.get::<Vocabulary>();
    let indexed = doc.get::<IndexedTerms>();
    let stopwords = doc.get::<Stopwords>();

    let n_tok = tokens.map_or(0, |t| t.spans.len());
    let mut terms = Vec::with_capacity(n_tok);
    let mut bm25_terms = Vec::with_capacity(n_tok);
    let mut residual_terms = Vec::with_capacity(n_tok);
    let mut free_text_spans = Vec::with_capacity(n_tok);
    let mut free_text_parts: Vec<&str> = Vec::with_capacity(n_tok);

    if let Some(tokens) = tokens {
        let view = tokens.spans.view();
        let src = doc.source();
        let spans = tokens.spans.iter().map(|(ix, raw)| (ix.get(), doc.to_source(view, raw)));
        let covered: Vec<Span> = filters.iter().map(|f| f.span).collect();
        let source_view = doc.require(&Key::<View>::DEFAULT)?;
        let mut glued = crate::glued_words::glued_words(src, source_view, spans, &covered, |words| {
            let (_, vocab, indexed, stopwords) =
                terms_of.annotate((source_view, words, doc.require(&Key::<Language>::DEFAULT)?))?;
            Ok((vocab, indexed, stopwords))
        })?
        .into_iter()
        .peekable();
        for (tok_ix, raw_span) in tokens.spans.iter() {
            let i = tok_ix.get();
            let span = doc.to_source(view, raw_span);
            let src_slice = &src[span.range()];
            let surface = src_slice.to_owned();
            let slot = ling_terms.map(|lt| lt.get(tok_ix));
            let folded = slot.map(|s| s.folded.to_owned()).unwrap_or_else(|| surface.to_lowercase());
            let stem = slot.and_then(|s| s.stem.map(str::to_owned));
            let indexed_term = indexed
                .and_then(|ix_layer| ix_layer.term.get(i).copied().flatten())
                .and_then(|v_ix| vocab.map(|v| v.get(v_ix).to_owned()));
            let is_stopword = stopwords.and_then(|sw| sw.stop.get(i).copied()).unwrap_or(false);
            let covered_by_filter = filters.iter().any(|f| f.span.overlaps(span));
            // A stray negation cue no filter read stays, like any word a
            // stopword list does not know (`#4238`).
            let negation_kept = crate::lang_model::is_negation_word(&surface);

            if let Some(ref term_str) = indexed_term {
                bm25_terms.push(term_str.clone());
                if !covered_by_filter && (!is_stopword || negation_kept) {
                    residual_terms.push(term_str.clone());
                }
            }
            if !covered_by_filter && (!is_stopword || negation_kept) && indexed_term.is_some() {
                free_text_spans.push(span);
                free_text_parts.push(src_slice);
            }
            while let Some(word) = glued.next_if(|word| word.token == i) {
                if !word.is_stopword || crate::lang_model::is_negation_word(&src[word.span.range()]) {
                    residual_terms.push(word.term);
                    free_text_spans.push(word.span);
                    free_text_parts.push(&src[word.span.range()]);
                }
            }

            terms.push(QueryTerm {
                token_index: i,
                span,
                surface,
                folded,
                stem,
                indexed_term,
                is_stopword,
                covered_by_filter,
            });
        }
    }

    Ok(QueryAnalysis {
        query: doc.source().to_owned(),
        language,
        terms,
        bm25_terms,
        residual_terms,
        free_text_spans,
        free_text: free_text_parts.join(" "),
        filters,
    })
}

pub(crate) fn extract_language(doc: &Document) -> Option<LanguageEvidence> {
    let lang_key = Key::<Language>::DEFAULT;
    let lang = doc.get_key(&lang_key)?;
    let (best_code, best_score) = lang.best()?;
    let rankings = lang.iter().map(|(c, s)| (c.to_owned(), s)).collect();
    let evidence = evidence_for(doc, &lang_key);

    let mut spans = Vec::new();
    let span_key = Key::<LanguageSpans>::DEFAULT;
    if let Some(ls) = doc.get_key(&span_key) {
        let span_evidence = evidence_for(doc, &span_key);
        let view = ls.spans.view();
        for item in ls.iter() {
            let (src_span, surface) = source_span_and_surface(doc, view, item.span);
            spans.push(LanguageSpanEvidence {
                span: src_span,
                surface,
                code: item.code.to_owned(),
                script: item.script,
                confidence: item.confidence,
                evidence: span_evidence.clone(),
            });
        }
    }

    Some(LanguageEvidence { best_code: best_code.to_owned(), best_score, rankings, spans, evidence })
}

/// The spans the money and quantity layers read as an amount where no
/// filter in `temporals` reads a time: the `3 percent` of `rates at 3
/// percent`, and not the `5 horas` of `a las 5 horas`. An amount that
/// starts inside a figure is the end of a clock (`17:00 hours`).
fn amount_spans(doc: &Document, temporals: &[QueryFilter]) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut take = |view: ViewId, raw: Span| {
        let span = doc.to_source(view, raw);
        let inside = doc.source()[..span.start as usize].ends_with([':', '.', ',']);
        if !inside && !temporals.iter().any(|f| f.span.overlaps(span)) {
            spans.push(span);
        }
    };
    for key in [Key::<Money>::DEFAULT, GRAMMAR_MONEY] {
        if let Some(money) = doc.get_key(&key) {
            let view = money.spans.view();
            money.spans.iter().for_each(|(_, raw)| take(view, raw));
        }
    }
    for key in [GRAMMAR_PERCENTS, Key::<Quantities>::DEFAULT] {
        if let Some(quantities) = doc.get_key(&key) {
            let view = quantities.spans.view();
            quantities.spans.iter().for_each(|(_, raw)| take(view, raw));
        }
    }
    spans
}

fn extract_money(doc: &Document, existing: &[QueryFilter]) -> Vec<QueryFilter> {
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();
    for (priority, key) in [(0u8, Key::<Money>::DEFAULT), (1u8, GRAMMAR_MONEY)] {
        if let Some(money) = doc.get_key(&key)
            && !money.spans.is_empty()
        {
            let ev = evidence_for(doc, &key);
            let view = money.spans.view();
            for (ix, raw_span) in money.spans.iter() {
                let (span, surface) = source_span_and_surface(doc, view, raw_span);
                if rejected_price(doc.source(), span, key.name == GRAMMAR_MONEY.name)
                    || (key.name != GRAMMAR_MONEY.name && currency::reuses_price_sign(doc, span, existing))
                    || existing.iter().any(|f| f.span.overlaps(span))
                {
                    continue;
                }
                let m = money.get(ix);
                let (span, surface) = if key.name == GRAMMAR_MONEY.name
                    && let Some(full) = currency::with_currency_word(doc.source(), span, m.currency, &candidates)
                {
                    (full, doc.source()[full.range()].to_owned())
                } else {
                    (span, surface)
                };
                let decimal_text = money.amount(ix).to_plain_string();
                candidates.push((
                    priority,
                    QueryFilter {
                        span,
                        surface,
                        evidence: ev.clone(),
                        kind: FilterKind::Money(MoneyFilter {
                            decimal_text,
                            negative: m.negative,
                            coefficient: m.coefficient.to_owned(),
                            scale: m.scale,
                            currency: m.currency,
                            per: money.per(ix).map(str::to_owned),
                        }),
                    },
                ));
            }
        }
    }
    halved_money::read_halved_money(doc, existing, &mut candidates);
    select_non_overlapping(candidates)
}

fn extract_quantities(doc: &Document, temporals: &[QueryFilter], money: &[QueryFilter]) -> Vec<QueryFilter> {
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();
    for (priority, key) in [(0u8, GRAMMAR_PERCENTS), (1u8, Key::<Quantities>::DEFAULT)] {
        if let Some(quantities) = doc.get_key(&key)
            && !quantities.spans.is_empty()
        {
            let ev = evidence_for(doc, &key);
            let view = quantities.spans.view();
            for (ix, raw_span) in quantities.spans.iter() {
                let (span, surface) = source_span_and_surface(doc, view, raw_span);
                if temporals.iter().chain(money.iter()).any(|f| f.span.overlaps(span)) {
                    continue;
                }
                let q = quantities.get(ix);
                if joins_a_tm_range(doc.source(), span, q.unit)
                    || currency::ambiguous_measure(doc.source(), span, money)
                {
                    continue;
                }
                // The cursor can start at the denominator of `5/6 hours`.
                // Its span rules out a date but the suffix is no amount.
                if key.name == Key::<Quantities>::DEFAULT.name
                    && let Some(before) = doc.source()[..span.start as usize]
                        .trim_end_matches(crate::one_pass_filters::same_line_gap_char)
                        .strip_suffix('/')
                    && before
                        .trim_end_matches(crate::one_pass_filters::same_line_gap_char)
                        .ends_with(crate::grammar_step::digit)
                {
                    continue;
                }
                let decimal_text = quantities.value(ix).to_plain_string();
                let is_percent = quantities.is_percent(ix);
                candidates.push((
                    priority,
                    QueryFilter {
                        span,
                        surface,
                        evidence: ev.clone(),
                        kind: FilterKind::Quantity(QuantityFilter {
                            decimal_text,
                            negative: q.negative,
                            coefficient: q.coefficient.to_owned(),
                            scale: q.scale,
                            unit: q.unit.to_owned(),
                            is_percent,
                        }),
                    },
                ));
            }
        }
    }
    let mut filters = select_non_overlapping(candidates);
    let mut previous_end = 0;
    filters.retain(|filter| {
        let FilterKind::Quantity(q) = &filter.kind else { return true };
        if let Some(full) = cut_physical_amount(doc.source(), filter.span, &q.unit)
            // A slash can separate independent values: `$5 / 2 meters`,
            // `1/2 / 3 mm` (a date), or `2 m2 / 3 mm`.
            && full.start >= previous_end
            && !temporals.iter().chain(money).any(|f| f.span.overlaps(full))
        {
            return false;
        }
        previous_end = filter.span.end;
        true
    });
    written_amounts::drop_cut_amounts(doc, &mut filters);
    written_amounts::drop_halved_quantities(doc, &mut filters);
    filters
}

/// The unit grammar already reads `1/2 mm` and `1 1/2 meters` with the
/// full amount and its SI conversion. When it refuses the fraction, e.g.
/// `1/0 mm`, it can still start a new quantity at the denominator. Return
/// the span including the missing numerator, without re-parsing the unit
/// words or mistaking the slash in a speed symbol for an amount separator.
fn cut_physical_amount(src: &str, span: Span, unit: &str) -> Option<Span> {
    use crate::one_pass_filters::same_line_gap_char as gap;
    use turbo_unicode::java::is_digit;

    let slash = |c| matches!(c, '/' | '⁄' | '∕' | '／');
    let before = src[..span.start as usize].trim_end_matches(gap);
    let before = before.strip_suffix(['+', '-', '−']).unwrap_or(before).trim_end_matches(gap);
    let left = before.strip_suffix(slash)?.trim_end_matches(|c| slash(c) || gap(c));
    if !left.ends_with(is_digit) {
        return None;
    }
    let prefix = left.trim_end_matches(is_digit);
    let amount = src[span.range()].trim_start_matches(['+', '-', '−']).trim_start_matches(gap);
    let rest = amount.trim_start_matches(is_digit);
    if rest.len() == amount.len() || rest.starts_with('/') {
        return None;
    }
    // With a spaced separator, a label (`x2 / 3 mm`) and a complete
    // mixed number (`20 / 1 1/2 kg`) are independent. With no space,
    // `2 1/2 kg` in `1/2 1/2 kg` still opens at a denominator.
    if src[left.len()..span.start as usize].contains(gap)
        && (prefix.ends_with(char::is_alphabetic)
            || rest.trim_start_matches(gap).trim_start_matches(is_digit).starts_with('/'))
    {
        return None;
    }
    let unit = Unit::from_symbol(unit)?;
    match unit {
        Unit::Length(_)
        | Unit::Area(_)
        | Unit::Volume(_)
        | Unit::Weight(_)
        | Unit::Speed(_)
        | Unit::Information(_)
        | Unit::Duration(_)
        | Unit::Angle(_)
        | Unit::Frequency(_)
        | Unit::Power(_)
        | Unit::Energy(_)
        | Unit::Temperature(_)
        | Unit::Age(_) => Some(Span::new(prefix.len() as u32, span.end)),
        Unit::Rate(_) if unit.currency().is_none() => Some(Span::new(prefix.len() as u32, span.end)),
        _ => None,
    }
}

/// The text after a `t/m` gap: leading whitespace with no paragraph
/// break, as the time grammar reads the gaps around `/`. An empty gap
/// joins too (`t/m`); a blank line does not.
fn tm_gap(s: &str) -> Option<&str> {
    let end = s.find(|c: char| !turbo_unicode::whitespace::is_whitespace(c as u32)).unwrap_or(s.len());
    let (gap, rest) = s.split_at(end);
    (!turbo_grammar::engine::rule::gap_has_paragraph_break(gap)).then_some(rest)
}

/// Whether the bare `t`/`T` tonne ending at `span` is the `t` of Dutch
/// `t/m` (tot en met) between two numbers: `31 t / m 2 juli`. Spelled
/// metric-ton forms, a number glued to `m` (`2 t / m3`), and `t/m`
/// with no number after it stay units.
fn joins_a_tm_range(src: &str, span: Span, unit: &str) -> bool {
    if !unit.eq_ignore_ascii_case("t") {
        return false;
    }
    let Some(written) = src.get(span.start as usize..span.end as usize).and_then(|s| s.strip_suffix(['t', 'T'])) else {
        return false;
    };
    if written.ends_with(char::is_alphabetic) {
        return false;
    }
    let Some(after) = src.get(span.end as usize..) else { return false };
    let Some(after_slash) = tm_gap(after).and_then(|rest| rest.strip_prefix('/')) else { return false };
    let Some(after_m) = tm_gap(after_slash).and_then(|rest| rest.strip_prefix(['m', 'M'])) else { return false };
    let Some(next) = tm_gap(after_m) else { return false };
    next.len() < after_m.len() && next.starts_with(turbo_unicode::java::is_digit)
}

fn extract_places(
    doc: &Document,
    temporals: &[QueryFilter],
    money: &[QueryFilter],
    quantities: &[QueryFilter],
) -> Vec<QueryFilter> {
    let loc_key = Key::<Locations>::DEFAULT;
    let Some(locations) = doc.get_key(&loc_key) else { return Vec::new() };
    if locations.is_empty() {
        return Vec::new();
    }
    let ev = evidence_for(doc, &loc_key);
    let view = locations.spans.view();
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();

    for i in 0..locations.len() {
        let ix = Ix::new(i as u32);
        let (raw_span, entry, confidence) = locations.resolution(ix);
        let (span, surface) = source_span_and_surface(doc, view, raw_span);
        if temporals.iter().chain(money.iter()).chain(quantities.iter()).any(|f| f.span.overlaps(span)) {
            continue;
        }
        candidates.push((
            0,
            QueryFilter {
                span,
                surface,
                evidence: ev.clone(),
                kind: FilterKind::Place(PlaceFilter {
                    record_id: entry.record_id().to_owned(),
                    source: entry.source().to_owned(),
                    canonical_name: entry.name().to_owned(),
                    country_code: entry.region_code(),
                    containment: entry.containment().to_vec(),
                    feature_class: entry.feature_class().map(str::to_owned),
                    location: entry.location(),
                    population: entry.population(),
                    confidence,
                }),
            },
        ));
    }
    select_non_overlapping(candidates)
}

fn extract_glossary(doc: &Document) -> Vec<QueryFilter> {
    let key = Key::<GlossaryTerms>::DEFAULT;
    let Some(gt) = doc.get_key(&key) else { return Vec::new() };
    if gt.is_empty() {
        return Vec::new();
    }
    let ev = evidence_for(doc, &key);
    let view = gt.spans.view();
    let mut out = Vec::with_capacity(gt.len());
    for (ix, raw_span) in gt.spans.iter() {
        let i = ix.get();
        let entry_ix = gt.entry[i];
        let entry = gt.glossary.get(entry_ix);
        let (span, surface) = source_span_and_surface(doc, view, raw_span);
        out.push(QueryFilter {
            span,
            surface,
            evidence: ev.clone(),
            kind: FilterKind::Glossary(GlossaryFilter {
                id: entry.id.to_owned(),
                term: entry.term.to_owned(),
                entry_index: entry_ix.0,
            }),
        });
    }
    out
}

fn extract_entities(doc: &Document, existing: &[QueryFilter]) -> Vec<QueryFilter> {
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();
    for (priority, key) in [
        (0u8, Key::<Entities>::named(DICT_ENTITIES)),
        (1u8, Key::<Entities>::named(REGEX_ENTITIES)),
        (2u8, Key::<Entities>::DEFAULT),
    ] {
        if let Some(entities) = doc.get_key(&key)
            && !entities.spans.is_empty()
        {
            let ev = evidence_for(doc, &key);
            let view = entities.spans.view();
            for (ix, raw_span) in entities.spans.iter() {
                let i = ix.get();
                let entity_type = entities.kinds.label(entities.kind[i]);
                let (span, surface) = source_span_and_surface(doc, view, raw_span);
                // Two ambiguous price fields such as "1 200 $" are not
                // a coordinate just because neither became a money filter.
                if entity_type == "DEGREES_MIN_SEC_LAT_LON"
                    && surface.chars().all(|c| c.is_whitespace() || crate::grammar_step::digit(c))
                    && doc.source()[span.end as usize..].trim_start_matches([' ', '\t']).starts_with(is_price_sign)
                {
                    continue;
                }
                if entity_type.eq_ignore_ascii_case("location")
                    && existing.iter().any(|f| matches!(f.kind, FilterKind::Place(_)) && f.span.overlaps(span))
                {
                    continue;
                }
                if existing.iter().any(|f| !matches!(f.kind, FilterKind::Glossary(_)) && f.span.overlaps(span)) {
                    continue;
                }
                candidates.push((
                    priority,
                    QueryFilter {
                        span,
                        surface,
                        evidence: ev.clone(),
                        kind: FilterKind::Entity(EntityFilter {
                            entity_type: entity_type.to_owned(),
                            score: entities.score[i],
                        }),
                    },
                ));
            }
        }
    }
    select_non_overlapping(candidates)
}

/// Selects non-overlapping filters by preferring longer byte spans first,
/// then lower priority rank (`0` before `1`), then earlier start offset.
fn select_non_overlapping(mut candidates: Vec<(u8, QueryFilter)>) -> Vec<QueryFilter> {
    if candidates.len() <= 1 {
        return candidates.into_iter().map(|(_, f)| f).collect();
    }
    candidates.sort_by(|(pa, a), (pb, b)| {
        let len_a = a.span.end.saturating_sub(a.span.start);
        let len_b = b.span.end.saturating_sub(b.span.start);
        len_b.cmp(&len_a).then_with(|| pa.cmp(pb)).then_with(|| a.span.start.cmp(&b.span.start))
    });
    let mut kept: Vec<QueryFilter> = Vec::with_capacity(candidates.len());
    for (_, cand) in candidates {
        if kept.iter().any(|k| k.span.overlaps(cand.span)) {
            continue;
        }
        kept.push(cand);
    }
    kept.sort_by_key(|f| (f.span.start, f.span.end));
    kept
}

#[cfg(test)]
#[path = "extract_tests.rs"]
mod tests;
