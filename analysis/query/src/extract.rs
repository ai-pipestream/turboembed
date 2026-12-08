//! Extracts a [`QueryAnalysis`] with source-byte spans and [`FilterEvidence`]
//! from an analyzed [`Document`].

use turbo_analysis::{Document, Error, Ix, Key, Layer, Span, ViewId};
use turbo_analysis_layers::{
    DAY_SECONDS, Date, Entities, Language, LanguageSpans, Money, Origin, Portion, Quantities, Relation, Temporals,
    Terms as LinguisticTerms, TimeGrain, TimeKind, TimeMention, Times, Tokens,
};
use turbo_chunker::terms::{IndexedTerms, Vocabulary};
use turbo_geo::Locations;
use turbo_glossary_layers::GlossaryTerms;
use turbo_grammar::{GRAMMAR_MONEY, GRAMMAR_PERCENTS};
use turbo_stopword::Stopwords;

use crate::model::{
    EntityFilter, FilterEvidence, FilterKind, GlossaryFilter, LanguageEvidence, LanguageSpanEvidence, MoneyFilter,
    PlaceFilter, QuantityFilter, QueryAnalysis, QueryFilter, QueryTerm, TemporalFilter, point_end_from_grain,
    resolve_temporal_value_range,
};

pub(crate) const REGEX_ENTITIES: &str = "regex";
pub(crate) const DICT_ENTITIES: &str = "dict";
pub(crate) const ES_TIMES: &str = "es";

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

pub(crate) fn extract_query_analysis(doc: &Document) -> Result<QueryAnalysis, Error> {
    let language = extract_language(doc);
    let mut filters = Vec::new();
    let temporal_filters = extract_temporals(doc);
    let money_filters = extract_money(doc, &temporal_filters);
    let quantity_filters = extract_quantities(doc, &temporal_filters, &money_filters);
    let place_filters = extract_places(doc, &temporal_filters, &money_filters, &quantity_filters);
    let glossary_filters = extract_glossary(doc);

    filters.extend(temporal_filters);
    filters.extend(money_filters);
    filters.extend(quantity_filters);
    filters.extend(place_filters);
    filters.extend(glossary_filters);

    let entity_filters = extract_entities(doc, &filters);
    filters.extend(entity_filters);

    filters.sort_by_key(|f| (f.span.start, f.span.end));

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

            if let Some(ref term_str) = indexed_term {
                bm25_terms.push(term_str.clone());
                if !covered_by_filter && !is_stopword {
                    residual_terms.push(term_str.clone());
                }
            }
            if !covered_by_filter && !is_stopword && indexed_term.is_some() {
                free_text_spans.push(span);
                free_text_parts.push(src_slice);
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

fn extract_language(doc: &Document) -> Option<LanguageEvidence> {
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

fn is_subspan_of_money_or_quantity(doc: &Document, span: Span) -> bool {
    let span_len = span.end.saturating_sub(span.start);
    for key in [Key::<Money>::DEFAULT, GRAMMAR_MONEY] {
        if let Some(m) = doc.get_key(&key) {
            let view = m.spans.view();
            if m.spans.iter().any(|(_, raw)| {
                let s = doc.to_source(view, raw);
                s.overlaps(span) && s.end.saturating_sub(s.start) > span_len
            }) {
                return true;
            }
        }
    }
    for key in [Key::<Quantities>::DEFAULT, GRAMMAR_PERCENTS] {
        if let Some(q) = doc.get_key(&key) {
            let view = q.spans.view();
            if q.spans.iter().any(|(_, raw)| {
                let s = doc.to_source(view, raw);
                s.overlaps(span) && s.end.saturating_sub(s.start) > span_len
            }) {
                return true;
            }
        }
    }
    false
}

fn extract_temporals(doc: &Document) -> Vec<QueryFilter> {
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();

    let temp_key = Key::<Temporals>::DEFAULT;
    if let Some(temporals) = doc.get_key(&temp_key)
        && !temporals.spans.is_empty()
    {
        let ev = evidence_for(doc, &temp_key);
        let view = temporals.spans.view();
        for (ix, raw_span) in temporals.spans.iter() {
            let mention = temporals.get(ix);
            let (span, surface) = source_span_and_surface(doc, view, raw_span);
            if is_subspan_of_money_or_quantity(doc, span) {
                continue;
            }
            let (start_epoch_seconds, end_epoch_seconds, grain) = resolve_temporal_value_range(mention.value);
            let duration_ms =
                start_epoch_seconds.zip(end_epoch_seconds).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000));
            candidates.push((
                0,
                QueryFilter {
                    span,
                    surface,
                    evidence: ev.clone(),
                    kind: FilterKind::Temporal(TemporalFilter {
                        start_epoch_seconds,
                        end_epoch_seconds,
                        start_inclusive: true,
                        end_inclusive: false,
                        duration_ms,
                        value_text: mention.value.to_string(),
                        kind: TimeKind::DateRange,
                        grain,
                        modifier: Default::default(),
                        origin: mention.origin,
                        ambiguous: false,
                    }),
                },
            ));
        }
    }

    for time_key in [Key::<Times>::DEFAULT, Key::<Times>::named(ES_TIMES)] {
        if let Some(times) = doc.get_key(&time_key)
            && !times.spans.is_empty()
        {
            let ev = evidence_for(doc, &time_key);
            let view = times.spans.view();
            for (ix, raw_span) in times.spans.iter() {
                let m = times.get(ix);
                if m.kind == TimeKind::TimeZone {
                    continue;
                }
                let (span, surface) = source_span_and_surface(doc, view, raw_span);
                if is_subspan_of_money_or_quantity(doc, span) {
                    continue;
                }
                let (start_epoch_seconds, end, start_inclusive, end_inclusive) = filter_bounds(&m);
                let end_epoch_seconds = match (start_epoch_seconds, end) {
                    (_, Some(e)) => Some(e),
                    (Some(s), None)
                        if !matches!(m.kind, TimeKind::Duration | TimeKind::Set)
                            && m.modifier.relation == Relation::None =>
                    {
                        Some(point_end_from_grain(s, m.grain))
                    }
                    _ => None,
                };
                let duration_ms = m.duration_ms.or_else(|| {
                    start_epoch_seconds.zip(end_epoch_seconds).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000))
                });
                let origin = if is_relative_time_surface(&surface) { Origin::Relative } else { Origin::Absolute };
                candidates.push((
                    1,
                    QueryFilter {
                        span,
                        surface,
                        evidence: ev.clone(),
                        kind: FilterKind::Temporal(TemporalFilter {
                            start_epoch_seconds,
                            end_epoch_seconds,
                            start_inclusive,
                            end_inclusive,
                            duration_ms,
                            value_text: m.timex.to_owned(),
                            kind: m.kind,
                            grain: m.grain,
                            modifier: m.modifier,
                            origin,
                            ambiguous: m.ambiguous,
                        }),
                    },
                ));
            }
        }
    }

    select_non_overlapping(candidates)
}

/// The bounds of a `turbo:times` row as a query filter reads them, and
/// whether each bound takes its own instant in. The grammar keeps the
/// Recognizers-Text resolutions, which differ twice:
/// - a night ends at 23:59:59 (`Part::seconds`), the only part of the day
///   that does; its exclusive end is the next midnight;
/// - `after <day>` starts at that day's midnight, as a point; `after`
///   bounds a period at its end (`after 2016` is from 2017), so the bound
///   of a day is the next midnight. A row with a clock stays as it
///   is: `after 3pm`, or a portion such as `after the end of tomorrow`,
///   which already ends at the next midnight. So does a day range such as
///   `after the first 10 days of 2026`, which carries its duration.
///
/// The end of a period is already after the period, so an `after` bound
/// there is inclusive: `after 2016` is from `2017-01-01T00:00` on. An
/// `after` bound at an instant ([`after_an_instant`]) and a `more than`
/// duration are strict.
///
/// An `Until` bound takes its own instant in only at a clock (`<= 3pm`).
/// Elsewhere it is the exclusive end of what it names: `<= 2016` ends
/// before 2017, `<= tonight` and `<= tomorrow` before the next midnight.
fn filter_bounds(m: &TimeMention<'_>) -> (Option<i64>, Option<i64>, bool, bool) {
    let night = |b: i64| {
        if m.grain == TimeGrain::PartOfDay && b.rem_euclid(DAY_SECONDS) == DAY_SECONDS - 1 { b + 1 } else { b }
    };
    let day_point = m.grain == TimeGrain::Day && m.kind == TimeKind::DateRange && m.duration_ms.is_none();
    // A shifted date has a calendar date TIMEX and the grain of its offset.
    let after_day = m.modifier.relation == Relation::After
        && m.kind == TimeKind::DateRange
        && m.duration_ms.is_none()
        && (m.grain == TimeGrain::Day
            || (matches!(m.grain, TimeGrain::Week | TimeGrain::Month | TimeGrain::Year)
                && m.modifier.portion == Portion::Whole
                && Date::parse(m.timex).is_some()));
    // A date moved by weeks, months or years has that unit as its grain, but
    // its TIMEX names one day: `<= 3 weeks from tomorrow` ends with that day.
    let shifted_day = m.kind == TimeKind::DateRange && Date::parse(m.timex).is_some();
    let until_day =
        (day_point || shifted_day) && m.modifier.relation == Relation::Until && m.modifier.portion == Portion::Whole;
    let start = m.start.map(|s| if after_day { point_end_from_grain(s, TimeGrain::Day) } else { night(s) });
    // A whole day's last included instant precedes the next midnight.
    let end = m.end.map(|e| if until_day { point_end_from_grain(e, TimeGrain::Day) } else { night(e) });
    let start_inclusive = match m.modifier.relation {
        Relation::After => !after_an_instant(m),
        Relation::More => false,
        _ => true,
    };
    // A clock, `now` or a clock moved by days; not the start of a period.
    let at_a_clock = after_an_instant(m) && m.modifier.portion != Portion::Start;
    (start, end, start_inclusive, m.modifier.relation == Relation::Until && at_a_clock)
}

/// Whether an `after` row is bound at an instant, which `after` leaves
/// out: a clock or `now` (hour, minute or second grain), a clock moved by
/// whole days (day grain with a clock), or the start of a period (`after
/// the start of 2016`), where the grammar keeps the start. Any other
/// `after` row the grammar bounds is bound at the end of the period it
/// names, or `filter_bounds` moves it there (a whole day, a night).
fn after_an_instant(m: &TimeMention<'_>) -> bool {
    let clock = matches!(m.grain, TimeGrain::Hour | TimeGrain::Minute | TimeGrain::Second);
    let clock_moved_by_days =
        m.grain == TimeGrain::Day && m.kind == TimeKind::DateTimeRange && m.modifier.portion == Portion::Whole;
    clock || clock_moved_by_days || m.modifier.portion == Portion::Start
}

fn is_relative_time_surface(surface: &str) -> bool {
    #[rustfmt::skip]
    const RELATIVE_MARKERS: &[&str] = &[
        "ago", "ayer", "coming", "esta", "este", "hoy", "last", "mañana", "next", "now", "pasada", "pasado", "past",
        "próxima", "próximo", "this", "today", "tomorrow", "tonight", "yesterday",
    ];
    surface
        .split_whitespace()
        .any(|w| crate::lang_model::with_lowercase(w, |l| RELATIVE_MARKERS.binary_search(&l).is_ok()))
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
                if existing.iter().any(|f| f.span.overlaps(span)) {
                    continue;
                }
                let m = money.get(ix);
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
    select_non_overlapping(candidates)
}

fn extract_quantities(doc: &Document, temporals: &[QueryFilter], money: &[QueryFilter]) -> Vec<QueryFilter> {
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();
    for (priority, key) in [(0u8, Key::<Quantities>::DEFAULT), (1u8, GRAMMAR_PERCENTS)] {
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
    select_non_overlapping(candidates)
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
mod tests {
    use turbo_analysis::Span;
    use turbo_analysis_layers::{DAY_SECONDS, Modifier, Portion, Relation, TimeGrain, TimeKind, TimeMention};

    #[test]
    fn filter_bounds_of_a_clock_a_day_and_a_duration() {
        // No English rule is known to make one, but a clock moved by whole
        // days (`2 days after 5pm tomorrow` read as one point) has day grain
        // and is an instant: its bound stays, and `after` leaves it out.
        let at = DAY_SECONDS + 17 * 3_600;
        let m = TimeMention {
            span: Span::new(0, 0),
            kind: TimeKind::DateTimeRange,
            grain: TimeGrain::Day,
            modifier: Modifier { relation: Relation::After, portion: Portion::Whole },
            start: Some(at),
            end: None,
            duration_ms: None,
            ambiguous: false,
            timex: "",
        };
        assert_eq!(super::filter_bounds(&m), (Some(at), None, false, false));
        let until = TimeMention { modifier: Modifier::relation(Relation::Until), start: None, end: Some(at), ..m };
        assert_eq!(super::filter_bounds(&until), (None, Some(at), true, true));
        let day = TimeMention { kind: TimeKind::DateRange, start: Some(DAY_SECONDS), ..m };
        assert_eq!(super::filter_bounds(&day), (Some(2 * DAY_SECONDS), None, true, false));
        // `after the end of` that day is bound at the end of a period.
        let end = Modifier { relation: Relation::After, portion: Portion::End };
        let end_of_day = TimeMention { modifier: end, start: Some(2 * DAY_SECONDS), ..m };
        assert_eq!(super::filter_bounds(&end_of_day), (Some(2 * DAY_SECONDS), None, true, false));
        // `more than` a duration is strict; `less than` one has no lower bound.
        let more =
            TimeMention { kind: TimeKind::Duration, modifier: Modifier::relation(Relation::More), start: None, ..m };
        assert_eq!(super::filter_bounds(&more), (None, None, false, false));
        let less = TimeMention { modifier: Modifier::relation(Relation::Less), ..more };
        assert_eq!(super::filter_bounds(&less), (None, None, true, false));
    }
}
