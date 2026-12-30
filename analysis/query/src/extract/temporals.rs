//! Extracts temporal [`QueryFilter`]s from `turbo:temporal` and `turbo:times`
//! layers, resolving half-open filter bounds and leading `no`/`not` negations.

use turbo_analysis::{Document, Key, Span};
use turbo_analysis_layers::{
    DAY_SECONDS, Money, Ordinals, Origin, Portion, Quantities, Relation, Temporals, TimeGrain, TimeKind, TimeMention,
    Times, Tokens,
};
use turbo_grammar::time::zone::{self, Region};
use turbo_grammar::{GRAMMAR_MONEY, GRAMMAR_PERCENTS};

use super::{ES_TIMES, NL_TIMES, evidence_for, joins_a_tm_range, select_non_overlapping, source_span_and_surface};
use crate::model::{FilterKind, QueryFilter, TemporalFilter, point_end_from_grain, resolve_temporal_value_range};
use crate::one_pass_filters::{source_word_spans, without_head};
use crate::one_pass_temporal::{existing_temporal_op, is_unanchored, negate_temporal};
use crate::one_pass_types::QueryComparisonOp;

/// The season's own year is no filter of its own: do not let a different
/// time layer substitute the entire year for `verano de 2020` or `zomer 2020`.
fn season_year(src: &str, span: Span) -> bool {
    use crate::lang_model::{compose_es_accents, with_lowercase};
    if span.end - span.start != 4 || !src[span.range()].bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    fn previous(prefix: &str) -> Option<(&str, &str)> {
        let trimmed = prefix.trim_end();
        if trimmed.len() == prefix.len() || turbo_grammar::engine::paragraph_break_in(&prefix[trimmed.len()..]) {
            return None;
        }
        let word = trimmed
            .rsplit(|c: char| {
                !c.is_alphanumeric() && c != '_' && !turbo_unicode::category::general_category(c).is_mark()
            })
            .next()?;
        Some((&trimmed[..trimmed.len() - word.len()], word))
    }
    let Some((prefix, last)) = previous(&src[..span.start as usize]) else { return false };
    let (before, season, link) = if with_lowercase(last, |w| matches!(w, "of" | "de" | "van")) {
        let Some((before, word)) = previous(prefix) else { return false };
        (before, word, Some(last))
    } else {
        (prefix, last, None)
    };
    with_lowercase(season, |w| turbo_grammar::lang::season_before_year(&compose_es_accents(w), link))
        && !turbo_grammar::engine::lexer::in_address(src, before.len(), before.len() + season.len())
}

/// Whether a money mention really starts at source offset `at`, in
/// either money layer the document carries. The priced-minutes
/// guard asks this before a code that is not in capitals may
/// suppress minutes, so the call stays the money reader's own.
fn money_starts_at(doc: &Document, at: usize) -> bool {
    for key in [Key::<Money>::DEFAULT, GRAMMAR_MONEY] {
        if let Some(m) = doc.get_key(&key) {
            let view = m.spans.view();
            if m.spans.iter().any(|(_, raw)| doc.to_source(view, raw).start as usize == at) {
                return true;
            }
        }
    }
    false
}

/// Whether `f` is a season that takes only a part of `span`.
fn season_inside(f: &QueryFilter, span: Span) -> bool {
    matches!(&f.kind, FilterKind::Temporal(t) if t.grain == TimeGrain::Season)
        && f.span != span
        && span.contains(f.span)
}

/// The byte length of a mention without its leading comparison sign: a
/// `<` or `>` with a glued or spaced `=`, or a one-character sign, and
/// the horizontal space after it.
fn unsigned_len(src: &str, span: Span) -> u32 {
    let horizontal = |c: char| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32);
    let surface = &src[span.range()];
    let rest = if let Some(after) = surface.strip_prefix(['<', '>']) {
        after.trim_start_matches(horizontal).strip_prefix('=').unwrap_or(after)
    } else if let Some(after) = surface.strip_prefix(['\u{2264}', '\u{2265}', '\u{2a7d}', '\u{2a7e}']) {
        after
    } else {
        surface
    };
    rest.trim_start_matches(horizontal).len() as u32
}

/// Whether a longer money or quantity reading covers the time mention at
/// `span`. For a signed `length`, the leading sign goes to whichever
/// reading wins, since a quantity widens over it too, so the sign does
/// not decide which one wins: `≤ 3 dagen oud` is the age `3 dagen oud`,
/// as `<= 3 dagen oud` is.
fn is_subspan_of_money_or_quantity(doc: &Document, span: Span, length: bool) -> bool {
    let span_len = span.end.saturating_sub(span.start);
    let value_len = if length { unsigned_len(doc.source(), span) } else { span_len };
    for key in [Key::<Money>::DEFAULT, GRAMMAR_MONEY] {
        if let Some(m) = doc.get_key(&key) {
            let view = m.spans.view();
            if m.spans.iter().any(|(_, raw)| {
                let s = doc.to_source(view, raw);
                s.overlaps(span)
                    && (s.end.saturating_sub(s.start) > span_len
                        || (length && super::currency::borrows_group(doc.source(), s, span)))
                    && !super::rejected_price(doc.source(), s, key.name == GRAMMAR_MONEY.name)
                    && (key.name == GRAMMAR_MONEY.name || !super::currency::reuses_price_sign(doc, s, &[]))
            }) {
                return true;
            }
        }
    }
    for key in [Key::<Quantities>::DEFAULT, GRAMMAR_PERCENTS] {
        if let Some(q) = doc.get_key(&key) {
            let view = q.spans.view();
            if q.spans.iter().any(|(ix, raw)| {
                let s = doc.to_source(view, raw);
                if !s.overlaps(span) {
                    return false;
                }
                // A refused fraction still masks a date inside its amount
                // (`1/0 m`). Its suffix must not hide a longer date starting
                // before the numerator (`1/2/2026 meters`).
                if let Some(full) = super::cut_physical_amount(doc.source(), s, q.unit(ix)) {
                    return full.contains(span);
                }
                s.end.saturating_sub(s.start) > value_len && !joins_a_tm_range(doc.source(), s, q.unit(ix))
            }) {
                return true;
            }
        }
    }
    false
}

/// One language can read the digits of `el 15-20` as a clock range even
/// when the Spanish grammar leaves them alone. Check the source before a
/// leading cue such as `desde` can extend that candidate into a bound.
fn spanish_day_numbers(src: &str, span: Span) -> bool {
    let surface = &src[span.range()];
    let Some(first) = surface.find(|c: char| c.is_ascii_digit()) else { return false };
    let Some((left, right)) = surface[first..].split_once(turbo_unicode::props::dash) else { return false };
    let horizontal = |c: char| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32);
    let digits = |s: &str| (1..=2).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(left.trim_end_matches(horizontal)) || !digits(right.trim_start_matches(horizontal)) {
        return false;
    }

    let boundary =
        |c: char| !c.is_alphanumeric() && c != '_' && !turbo_unicode::category::general_category(c).is_mark();
    let prefix = &src[..span.start as usize + first];
    let before = prefix.trim_end_matches(horizontal);
    if before.len() == prefix.len() {
        return false;
    }
    let article = before.rsplit(boundary).next().unwrap_or_default();
    if !["el", "los", "al", "del"].iter().any(|word| article.eq_ignore_ascii_case(word)) {
        return false;
    }

    // A zone or unit can sit outside the clock span, as in `el 15-20 CET`.
    let suffix = src[span.end as usize..].trim_start_matches(horizontal);
    let unit = suffix.split(boundary).next().unwrap_or_default();
    if unit.starts_with(|c: char| c.is_alphabetic()) && crate::spanish_clock::hour_unit(unit) {
        return false;
    }
    let Some(found) = zone::at(suffix, 0, Region::Unspecified) else { return true };
    let name = &suffix[found.start..found.end];
    // Without a region, require capitals for ambiguous abbreviations.
    // In particular, lowercase pt after a number can mean points.
    (found.zone == zone::Zone::Unresolved && !name.bytes().all(|b| b.is_ascii_uppercase()))
        || suffix[..found.end].chars().any(|c| turbo_unicode::whitespace::is_line_break(c as u32))
}

/// Whether the surface is ASCII digits with a bare `a`: the Spanish
/// feminine ordinal ending (`1a`, `2a`), which the English grammar reads
/// as an a.m. clock (`1a` is 1 a.m.).
fn digit_a_clock(surface: &str) -> bool {
    let bytes = surface.as_bytes();
    bytes.len() >= 2
        && matches!(bytes[bytes.len() - 1], b'a' | b'A')
        && bytes[..bytes.len() - 1].iter().all(|b| b.is_ascii_digit())
}

/// Words after which `<digits>a` is the a.m. clock, in English (`at 5a`,
/// `from 7a`, `opens 7a`) and in Spanish (`a las 5a`, `desde las 7a`).
const CLOCK_CUES: &[&str] = &[
    "a", "after", "around", "at", "before", "by", "closes", "desde", "from", "hasta", "las", "opens", "since", "til",
    "till", "to", "until",
];

/// Whether a clock cue stands right before `span` on the same line: a
/// word of [`CLOCK_CUES`], or `a la` (`a la 1a`). After one, `<digits>a`
/// keeps the a.m. clock that every profile reads, so the Spanish
/// ordinal stands down only where nothing calls for a clock.
fn clock_cue_before(src: &str, span: Span) -> bool {
    let word_before = |end: usize| {
        let head = src[..end].trim_end_matches([' ', '\t']);
        let word = head.rsplit(|c: char| !c.is_alphanumeric()).next().unwrap_or_default();
        (!word.is_empty()).then(|| (head.len() - word.len(), word))
    };
    let Some((at, word)) = word_before(span.start as usize) else { return false };
    crate::lang_model::with_lowercase(word, |w| CLOCK_CUES.contains(&w))
        || (word.eq_ignore_ascii_case("la") && word_before(at).is_some_and(|(_, w)| w.eq_ignore_ascii_case("a")))
}

/// Whether another digit clock follows `span` after `a` or `hasta` (`de
/// 5a a 7a`, `5a hasta 7p`): the first end of a clock range keeps its
/// clock as the second, after its cue, does.
fn clock_range_follows(src: &str, span: Span) -> bool {
    // Punctuation between the first clock and its connector (`5a, a 7a`),
    // or a closing quote after the second clock (`de 5a a 7a»`), does
    // not end the range.
    let punct =
        |c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '"' | '\'' | '»' | '”' | '’');
    let mut words = src[span.end as usize..].split([' ', '\t']).filter(|w| !w.is_empty());
    let clock = |w: &str| {
        let bytes = w.trim_end_matches(punct).as_bytes();
        // A meridiem clock in the grammar is one or two hour digits up
        // to 12 (`Clock::new` caps an Am or Pm hour at 12), so `0`,
        // `00` and `12` stand and `13` and beyond hold no clock.
        (2..=3).contains(&bytes.len())
            && matches!(bytes[bytes.len() - 1], b'a' | b'A' | b'p' | b'P')
            && bytes[..bytes.len() - 1].iter().all(|b| b.is_ascii_digit())
            && bytes[..bytes.len() - 1].iter().fold(0u8, |h, b| h * 10 + (b - b'0')) <= 12
    };
    // Only a comma can sit before the connector. Sentence punctuation
    // and closing quotes or brackets end the first ordinal's phrase.
    words.by_ref().find(|w| *w != ",").is_some_and(|w| {
        (w.eq_ignore_ascii_case("a") || w.eq_ignore_ascii_case("hasta")) && words.next().is_some_and(clock)
    })
}

/// Whether an ordinal mention covers exactly `span`: in a Spanish query
/// `<digits>a` is the feminine ordinal (`1a edición`, `la 5a`), never
/// the English a.m. clock on the same bytes.
fn covered_by_ordinal(doc: &Document, span: Span) -> bool {
    let Some(ordinals) = doc.get::<Ordinals>() else { return false };
    let view = ordinals.spans.view();
    ordinals.spans.iter().any(|(_, raw)| doc.to_source(view, raw) == span)
}

/// Whether an ordinal indicator follows `span`, after an optional
/// period: the digits of `la 2.ª quincena` are an ordinal, never an hour.
fn ordinal_mark_follows(src: &str, span: Span) -> bool {
    let rest = &src[span.end as usize..];
    rest.strip_prefix('.').unwrap_or(rest).starts_with(['º', 'ª'])
}

pub(super) fn extract_temporals(doc: &Document, pairs: &[super::day_pairs::Refusal]) -> Vec<QueryFilter> {
    let mut candidates: Vec<(u8, QueryFilter)> = Vec::new();
    let mut offsets = Vec::new();

    let temp_key = Key::<Temporals>::DEFAULT;
    if let Some(temporals) = doc.get_key(&temp_key)
        && !temporals.spans.is_empty()
    {
        let ev = evidence_for(doc, &temp_key);
        let view = temporals.spans.view();
        for (ix, raw_span) in temporals.spans.iter() {
            // A date prefix is never an independent day filter inside a
            // timestamp. The time grammar owns the complete literal, even
            // when a malformed fractional tail prevents resolution.
            if raw_span.end - raw_span.start == 10
                && turbo_analysis_layers::Date::parse(&doc.text(view)[raw_span.range()]).is_some()
                && let Some(tail) = doc.text(view)[raw_span.end as usize..].strip_prefix(['T', 't'])
                && tail.strip_prefix(':').unwrap_or(tail).starts_with(|c: char| c.is_ascii_digit())
            {
                continue;
            }
            let mention = temporals.get(ix);
            let (span, surface) = source_span_and_surface(doc, view, raw_span);
            if is_subspan_of_money_or_quantity(doc, span, false) {
                continue;
            }
            let (start_epoch_seconds, end_epoch_seconds, grain) = resolve_temporal_value_range(mention.value);
            let duration_ms =
                start_epoch_seconds.zip(end_epoch_seconds).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000));
            let filter = TemporalFilter {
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
            };
            // A range row that resolved to no epoch bound and no duration
            // binds nothing: no filter stands and the mention stays free
            // text, as in the one-pass profile.
            if is_unanchored(&filter) {
                continue;
            }
            candidates
                .push((1, QueryFilter { span, surface, evidence: ev.clone(), kind: FilterKind::Temporal(filter) }));
        }
    }

    for time_key in [Key::<Times>::DEFAULT, Key::<Times>::named(ES_TIMES), Key::<Times>::named(NL_TIMES)] {
        if let Some(times) = doc.get_key(&time_key)
            && !times.spans.is_empty()
        {
            let dutch = time_key.name == NL_TIMES;
            let english = time_key.name.is_empty();
            let language = match (english, dutch) {
                (true, _) => super::offset_periods::Language::English,
                (_, true) => super::offset_periods::Language::Dutch,
                _ => super::offset_periods::Language::Spanish,
            };
            let ev = evidence_for(doc, &time_key);
            let view = times.spans.view();
            for (ix, raw_span) in times.spans.iter() {
                let mut m = times.get(ix);
                if m.kind == TimeKind::TimeZone {
                    continue;
                }
                let (span, surface) = source_span_and_surface(doc, view, raw_span);
                let (span, surface) = without_head(span, surface, &mut m);
                if m.kind == TimeKind::TimeRange && spanish_day_numbers(doc.source(), span) {
                    continue;
                }
                if english
                    && m.kind == TimeKind::Time
                    && digit_a_clock(&surface)
                    && covered_by_ordinal(doc, span)
                    && !clock_cue_before(doc.source(), span)
                    && !clock_range_follows(doc.source(), span)
                {
                    continue;
                }
                // "a day_1" begins an identifier. An ideograph or kana can
                // start another word without a space, as in "2 hours会议".
                if m.kind == TimeKind::Duration
                    && surface.ends_with(char::is_alphabetic)
                    && !super::word_end(doc.source(), span.end as usize)
                    && !doc.source()[span.end as usize..].starts_with(super::unspaced_letter)
                {
                    continue;
                }
                // The 1200 of `max € 1200 min 60 m2` is a price.
                if m.kind == TimeKind::Duration
                    && super::min_after_price(doc.source(), span, |at| money_starts_at(doc, at))
                {
                    continue;
                }
                if m.kind == TimeKind::Time && ordinal_mark_follows(doc.source(), span) {
                    continue;
                }
                if is_subspan_of_money_or_quantity(doc, span, m.kind == TimeKind::Duration) {
                    continue;
                }
                let (start_epoch_seconds, end, start_inclusive, end_inclusive) = filter_bounds(&m);
                let end_epoch_seconds = match (start_epoch_seconds, end) {
                    (_, Some(e)) => Some(e),
                    (Some(s), None)
                        if !matches!(m.kind, TimeKind::Duration | TimeKind::Set)
                            && matches!(m.modifier.relation, Relation::None | Relation::Approx) =>
                    {
                        Some(point_end_from_grain(s, m.grain))
                    }
                    _ => None,
                };
                let duration_ms = m.duration_ms.or_else(|| {
                    start_epoch_seconds.zip(end_epoch_seconds).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000))
                });
                let origin = if m.relative { Origin::Relative } else { Origin::Absolute };
                // For the same span, prefer a resolved Dutch date, with or without
                // a clock, over a generic numeric reading.
                let dated = matches!(m.kind, TimeKind::Date | TimeKind::DateTime);
                // A Spanish clock cue distinguishes `a las 14h` from the
                // English duration on the same bytes. Keep bare `14h` a duration.
                // `hrs` is an English unit too: the Spanish clock of `a las
                // 15 hrs` stands over the English length on the same bytes.
                let clock = time_key.name == ES_TIMES
                    && m.kind == TimeKind::Time
                    && (surface.get(surface.len().saturating_sub(4)..).is_some_and(|w| w.eq_ignore_ascii_case(" hrs"))
                        || crate::spanish_clock::joined_hour(&surface)
                            && doc.get::<Tokens>().filter(|t| t.spans.view() == view).is_some_and(|tokens| {
                                let (starts, ends) = tokens.spans.columns();
                                starts.binary_search(&raw_span.start).is_ok_and(|i| {
                                    crate::spanish_clock::hour_abbreviation(doc.text(view), starts, ends, i)
                                })
                            }));
                let priority = if clock || (dutch && dated && m.start.is_some()) { 0 } else { 2 };
                let filter = TemporalFilter {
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
                };
                offsets.extend(super::offset_periods::bare_offset(span, &surface, &m, language));
                // Reject failed ranges early so a valid endpoint can still
                // win. A single date must first mask nested readings such
                // as the bare year inside "30 de febrero de 2026".
                // The same applies to a Spanish datetime. Its year and
                // clock can each have a reading in another time layer.
                // An empty relative comparison masks the numeric reading
                // inside it, such as "0 days ago" in "less than 0 days ago".
                if m.kind != TimeKind::Date
                    && !(time_key.name == ES_TIMES && dated)
                    && !strict_window(&filter)
                    && is_unanchored(&filter)
                {
                    // `winter 2025` is English and Dutch: the English season
                    // is no filter inside a Dutch phrase that dates none
                    // (`tot eind winter 2025`).
                    if dutch {
                        candidates.retain(|(_, f)| !season_inside(f, span));
                    }
                    continue;
                }
                candidates.push((
                    priority,
                    QueryFilter { span, surface, evidence: ev.clone(), kind: FilterKind::Temporal(filter) },
                ));
            }
        }
    }

    candidates.retain(|(_, f)| {
        !super::written_amounts::priced_partial_temporal(doc.source(), f)
            && !matches!(&f.kind, FilterKind::Temporal(t) if t.grain == TimeGrain::Year && season_year(doc.source(), f.span))
    });
    super::day_pairs::arbitrate(pairs, &mut candidates);
    let mut filters = select_non_overlapping(candidates);
    // A bare `to date` adds no filter, and neither does `year to date`
    // after another kind of year the window hides from the grammar.
    filters.retain(|f| !bare_to_date(doc.source(), f) && !other_year_to_date(doc.source(), f));
    super::written_amounts::drop_cut_amounts(doc, &mut filters);
    super::written_amounts::drop_hundred_halves(doc, &mut filters);
    // An offset is read beside the clocks that stay: the `15` of `at 15
    // euro a month ago` is dropped above, and an amount is no clock.
    if !offsets.is_empty() {
        let amounts = super::amount_spans(doc, &filters);
        super::offset_periods::settle(doc.source(), &mut filters, &offsets, &amounts);
    }
    // An unresolved strict window still masks nested quantity readings
    // until the caller has selected quantities.
    filters.retain(|f| !matches!(&f.kind, FilterKind::Temporal(t) if is_unanchored(t) && !strict_window(t)));
    negate_one_sided_bounds(doc, &mut filters);
    filters
}

/// Whether `text` is these words and no more, each one of its
/// alternatives in any letter case.
fn is_phrase(text: &str, phrase: &[&[&str]]) -> bool {
    let mut words = text.split_whitespace();
    phrase.iter().all(|any| words.next().is_some_and(|w| any.iter().any(|a| w.eq_ignore_ascii_case(a))))
        && words.next().is_none()
}

/// `to date`, `till date` or `til date` read alone: the reference day as an upper
/// bound with no start said. `May to date` and `from May 5 to date` are
/// one filter each, and keep theirs.
fn bare_to_date(src: &str, filter: &QueryFilter) -> bool {
    is_phrase(&src[filter.span.range()], &[&["to", "till", "til"], &["date"]])
}

/// `year to date` after another year of some kind: `last fiscal year to
/// date`. The grammar refuses the phrase after those words, and the
/// window hides them from it, so the refusal is made here.
fn other_year_to_date(src: &str, filter: &QueryFilter) -> bool {
    const KINDS: &[&str] = &["fiscal", "financial", "tax", "school", "academic", "calendar"];
    const PICKS: &[&str] = &["last", "previous", "prior", "past", "next", "following", "coming", "upcoming"];
    let is = |word: Option<&str>, any: &[&str]| word.is_some_and(|w| any.iter().any(|a| w.eq_ignore_ascii_case(a)));
    let mut before = src[..filter.span.start as usize].split_whitespace().rev();
    is_phrase(&src[filter.span.range()], &[&["year"], &["to"], &["date"]])
        && is(before.next(), KINDS)
        && is(before.next(), PICKS)
}

fn strict_window(t: &TemporalFilter) -> bool {
    if t.kind == TimeKind::DateRange && t.modifier.relation == Relation::Less {
        return true;
    }
    t.origin == Origin::Relative
        && !t.value_text.is_empty()
        && matches!(t.kind, TimeKind::DateRange | TimeKind::DateTimeRange)
        && matches!(t.modifier.relation, Relation::Before | Relation::After)
}

/// The comparison a `no` or `not` before this filter can flip: a
/// one-sided bound, or a window between a moved point and now.
fn negatable(t: &TemporalFilter) -> Option<QueryComparisonOp> {
    let op = existing_temporal_op(t)?;
    (t.start_epoch_seconds.is_some() != t.end_epoch_seconds.is_some() || op == QueryComparisonOp::Range).then_some(op)
}

fn negate_one_sided_bounds(doc: &Document, filters: &mut [QueryFilter]) {
    if !filters.iter().any(|f| matches!(&f.kind, FilterKind::Temporal(t) if negatable(t).is_some())) {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let mut prev_end = 0u32;
    for filter in filters {
        let FilterKind::Temporal(t) = &mut filter.kind else {
            prev_end = prev_end.max(filter.span.end);
            continue;
        };
        if let Some(op) = negatable(t) {
            let dutch = filter.evidence.instance.as_deref() == Some(NL_TIMES);
            let (span, _, negated) = negate_temporal(src, &toks, filter.span, op, t.clone(), dutch);
            if span != filter.span && span.start >= prev_end {
                filter.span = span;
                filter.surface = src[span.range()].to_owned();
                *t = negated;
            }
        }
        prev_end = prev_end.max(filter.span.end);
    }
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
/// An `after` window that the grammar ends at now (`less than 3 hours
/// ago`) takes now in.
pub(super) fn filter_bounds(m: &TimeMention<'_>) -> (Option<i64>, Option<i64>, bool, bool) {
    let night = |b: i64| {
        if m.grain == TimeGrain::PartOfDay && b.rem_euclid(DAY_SECONDS) == DAY_SECONDS - 1 { b + 1 } else { b }
    };
    // The grammar gives a date shifted by weeks, months or years day grain.
    let day_point = m.grain == TimeGrain::Day && m.kind == TimeKind::DateRange && m.duration_ms.is_none();
    let after_day = m.modifier.relation == Relation::After && day_point;
    // A day said loosely is taken in like the day itself (`until around July 20`).
    let until_day = day_point
        && m.modifier.relation == Relation::Until
        && matches!(m.modifier.portion, Portion::Whole | Portion::Approx);
    let start = m.start.map(|s| if after_day { point_end_from_grain(s, TimeGrain::Day) } else { night(s) });
    // A whole day's last included instant precedes the next midnight.
    let end = m.end.map(|e| if until_day { point_end_from_grain(e, TimeGrain::Day) } else { night(e) });
    // A counted stretch that the grammar opened at one edge (`na komende
    // 3 uur`) keeps its length, which no clock does: its edge is the end
    // of a period whatever the unit, as a sign bounds it (`> komende 3
    // uur`).
    let stretch_edge = m.duration_ms.is_some()
        && m.start.is_some() != m.end.is_some()
        && matches!(m.kind, TimeKind::DateRange | TimeKind::DateTimeRange);
    let start_inclusive = match m.modifier.relation {
        Relation::After => stretch_edge || !after_an_instant(m),
        Relation::More => false,
        _ => true,
    };
    // A clock, `now` or a clock moved by days; not the start of a period.
    let at_a_clock = !stretch_edge && after_an_instant(m) && m.modifier.portion != Portion::Start;
    let up_to_now = m.modifier.relation == Relation::After && m.start.is_some() && m.end.is_some();
    // `until` a duration takes its length in (`<= 3 days` is at most 3
    // days); `until` a counted clock window ends at the window's end,
    // which the bound leaves out, as a closed window's did. The end of
    // an instant the bound keeps (`as late as 2026-07-14T15:00`).
    // `<=` before the start of a period is bound at that start, an
    // instant, and takes it in: the upper mirror of `after` there, which
    // leaves the same instant out.
    let at_a_start = m.modifier.relation == Relation::Until && m.modifier.portion == Portion::Start;
    let end_inclusive = match (m.kind, m.modifier.relation) {
        (TimeKind::Duration, Relation::Until) => true,
        (TimeKind::DateTimeRange, Relation::Until) => m.duration_ms.is_none() && (at_a_clock || at_a_start),
        _ => at_a_start || (at_a_clock && (m.modifier.relation == Relation::Until || up_to_now)),
    };
    (start, end, start_inclusive, end_inclusive)
}

/// Whether an `after` row is bound at an instant, which `after` leaves
/// out: a clock or `now` (hour, minute or second grain), a clock moved by
/// whole days (day grain with a clock), or the start of a period (`after
/// the start of 2016`), where the grammar keeps the start. Any other
/// `after` row the grammar bounds is bound at the end of the period it
/// names, or `filter_bounds` moves it there (a whole day, a night). A date
/// moved by days, weeks, months or years is a whole day too: `after 2 weeks
/// from today` is bound at the end of that day.
fn after_an_instant(m: &TimeMention<'_>) -> bool {
    let clock = matches!(m.grain, TimeGrain::Hour | TimeGrain::Minute | TimeGrain::Second);
    let clock_moved_by_days =
        m.grain == TimeGrain::Day && m.kind == TimeKind::DateTimeRange && m.modifier.portion == Portion::Whole;
    clock || clock_moved_by_days || m.modifier.portion == Portion::Start
}
