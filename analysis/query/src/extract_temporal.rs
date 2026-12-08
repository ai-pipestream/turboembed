//! Temporal layer extraction and filter-bound adjustments for [`crate::extract`].

use turbo_analysis::{Document, Key};
use turbo_analysis_layers::{
    DAY_SECONDS, Modifier, Origin, Portion, Relation, Temporals, TimeGrain, TimeKind, TimeMention, Times,
};

use crate::extract::{
    ES_TIMES, evidence_for, is_subspan_of_money_or_quantity, select_non_overlapping, source_span_and_surface,
};
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter, TemporalFilter, point_end_from_grain, resolve_temporal_value_range};

pub(crate) fn extract_temporals(doc: &Document) -> Vec<QueryFilter> {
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
                let (start_epoch_seconds, end, start_inclusive, end_shifted) = filter_bounds(&m, &surface);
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
                let computed_duration =
                    start_epoch_seconds.zip(end_epoch_seconds).map(|(s, e)| e.saturating_sub(s).saturating_mul(1_000));
                let duration_ms = if end_shifted { computed_duration } else { m.duration_ms.or(computed_duration) };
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

/// The bounds of a `turbo:times` row as a query filter reads them, whether the
/// lower bound takes its own instant in, and whether an inclusive day-to-day
/// range end was moved forward to the following midnight.
///
/// The grammar keeps the Recognizers-Text resolutions, which differ three ways:
/// - a night ends at 23:59:59 (`Part::seconds`), the only part of the day
///   that does; its exclusive end is the next midnight;
/// - `after <day>` starts at that day's midnight, as a point; `after`
///   bounds a period at its end (`after 2016` is from 2017), so the bound
///   of a day is the next midnight;
/// - a day-to-day range (`monday to friday`, `july 1 to july 10`) ends at the
///   start of the named end day, whereas a half-open filter needs the next
///   midnight; already-exclusive spans (`the first 10 days of 2026`, `from
///   january 1 to the end of march`) stay untouched.
fn filter_bounds(m: &TimeMention<'_>, surface: &str) -> (Option<i64>, Option<i64>, bool, bool) {
    let night = |b: i64| {
        if m.grain == TimeGrain::PartOfDay && b.rem_euclid(DAY_SECONDS) == DAY_SECONDS - 1 { b + 1 } else { b }
    };
    let after_day = m.modifier.relation == Relation::After
        && m.grain == TimeGrain::Day
        && m.kind == TimeKind::DateRange
        && m.duration_ms.is_none();
    let start = m.start.map(|s| if after_day { point_end_from_grain(s, TimeGrain::Day) } else { night(s) });
    let end_shifted = is_inclusive_day_range(m, surface);
    let end = m.end.map(|e| if end_shifted { point_end_from_grain(e, TimeGrain::Day) } else { night(e) });
    let start_inclusive = match m.modifier.relation {
        Relation::After => !after_an_instant(m),
        Relation::More => false,
        _ => true,
    };
    (start, end, start_inclusive, end_shifted)
}

/// Whether `m` is an explicit day-to-day range (`monday to friday`,
/// `july 1 to july 10`) whose upper bound stops at the start of its named end
/// day rather than already marking an exclusive boundary.
fn is_inclusive_day_range(m: &TimeMention<'_>, surface: &str) -> bool {
    if m.kind != TimeKind::DateRange
        || m.grain != TimeGrain::Day
        || m.modifier != Modifier::NONE
        || m.start.is_none()
        || !m.end.is_some_and(|e| e.rem_euclid(DAY_SECONDS) == 0)
    {
        return false;
    }
    let Some(rhs) = range_rhs(surface) else { return false };
    !rhs_names_portion_or_coarse_period(rhs)
}

fn range_rhs(surface: &str) -> Option<&str> {
    let words: Vec<(usize, &str)> = split_words_with_offsets(surface);
    let has_between = words.first().is_some_and(|(_, w)| w.eq_ignore_ascii_case("between"));
    let has_entre = words.first().is_some_and(|(_, w)| w.eq_ignore_ascii_case("entre"));
    for (idx, &(off, tok)) in words.iter().enumerate() {
        let is_conn = with_lowercase(tok, |l| {
            matches!(
                l,
                "to" | "through" | "thru" | "till" | "til" | "until" | "a" | "al" | "hasta" | "-" | "\u{2013}" | "~"
            ) || (has_between && l == "and")
                || (has_entre && l == "y")
        });
        if is_conn && idx > 0 && idx + 1 < words.len() {
            let rhs_start = off + tok.len();
            return Some(surface[rhs_start..].trim_start());
        }
    }
    for sep in ['\u{2013}', '~'] {
        if let Some((_, rhs)) = surface.split_once(sep)
            && !rhs.trim().is_empty()
        {
            return Some(rhs.trim());
        }
    }
    if let Some(&(off, last)) = words.last()
        && let Some((a, b)) = last.split_once('-')
        && !a.is_empty()
        && !b.is_empty()
        && !b.contains('-')
        && !(a.len() == 4 && a.bytes().all(|c| c.is_ascii_digit()) && b.len() <= 2)
    {
        return Some(&surface[off + a.len() + 1..]);
    }
    None
}

fn split_words_with_offsets(s: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = None;
    for (idx, ch) in s.char_indices() {
        if ch.is_whitespace() {
            if let Some(st) = start.take() {
                out.push((st, &s[st..idx]));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(st) = start {
        out.push((st, &s[st..]));
    }
    out
}

fn rhs_names_portion_or_coarse_period(rhs: &str) -> bool {
    let tokens: Vec<String> = rhs.split_whitespace().map(|t| t.trim_matches(',').to_lowercase()).collect();
    if tokens.is_empty() {
        return true;
    }
    let has_portion = tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "end"
                | "final"
                | "finales"
                | "fin"
                | "fines"
                | "start"
                | "beginning"
                | "principios"
                | "inicio"
                | "inicios"
                | "mid"
                | "middle"
                | "mediados"
        )
    });
    if has_portion {
        return true;
    }
    let stripped: Vec<&str> = tokens
        .iter()
        .map(String::as_str)
        .skip_while(|t| matches!(*t, "the" | "el" | "la" | "next" | "this" | "last" | "próximo" | "proximo" | "pasado"))
        .collect();
    match stripped.as_slice() {
        [
            "january" | "jan" | "february" | "feb" | "march" | "mar" | "april" | "apr" | "may" | "june" | "jun"
            | "july" | "jul" | "august" | "aug" | "september" | "sep" | "sept" | "october" | "oct" | "november" | "nov"
            | "december" | "dec" | "enero" | "febrero" | "marzo" | "abril" | "mayo" | "junio" | "julio" | "agosto"
            | "septiembre" | "setiembre" | "octubre" | "noviembre" | "diciembre" | "spring" | "summer" | "autumn"
            | "fall" | "winter",
        ] => true,
        [_, year] if year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit()) => true,
        [year] if year.len() == 4 && year.bytes().all(|b| b.is_ascii_digit()) => true,
        _ => false,
    }
}

/// Whether an `after` row is bound at an instant, which `after` leaves
/// out: a clock or `now` (hour, minute or second grain), a clock moved by
/// whole days (day grain with a clock), or the start of a period (`after
/// the start of 2016`), where the grammar keeps the start.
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

#[cfg(test)]
mod tests {
    use turbo_analysis::Span;
    use turbo_analysis_layers::{DAY_SECONDS, Modifier, Portion, Relation, TimeGrain, TimeKind, TimeMention};

    #[test]
    fn filter_bounds_of_a_clock_a_day_a_duration_and_a_day_range() {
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
        assert_eq!(super::filter_bounds(&m, ""), (Some(at), None, false, false));
        let day = TimeMention { kind: TimeKind::DateRange, start: Some(DAY_SECONDS), ..m };
        assert_eq!(super::filter_bounds(&day, "after tomorrow"), (Some(2 * DAY_SECONDS), None, true, false));
        let end = Modifier { relation: Relation::After, portion: Portion::End };
        let end_of_day = TimeMention { modifier: end, start: Some(2 * DAY_SECONDS), ..m };
        assert_eq!(super::filter_bounds(&end_of_day, ""), (Some(2 * DAY_SECONDS), None, true, false));
        let more =
            TimeMention { kind: TimeKind::Duration, modifier: Modifier::relation(Relation::More), start: None, ..m };
        assert_eq!(super::filter_bounds(&more, ""), (None, None, false, false));
        let less = TimeMention { modifier: Modifier::relation(Relation::Less), ..more };
        assert_eq!(super::filter_bounds(&less, ""), (None, None, true, false));
        let range = TimeMention {
            kind: TimeKind::DateRange,
            grain: TimeGrain::Day,
            modifier: Modifier::NONE,
            start: Some(0),
            end: Some(4 * DAY_SECONDS),
            ..m
        };
        assert_eq!(super::filter_bounds(&range, "monday to friday"), (Some(0), Some(5 * DAY_SECONDS), true, true));
        assert_eq!(super::filter_bounds(&range, "july 1-10"), (Some(0), Some(5 * DAY_SECONDS), true, true));
        assert_eq!(
            super::filter_bounds(&range, "the first 10 days of 2026"),
            (Some(0), Some(4 * DAY_SECONDS), true, false)
        );
    }
}
