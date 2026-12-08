//! Temporal layer extraction and filter-bound adjustments for [`crate::extract`].

use turbo_analysis::{Document, Key};
use turbo_analysis_layers::{
    DAY_SECONDS, Origin, Portion, Relation, Temporals, TimeGrain, TimeKind, TimeMention, Times,
};

use crate::extract::{
    ES_TIMES, evidence_for, is_subspan_of_money_or_quantity, select_non_overlapping, source_span_and_surface,
};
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
                let (start_epoch_seconds, end, start_inclusive) = filter_bounds(&m);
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

/// Half-open filter bounds. A night covers its final second, and
/// `after <day>` starts at the first instant outside that day.
fn filter_bounds(m: &TimeMention<'_>) -> (Option<i64>, Option<i64>, bool) {
    let night = |b: i64| {
        if m.grain == TimeGrain::PartOfDay && b.rem_euclid(DAY_SECONDS) == DAY_SECONDS - 1 { b + 1 } else { b }
    };
    let after_day = m.modifier.relation == Relation::After
        && m.grain == TimeGrain::Day
        && m.kind == TimeKind::DateRange
        && m.duration_ms.is_none();
    let start = m.start.map(|s| if after_day { point_end_from_grain(s, TimeGrain::Day) } else { night(s) });
    let end = m.end.map(night);
    let start_inclusive = match m.modifier.relation {
        Relation::After => !after_an_instant(m),
        Relation::More => false,
        _ => true,
    };
    (start, end, start_inclusive)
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
    fn filter_bounds_of_a_clock_a_day_and_a_duration() {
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
        assert_eq!(super::filter_bounds(&m), (Some(at), None, false));
        let day = TimeMention { kind: TimeKind::DateRange, start: Some(DAY_SECONDS), ..m };
        assert_eq!(super::filter_bounds(&day), (Some(2 * DAY_SECONDS), None, true));
        let end = Modifier { relation: Relation::After, portion: Portion::End };
        let end_of_day = TimeMention { modifier: end, start: Some(2 * DAY_SECONDS), ..m };
        assert_eq!(super::filter_bounds(&end_of_day), (Some(2 * DAY_SECONDS), None, true));
        let more =
            TimeMention { kind: TimeKind::Duration, modifier: Modifier::relation(Relation::More), start: None, ..m };
        assert_eq!(super::filter_bounds(&more), (None, None, false));
        let less = TimeMention { modifier: Modifier::relation(Relation::Less), ..more };
        assert_eq!(super::filter_bounds(&less), (None, None, true));
    }
}
