//! The comparison a temporal filter makes with the words around it.

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, Relation, TimeKind};

use super::{
    anchors_nothing, apply_boundary, duration_head_relation, duration_suffix, existing_temporal_op,
    find_directional_cue, find_directional_suffix, is_unanchored, week_counted_times,
};
use crate::lang_model::{joined_negation, with_lowercase};
use crate::model::TemporalFilter;
use crate::one_pass_filters::{prev_tokens, widen_numeric_cue};
use crate::one_pass_types::QueryComparisonOp;

/// Relates the value at `val_span` to the cue, head, sign or trailing phrase
/// beside it. Gives the span that takes them in, the comparison and the
/// bounds, or `None` where [`super::enrich_temporal`] leaves the mention in
/// free text. `unit` is as it is there.
pub(super) fn relate_temporal(
    src: &str,
    toks: &[Span],
    val_span: Span,
    mut t: TemporalFilter,
    unit: Option<Span>,
) -> Option<(Span, QueryComparisonOp, TemporalFilter)> {
    if week_counted_times(src, toks, val_span, &t) {
        return None;
    }
    if is_unanchored(&t) {
        return None;
    }
    if let Some(op) = existing_temporal_op(&t) {
        return Some((val_span, op, t));
    }
    if t.kind == TimeKind::Duration && t.duration_ms.is_some() {
        // Resolve these cues after date parsing so a duration can still compose with `ago`.
        let prev = prev_tokens(src, toks, val_span.start);
        if let (Some((_, connector)), Some((cue_span, cue)), _) = prev {
            let offset = joined_negation(cue).unwrap_or(0);
            let relation =
                with_lowercase(&cue[offset..], |cue| with_lowercase(connector, |c| duration_head_relation(cue, c)));
            if let Some((relation, op)) = relation {
                t.modifier.relation = relation;
                t.start_inclusive = op != QueryComparisonOp::Gt;
                return Some((Span::new(cue_span.start + offset as u32, val_span.end), op, t));
            }
        }
        // A head joined into one token (`longer<U+2060>than 3 days`,
        // `much<U+2060>longer<U+2060>than 3 days`) or glued to its value
        // (`longer<U+2060>than<U+2060>3 days`) carries its connector
        // inside; both checks run whenever the spaced pair did not
        // match; negation and whole-token cues decline in the helper.
        let neg = prev.1.map(|(_, word)| word);
        if let (Some((sp, word)), _, _) = prev {
            let parts: Vec<(u32, &str)> = crate::one_pass_filters::cue_parts(word)
                .into_iter()
                .map(|(at, part)| (sp.start + at as u32, part))
                .rev()
                .collect();
            if let Some((span, op)) = crate::one_pass_filters::joined_duration_head(&parts, val_span, &mut t, neg) {
                return Some((span, op, t));
            }
        }
        if let Some((span, op)) =
            crate::one_pass_filters::joined_duration_head_at_value(src, toks, val_span, &mut t, neg)
        {
            return Some((span, op, t));
        }
        let (span, op) = crate::one_pass_filters::comma_duration_cue(src, toks, val_span)
            .unwrap_or_else(|| widen_numeric_cue(src, toks, val_span, unit));
        if op != QueryComparisonOp::Eq {
            // A sign (`< 3 hours`) also names the relation; a cue word leaves it.
            if let Some((at, relation)) =
                turbo_grammar::time::comparison_sign(src, val_span.start as usize, val_span.end as usize)
                && at == span.start as usize
            {
                t.modifier.relation = match relation {
                    Relation::Until | Relation::Since => relation,
                    Relation::After => Relation::More,
                    _ => Relation::Less,
                };
            }
            t.start_inclusive = op != QueryComparisonOp::Gt;
            t.end_inclusive = op == QueryComparisonOp::Lte;
            return Some((span, op, t));
        }
        if let Some((span, op)) = duration_suffix(src, toks, val_span) {
            t.end_inclusive = op == QueryComparisonOp::Lte;
            return Some((span, op, t));
        }
    }
    // A directional word or sign, also across a determiner (`<= the 1990s`),
    // makes a one-sided bound; an operand that anchors nothing stands down.
    // Look past the price sign the time window left outside a numeric
    // date or clock. Keep the original value span and source offsets.
    let mut operand = val_span;
    if matches!(t.kind, TimeKind::Date | TimeKind::DateRange | TimeKind::Time | TimeKind::DateTime)
        && src.as_bytes().get(operand.start as usize).is_some_and(u8::is_ascii_digit)
        && let Some(sign) =
            src[..operand.start as usize].chars().next_back().filter(|&c| crate::extract::is_price_sign(c))
    {
        operand.start -= sign.len_utf8() as u32;
    }
    if let Some((cue_start, kind)) = find_directional_cue(src, toks, operand, &t) {
        if t.kind == TimeKind::Duration && t.duration_ms.is_none() {
            return Some((val_span, QueryComparisonOp::Eq, t));
        }
        if anchors_nothing(&t) {
            return None;
        }
        let op = apply_boundary(&mut t, kind);
        return Some((Span::new(cue_start, val_span.end), op, t));
    }
    if t.kind != TimeKind::Duration
        && let Some((cue_end, kind)) = find_directional_suffix(src, toks, val_span, t.kind)
    {
        if anchors_nothing(&t) {
            return None;
        }
        let op = apply_boundary(&mut t, kind);
        return Some((Span::new(val_span.start, cue_end), op, t));
    }
    let mut span = val_span;
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, operand.start)
        && matches!(w1.to_ascii_lowercase().as_str(), "in" | "during" | "on")
    {
        // An ISO timestamp is a self-contained literal in the document grammar.
        // Keep its source span even in a query such as `on 2016-07-14T15:00`.
        let on_timestamp = w1.eq_ignore_ascii_case("on")
            && t.kind == TimeKind::DateTime
            && src[val_span.range()].split_once('T').is_some_and(|(date, _)| Date::parse(date).is_some());
        if !on_timestamp {
            span.start = sp1.start;
        }
    }
    let cmp = if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() {
        QueryComparisonOp::Range
    } else {
        QueryComparisonOp::Eq
    };
    Some((span, cmp, t))
}
