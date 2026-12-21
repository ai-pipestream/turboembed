//! Arbitrate selected refusals from the full owning chart against windowed
//! readings of the numeric, English, Spanish and Dutch analyzers.
use super::*;
use crate::time_annotator::RefusedDays;
use turbo_analysis_layers::TimeKind;

pub(super) use turbo_grammar::times::InvertedDayPair as Refusal;

pub(super) fn from_document(doc: &Document) -> Vec<Refusal> {
    let mut pairs = Vec::new();
    for key in [Key::<RefusedDays>::DEFAULT, Key::named(ES_TIMES), Key::named(NL_TIMES)] {
        if let Some(layer) = doc.get_key(&key) {
            let source = |s| doc.to_source(layer.spans.view(), s);
            pairs.extend(layer.pairs.iter().map(|p| Refusal {
                span: source(p.span),
                alternative_prefix: p.alternative_prefix.map(source),
                shared_month: p.shared_month.map(|(days, month)| (days.map(source), month)),
            }));
        }
    }
    // In `may 20 - 5 juli` the English and Dutch charts attach May and
    // July to exactly the same day tokens. Neither single-month refusal
    // can invalidate an independent date from the Spanish chart.
    let conflicts: Vec<_> = pairs
        .iter()
        .filter_map(|p| p.shared_month)
        .filter_map(|(days, month)| {
            pairs.iter().any(|p| p.shared_month.is_some_and(|(other, m)| days == other && m != month)).then_some(days)
        })
        .collect();
    pairs.retain(|p| !p.shared_month.is_some_and(|(days, _)| conflicts.contains(&days)));
    pairs
}

pub(super) fn arbitrate(pairs: &[Refusal], candidates: &mut Vec<(u8, QueryFilter)>) {
    for pair in pairs {
        // In `may 20 - once a week`, the English recurrence consumes the
        // putative Spanish last day. Its independent first date can stand.
        if candidates.iter().any(|(_, f)| {
            pair.span.overlaps(f.span)
                && f.span.end > pair.span.end
                && matches!(&f.kind, FilterKind::Temporal(t) if t.kind == TimeKind::Set)
        }) {
            continue;
        }
        candidates.retain(|(_, f)| {
            if pair.alternative_prefix == Some(f.span) { return true; }
            // A foreign clock that consumes the last day (`24:01` after
            // Spanish `al`) is another interpretation of that endpoint.
            !pair.span.contains(f.span) && !(pair.span.covers(f.span.start)
                && matches!(&f.kind, FilterKind::Temporal(t) if matches!(t.kind, TimeKind::Time | TimeKind::TimeRange)))
        });
    }
}
