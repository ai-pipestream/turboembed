//! Bound checks shared by the document and query profiles.

use turbo_analysis_layers::{Relation, TimeKind};

use crate::model::TemporalFilter;
use crate::one_pass_types::QueryComparisonOp;

pub(crate) fn existing_temporal_op(t: &TemporalFilter) -> Option<QueryComparisonOp> {
    match (t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation) {
        (_, _, Relation::After) if t.start_inclusive => Some(QueryComparisonOp::Gte),
        (_, _, Relation::After | Relation::More) => Some(QueryComparisonOp::Gt),
        (_, _, Relation::Since) => Some(QueryComparisonOp::Gte),
        (_, _, Relation::Before | Relation::Less) => Some(QueryComparisonOp::Lt),
        (_, _, Relation::Until) if t.end_inclusive => Some(QueryComparisonOp::Lte),
        (_, _, Relation::Until) => Some(QueryComparisonOp::Lt),
        (Some(_), Some(_), Relation::Approx) => Some(QueryComparisonOp::Range),
        (_, _, Relation::Approx) => Some(QueryComparisonOp::Eq),
        (None, Some(_), _) => Some(QueryComparisonOp::Lt),
        _ => None,
    }
}

/// Whether a temporal filter anchors nothing: no epoch bound, no
/// duration, and not a recurrence, which has no epoch bound by nature.
pub(super) fn anchors_nothing(t: &TemporalFilter) -> bool {
    let unbound = t.start_epoch_seconds.is_none() && t.end_epoch_seconds.is_none();
    t.kind != TimeKind::Set && unbound && t.duration_ms.is_none()
}

/// The grammar may leave a cue outside an impossible date. Reject the
/// unresolved calendar value itself, even without a folded relation.
/// Clocks and time zones can stand alone without an epoch bound.
pub(crate) fn is_unanchored(t: &TemporalFilter) -> bool {
    if !anchors_nothing(t) {
        return false;
    }
    if matches!(t.kind, TimeKind::Date | TimeKind::DateRange | TimeKind::DateTime | TimeKind::DateTimeRange) {
        return true;
    }
    matches!(t.modifier.relation, Relation::Before | Relation::Until | Relation::Since | Relation::After)
        || matches!(t.modifier.relation, Relation::More | Relation::Less | Relation::Approx)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BoundaryKind {
    Before,
    Until,
    Since,
    After,
}

pub(super) fn apply_boundary(t: &mut TemporalFilter, kind: BoundaryKind) -> QueryComparisonOp {
    // A duration compares a length. Only a calendar or clock bound
    // can discard the length and retain an endpoint.
    if t.kind == TimeKind::Duration {
        let (relation, op) = match kind {
            BoundaryKind::Until => (Relation::Until, QueryComparisonOp::Lte),
            BoundaryKind::Since => (Relation::Since, QueryComparisonOp::Gte),
            BoundaryKind::After => (Relation::More, QueryComparisonOp::Gt),
            BoundaryKind::Before => (Relation::Less, QueryComparisonOp::Lt),
        };
        t.modifier.relation = relation;
        t.start_inclusive = op != QueryComparisonOp::Gt;
        t.end_inclusive = op == QueryComparisonOp::Lte;
        return op;
    }
    t.duration_ms = None;
    t.end_inclusive = false;
    let instant = matches!(t.kind, TimeKind::Time | TimeKind::DateTime);
    match kind {
        BoundaryKind::Before => {
            t.end_epoch_seconds = t.start_epoch_seconds.or(t.end_epoch_seconds);
            t.start_epoch_seconds = None;
            t.modifier.relation = Relation::Before;
            t.start_inclusive = true;
            QueryComparisonOp::Lt
        }
        BoundaryKind::Until => {
            t.end_epoch_seconds = if instant {
                t.start_epoch_seconds.or(t.end_epoch_seconds)
            } else {
                t.end_epoch_seconds.or(t.start_epoch_seconds)
            };
            t.start_epoch_seconds = None;
            t.start_inclusive = true;
            t.modifier.relation = Relation::Until;
            // A period's end is its first excluded instant. A duration has
            // no period end to leave out: `<= 2 hours` takes 2 hours in.
            t.end_inclusive = instant || t.kind == TimeKind::Duration;
            if t.end_inclusive { QueryComparisonOp::Lte } else { QueryComparisonOp::Lt }
        }
        BoundaryKind::Since => {
            t.start_epoch_seconds = t.start_epoch_seconds.or(t.end_epoch_seconds);
            t.end_epoch_seconds = None;
            t.modifier.relation = Relation::Since;
            t.start_inclusive = true;
            QueryComparisonOp::Gte
        }
        BoundaryKind::After => {
            t.start_inclusive = !instant && t.end_epoch_seconds.is_some();
            if t.start_inclusive {
                t.start_epoch_seconds = t.end_epoch_seconds;
            } else {
                t.start_epoch_seconds = t.start_epoch_seconds.or(t.end_epoch_seconds);
            }
            t.end_epoch_seconds = None;
            t.modifier.relation = Relation::After;
            if t.start_inclusive { QueryComparisonOp::Gte } else { QueryComparisonOp::Gt }
        }
    }
}
