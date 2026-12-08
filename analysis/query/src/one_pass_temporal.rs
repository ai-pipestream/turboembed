//! Temporal comparison, determiner widening, and negation enrichment for
//! [`crate::OnePassQueryAnalyzer`].

use turbo_analysis::Span;
use turbo_analysis_layers::{Portion, Relation, TimeGrain, TimeKind};

use crate::lang_model::with_lowercase;
use crate::model::TemporalFilter;
use crate::one_pass_filters::{prev_tokens, widen_numeric_cue};
use crate::one_pass_types::QueryComparisonOp;

/// Resolves relational comparison cues (optionally across a determiner) and
/// leading `no`/`not` negations around a temporal filter.
pub(crate) fn enrich_temporal(
    src: &str,
    toks: &[Span],
    val_span: Span,
    t: TemporalFilter,
) -> (Span, Span, QueryComparisonOp, TemporalFilter) {
    let mut value_span = val_span;
    if t.kind == TimeKind::Duration && matches!(t.modifier.relation, Relation::More | Relation::Less) {
        let first = toks.partition_point(|token| token.end <= val_span.start);
        // A modified duration mention starts with the grammar's two-word comparison cue.
        if let Some(value_start) = toks.get(first + 2).filter(|token| token.start < val_span.end) {
            value_span.start = value_start.start;
        }
    }
    let (span, op, t) = relate_temporal(src, toks, val_span, t);
    let (span, op, t) = negate_temporal(src, toks, span, op, t);
    (span, value_span, op, t)
}

/// An adjacent `no` or `not` keeps the threshold of a one-sided comparison
/// and reverses direction and inclusivity. For example, `not before 3pm`
/// includes 3pm and later times, and `not over 2 weeks` includes two weeks
/// and shorter durations.
fn negate_temporal(
    src: &str,
    toks: &[Span],
    span: Span,
    op: QueryComparisonOp,
    mut t: TemporalFilter,
) -> (Span, QueryComparisonOp, TemporalFilter) {
    let flipped = match op {
        QueryComparisonOp::Lt => QueryComparisonOp::Gte,
        QueryComparisonOp::Lte => QueryComparisonOp::Gt,
        QueryComparisonOp::Gt => QueryComparisonOp::Lte,
        QueryComparisonOp::Gte => QueryComparisonOp::Lt,
        _ => return (span, op, t),
    };
    let one_sided = (t.start_epoch_seconds.is_some() != t.end_epoch_seconds.is_some())
        || (t.kind == TimeKind::Duration && t.duration_ms.is_some());
    let preceding = toks[..toks.partition_point(|token| token.end <= span.start)].last();
    match preceding {
        Some(sp)
            if one_sided
                && src[sp.end as usize..span.start as usize].chars().all(char::is_whitespace)
                && (src[sp.range()].eq_ignore_ascii_case("no") || src[sp.range()].eq_ignore_ascii_case("not")) =>
        {
            std::mem::swap(&mut t.start_epoch_seconds, &mut t.end_epoch_seconds);
            if matches!(t.modifier.relation, Relation::Before | Relation::Since | Relation::After | Relation::Until) {
                t.modifier.relation = match flipped {
                    QueryComparisonOp::Lt => Relation::Before,
                    QueryComparisonOp::Lte => Relation::Until,
                    QueryComparisonOp::Gt => Relation::After,
                    _ => Relation::Since,
                };
            } else if t.kind == TimeKind::Duration && matches!(t.modifier.relation, Relation::More | Relation::Less) {
                t.modifier.relation = Relation::None;
            }
            t.start_inclusive = flipped != QueryComparisonOp::Gt;
            (Span::new(sp.start, span.end), flipped, t)
        }
        _ => (span, op, t),
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BoundaryKind {
    Before,
    Until,
    Since,
    After,
}

fn relate_temporal(
    src: &str,
    toks: &[Span],
    val_span: Span,
    mut t: TemporalFilter,
) -> (Span, QueryComparisonOp, TemporalFilter) {
    let existing_op = match (t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation) {
        (_, _, Relation::After) if t.start_inclusive => Some(QueryComparisonOp::Gte),
        (_, _, Relation::After | Relation::More) => Some(QueryComparisonOp::Gt),
        (_, _, Relation::Since) => Some(QueryComparisonOp::Gte),
        (_, _, Relation::Before | Relation::Less) => Some(QueryComparisonOp::Lt),
        (_, _, Relation::Until) => {
            // A grammar-resolved upper bound carries only its end. The grain
            // distinguishes clock instants, including clocks shifted by days.
            let instant = t.grain <= TimeGrain::Hour
                || (t.grain == TimeGrain::Day
                    && t.kind == TimeKind::DateTimeRange
                    && t.modifier.portion == Portion::Whole);
            Some(upper_comparison(&mut t, instant))
        }
        (Some(_), None, _) => {
            let low = src[val_span.range()].to_ascii_lowercase();
            Some(if low.starts_with("after ") { QueryComparisonOp::Gt } else { QueryComparisonOp::Gte })
        }
        (None, Some(_), _) => Some(QueryComparisonOp::Lt),
        _ => None,
    };
    if let Some(op) = existing_op {
        return (val_span, op, t);
    }
    if t.kind == TimeKind::Duration && t.duration_ms.is_some() {
        // Resolve these cues after date parsing so a duration can still compose with `ago`.
        if let (Some((_, connector)), Some((cue_span, cue)), _) = prev_tokens(src, toks, val_span.start) {
            let relation = with_lowercase(cue, |cue| {
                with_lowercase(connector, |connector| match (cue, connector) {
                    ("more" | "longer", "than") | ("más" | "mas", "de") => {
                        Some((Relation::More, QueryComparisonOp::Gt))
                    }
                    ("less" | "shorter", "than") | ("menos", "de") => Some((Relation::Less, QueryComparisonOp::Lt)),
                    _ => None,
                })
            });
            if let Some((relation, op)) = relation {
                t.modifier.relation = relation;
                t.start_inclusive = op != QueryComparisonOp::Gt;
                return (Span::new(cue_span.start, val_span.end), op, t);
            }
        }
        let (span, op) = widen_numeric_cue(src, toks, val_span);
        if op != QueryComparisonOp::Eq {
            t.start_inclusive = op != QueryComparisonOp::Gt;
            return (span, op, t);
        }
    }
    // A directional word or sign, also across a determiner (`<= the 1990s`),
    // makes a one-sided bound.
    if let Some((cue_start, kind)) = find_directional_cue(src, toks, val_span.start) {
        let op = apply_boundary(&mut t, kind);
        return (Span::new(cue_start, val_span.end), op, t);
    }
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, val_span.start)
        && matches!(w1.to_ascii_lowercase().as_str(), "in" | "during" | "on")
    {
        let cmp = if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() {
            QueryComparisonOp::Range
        } else {
            QueryComparisonOp::Eq
        };
        return (Span::new(sp1.start, val_span.end), cmp, t);
    }
    let cmp = if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() {
        QueryComparisonOp::Range
    } else {
        QueryComparisonOp::Eq
    };
    (val_span, cmp, t)
}

fn find_directional_cue(src: &str, toks: &[Span], val_start: u32) -> Option<(u32, BoundaryKind)> {
    let idx = toks.partition_point(|s| s.end <= val_start);
    let prefix = &toks[..idx];
    if let Some(found) = match_directional_cue(src, prefix, val_start) {
        return Some(found);
    }
    let det = prefix.last()?;
    if src[det.end as usize..val_start as usize].chars().all(char::is_whitespace)
        && matches!(src[det.range()].to_ascii_lowercase().as_str(), "the" | "el" | "la" | "los" | "las")
    {
        return match_directional_cue(src, &prefix[..prefix.len() - 1], det.start);
    }
    None
}

fn match_directional_cue(src: &str, prefix: &[Span], anchor: u32) -> Option<(u32, BoundaryKind)> {
    let floor = prefix.last().map_or(0, |s| s.end as usize);
    let sym_prefix = src[floor..anchor as usize].trim_end();
    for (op_str, kind) in [
        ("<=", BoundaryKind::Until),
        (">=", BoundaryKind::Since),
        ("<", BoundaryKind::Before),
        (">", BoundaryKind::After),
    ] {
        if let Some(rest) = sym_prefix.strip_suffix(op_str)
            && rest.chars().next_back().is_none_or(|c| c.is_whitespace())
        {
            return Some(((floor + rest.len()) as u32, kind));
        }
    }

    let n = prefix.len();
    let tok_ws = |i: usize, next_start: u32| -> Option<(u32, String)> {
        let sp = prefix[i];
        src[sp.end as usize..next_start as usize]
            .chars()
            .all(char::is_whitespace)
            .then(|| (sp.start, src[sp.range()].to_lowercase()))
    };
    let (s1, w1) = idx_checked(n, 1).and_then(|i| tok_ws(i, anchor))?;
    if let Some((s2, w2)) = idx_checked(n, 2).and_then(|i| tok_ws(i, s1)) {
        if let Some((s3, w3)) = idx_checked(n, 3).and_then(|i| tok_ws(i, s2)) {
            let three = match (w3.as_str(), w2.as_str(), w1.as_str()) {
                ("as", "late", "as") | ("tan", "tarde", "como") => Some(BoundaryKind::Until),
                ("as", "early", "as") | ("a", "partir", "de") => Some(BoundaryKind::Since),
                _ => None,
            };
            if let Some(kind) = three {
                return Some((s3, kind));
            }
        }
        let two = match (w2.as_str(), w1.as_str()) {
            ("prior", "to") | ("earlier", "than") | ("antes", "de") | ("antes", "del") => Some(BoundaryKind::Before),
            ("later", "than")
            | ("después", "de")
            | ("despues", "de")
            | ("después", "del")
            | ("despues", "del")
            | ("posterior", "a") => Some(BoundaryKind::After),
            _ => None,
        };
        if let Some(kind) = two {
            return Some((s2, kind));
        }
    }
    let one = match w1.as_str() {
        "before" | "until" | "till" | "by" | "hasta" => Some(BoundaryKind::Before),
        "after" => Some(BoundaryKind::After),
        "since" | "from" | "desde" => Some(BoundaryKind::Since),
        _ => None,
    };
    one.map(|kind| (s1, kind))
}

fn idx_checked(len: usize, back: usize) -> Option<usize> {
    len.checked_sub(back)
}

/// A period's end is its first excluded instant.
fn upper_comparison(t: &mut TemporalFilter, instant: bool) -> QueryComparisonOp {
    // A one-sided bound is not a duration, as in apply_boundary.
    t.duration_ms = None;
    if instant {
        t.modifier.relation = Relation::Until;
        QueryComparisonOp::Lte
    } else {
        t.modifier.relation = Relation::Before;
        QueryComparisonOp::Lt
    }
}

fn apply_boundary(t: &mut TemporalFilter, kind: BoundaryKind) -> QueryComparisonOp {
    t.duration_ms = None;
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
            // A duration has no period end to leave out: `<= 2 hours`
            // takes 2 hours in.
            upper_comparison(t, instant || t.kind == TimeKind::Duration)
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

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use turbo_analysis::Span;
    use turbo_analysis_layers::Relation;

    use crate::model::TemporalFilter;
    use crate::one_pass_types::QueryComparisonOp::{self, Gt, Gte, Lt, Lte, Range};
    use crate::{OnePassQueryAnalyzer, StructuredFilterPayload};

    type Bounds = (Option<i64>, Option<i64>);

    /// The `3pm` filter with the given relation and bounds.
    fn filter(relation: Relation, (start, end): Bounds) -> TemporalFilter {
        static THREE_PM: OnceLock<TemporalFilter> = OnceLock::new();
        let mut t = THREE_PM
            .get_or_init(|| {
                let plan = OnePassQueryAnalyzer::builder().build().unwrap().analyze("3pm").unwrap();
                let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
                let StructuredFilterPayload::Temporal(t) = &filter.payload else { panic!("{filter:?}") };
                t.clone()
            })
            .clone();
        (t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation) = (start, end, relation);
        t
    }

    /// `src` is `<cue> 3pm`; the bound is on `3pm`.
    fn negate(src: &str, op: QueryComparisonOp, t: TemporalFilter) -> (Span, QueryComparisonOp, TemporalFilter) {
        let at = src.find("3pm").unwrap() as u32;
        let toks = [Span::new(0, at - 1), Span::new(at, at + 3)];
        super::negate_temporal(src, &toks, toks[1], op, t)
    }

    #[test]
    fn a_negation_flips_each_one_sided_bound() {
        const B: Option<i64> = Some(54_000);
        for (op, relation, bounds, want_op, want_relation, want_bounds) in [
            (Lt, Relation::Before, (None, B), Gte, Relation::Since, (B, None)),
            (Lte, Relation::Until, (None, B), Gt, Relation::After, (B, None)),
            // `after` the end of a period (inclusive) flips to `before` it.
            (Gte, Relation::After, (B, None), Lt, Relation::Before, (None, B)),
            (Gt, Relation::After, (B, None), Lte, Relation::Until, (None, B)),
            (Gte, Relation::Since, (B, None), Lt, Relation::Before, (None, B)),
            // A bound the fallback read off a word keeps its empty relation.
            (Gt, Relation::None, (B, None), Lte, Relation::None, (None, B)),
        ] {
            for cue in ["not", "No"] {
                let (span, got_op, got) = negate(&format!("{cue} 3pm"), op, filter(relation, bounds));
                assert_eq!(span, Span::new(0, cue.len() as u32 + 4), "{cue} {op:?}");
                let want = TemporalFilter { start_inclusive: want_op != Gt, ..filter(want_relation, want_bounds) };
                assert_eq!((got_op, got), (want_op, want), "{cue} {op:?}");
            }
        }
    }

    #[test]
    fn only_a_one_sided_bound_after_no_or_not_flips() {
        const B: Option<i64> = Some(54_000);
        for (src, op, relation, bounds) in [
            // Another word, or a range, or a duration with no bound to move.
            ("now 3pm", Lt, Relation::Before, (None, B)),
            ("not 3pm", Range, Relation::None, (B, Some(57_600))),
            ("not 3pm", Gt, Relation::More, (None, None)),
            ("not 3pm", Lt, Relation::Before, (B, B)),
        ] {
            let t = filter(relation, bounds);
            let (span, got_op, got) = negate(src, op, t.clone());
            assert_eq!((span, got_op, got), (Span::new(4, 7), op, t), "{src} {op:?}");
        }
    }
}
