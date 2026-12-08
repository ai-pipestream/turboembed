//! Temporal comparison and negation enrichment for [`crate::OnePassQueryAnalyzer`].

use turbo_analysis::Span;
use turbo_analysis_layers::{Relation, TimeKind};

use crate::lang_model::{joined_no_later, with_lowercase};
use crate::model::TemporalFilter;
use crate::one_pass_filters::{prev_tokens, widen_numeric_cue};
use crate::one_pass_types::QueryComparisonOp;

/// Resolves relational comparison cues and leading `no`/`not` negations around
/// a temporal filter.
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

/// A hyphen attaches `no` or `not` only to a leading relation word, a
/// date relation (`not-before`) or a duration one (`no-more than`).
/// A date or time can also start a phrase with a trailing relation.
fn joins_temporal_negation(cue: &str, gap: &str, phrase: &str) -> bool {
    // UAX #29 keeps a WORD JOINER or BOM right after the cue in its token.
    let cue = cue.trim_end_matches(['\u{2060}', '\u{feff}']);
    if !(cue.eq_ignore_ascii_case("no") || cue.eq_ignore_ascii_case("not")) {
        return false;
    }
    if gap == "-" {
        let word = phrase.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
        return with_lowercase(word, |word| {
            matches!(
                word,
                "after"
                    | "before"
                    | "by"
                    | "earlier"
                    | "fewer"
                    | "from"
                    | "greater"
                    | "later"
                    | "less"
                    | "longer"
                    | "more"
                    | "over"
                    | "prior"
                    | "shorter"
                    | "since"
                    | "till"
                    | "under"
                    | "until"
                    | "antes"
                    | "anterior"
                    | "desde"
                    | "después"
                    | "despues"
                    | "hasta"
                    | "posterior"
            )
        });
    }
    gap.chars().all(|c| c.is_whitespace() || matches!(c, '\u{200b}' | '\u{2060}' | '\u{feff}'))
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
    // UAX #29 keeps `no` and `later` in one token across a WORD JOINER,
    // and the time span starts inside it: the cue is the token's `no`.
    let idx = toks.partition_point(|token| token.end <= span.start);
    let joined = toks.get(idx).filter(|token| {
        token.start < span.start
            && joined_no_later(&src[token.range()])
                .is_some_and(|offset| token.start as usize + offset == span.start as usize)
    });
    let preceding = joined.map(|token| Span::new(token.start, token.start + 2)).or_else(|| toks[..idx].last().copied());
    match preceding {
        Some(sp)
            if one_sided
                && joins_temporal_negation(
                    &src[sp.range()],
                    &src[sp.end as usize..span.start as usize],
                    &src[span.range()],
                ) =>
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
            t.end_inclusive = flipped == QueryComparisonOp::Lte;
            (Span::new(sp.start, span.end), flipped, t)
        }
        _ => (span, op, t),
    }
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
        (_, _, Relation::Until) if t.end_inclusive => Some(QueryComparisonOp::Lte),
        (_, _, Relation::Until) => Some(QueryComparisonOp::Lt),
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
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, val_span.start) {
        let l1 = w1.to_ascii_lowercase();
        match l1.as_str() {
            "since" | "from" => {
                t.end_epoch_seconds = None;
                t.duration_ms = None;
                return (Span::new(sp1.start, val_span.end), QueryComparisonOp::Gte, t);
            }
            "after" => {
                // The bound is the end of the named range, which is already
                // after it.
                t.start_inclusive = t.end_epoch_seconds.is_some();
                t.start_epoch_seconds = t.end_epoch_seconds.or(t.start_epoch_seconds);
                t.end_epoch_seconds = None;
                t.duration_ms = None;
                let op = if t.start_inclusive { QueryComparisonOp::Gte } else { QueryComparisonOp::Gt };
                return (Span::new(sp1.start, val_span.end), op, t);
            }
            "before" | "until" => {
                t.end_epoch_seconds = t.start_epoch_seconds.or(t.end_epoch_seconds);
                t.start_epoch_seconds = None;
                t.duration_ms = None;
                return (Span::new(sp1.start, val_span.end), QueryComparisonOp::Lt, t);
            }
            "in" | "during" | "on" => {
                let cmp = if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() {
                    QueryComparisonOp::Range
                } else {
                    QueryComparisonOp::Eq
                };
                return (Span::new(sp1.start, val_span.end), cmp, t);
            }
            _ => {}
        }
    }
    let cmp = if t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() {
        QueryComparisonOp::Range
    } else {
        QueryComparisonOp::Eq
    };
    (val_span, cmp, t)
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
                let want = TemporalFilter {
                    start_inclusive: want_op != Gt,
                    end_inclusive: want_op == Lte,
                    ..filter(want_relation, want_bounds)
                };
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
