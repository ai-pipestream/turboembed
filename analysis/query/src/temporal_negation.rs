//! A leading `no` or `not` on a one-sided temporal bound, or on a window
//! between a moved point and now, for [`crate::OnePassQueryAnalyzer`] and
//! the query profile.

use turbo_analysis::Span;
use turbo_analysis_layers::{Relation, TimeKind};

use crate::lang_model::joined_negation;
use crate::model::TemporalFilter;
use crate::one_pass_temporal::joins_temporal_negation;
use crate::one_pass_types::QueryComparisonOp;

/// An adjacent `no` or `not` keeps the threshold of a one-sided comparison
/// and reverses direction and inclusivity. For example, `not before 3pm`
/// includes 3pm and later times, and `not over 2 weeks` includes two weeks
/// and shorter durations.
///
/// A window between a moved point and now (`less than 3 days ago`) flips
/// to the other side of that point: `no less than 3 days ago` is on or
/// before the day the move lands on, and the window and its negation
/// split the days up to today between them.
pub(crate) fn negate_temporal(
    src: &str,
    toks: &[Span],
    span: Span,
    op: QueryComparisonOp,
    mut t: TemporalFilter,
    dutch: bool,
) -> (Span, QueryComparisonOp, TemporalFilter) {
    let window = window_side(op, &t);
    let flipped = match window.unwrap_or(op) {
        QueryComparisonOp::Lt => QueryComparisonOp::Gte,
        QueryComparisonOp::Lte => QueryComparisonOp::Gt,
        QueryComparisonOp::Gt => QueryComparisonOp::Lte,
        QueryComparisonOp::Gte => QueryComparisonOp::Lt,
        _ => return (span, op, t),
    };
    let one_sided = window.is_some()
        || (t.start_epoch_seconds.is_some() != t.end_epoch_seconds.is_some())
        || (t.kind == TimeKind::Duration && t.duration_ms.is_some());
    // A joined relation starts inside the same token as its negation.
    let idx = toks.partition_point(|token| token.end <= span.start);
    let joined = toks.get(idx).filter(|token| token.start < span.start).and_then(|token| {
        // Some dashes (e.g. U+058A) stay inside the token. Leave the
        // dash in the gap so the same cue and relation checks apply.
        let prefix = &src[token.start as usize..span.start as usize];
        if let Some(cue) = prefix.strip_suffix(turbo_grammar::engine::lexer::comparison_dash) {
            return Some(Span::new(token.start, token.start + cue.len() as u32));
        }
        let offset = joined_negation(&src[token.range()])?;
        (token.start as usize + offset == span.start as usize).then_some(Span::new(token.start, span.start))
    });
    let preceding = joined.or_else(|| match &toks[..idx] {
        [.., cue, dash] if crate::one_pass_temporal::comparison_dash_gap(&src[dash.range()]) => Some(*cue),
        prior => prior.last().copied(),
    });
    match preceding {
        Some(sp)
            if one_sided
                && !turbo_grammar::engine::lexer::in_address(src, sp.start as usize, sp.end as usize)
                && (t.kind != TimeKind::Duration
                    || !src[sp.range()].eq_ignore_ascii_case("niet")
                    || opens_with_dutch_inclusive_head(&src[span.range()]))
                && joins_temporal_negation(
                    &src[sp.range()],
                    &src[sp.end as usize..span.start as usize],
                    &src[span.range()],
                    dutch,
                ) =>
        {
            if window.is_some() {
                // The end at now is dropped; the bound at the point stays.
                match t.modifier.relation {
                    Relation::After | Relation::Since => t.end_epoch_seconds = None,
                    _ => t.start_epoch_seconds = None,
                }
            }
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

/// The one-sided comparison a window between a point and now (a range
/// with a relation) makes once its end at now is dropped: a window that
/// runs up to now (`after` or `since` its point) keeps its start, and one
/// that runs from now (`before` or `until` its point) keeps its end.
fn window_side(op: QueryComparisonOp, t: &TemporalFilter) -> Option<QueryComparisonOp> {
    if op != QueryComparisonOp::Range || t.start_epoch_seconds.is_none() || t.end_epoch_seconds.is_none() {
        return None;
    }
    match t.modifier.relation {
        Relation::After | Relation::Since if t.start_inclusive => Some(QueryComparisonOp::Gte),
        Relation::After | Relation::Since => Some(QueryComparisonOp::Gt),
        Relation::Before | Relation::Until if t.end_inclusive => Some(QueryComparisonOp::Lte),
        Relation::Before | Relation::Until => Some(QueryComparisonOp::Lt),
        _ => None,
    }
}

/// Whether a Dutch length opens with one of the inclusive heads the
/// shared cue table reads: `ten minste`, `minstens`, `minimaal`, `ten
/// hoogste`, `hoogstens`, `hooguit`, `maximaal`. `niet` before one
/// negates the length as `not` negates `at most 3 hours`: `niet hooguit
/// 3 uur` is longer than three hours. The grammar reads `niet meer dan`,
/// `niet minder dan`, `niet langer dan` and `niet korter dan` before a
/// length as one head, so no `niet` is left to join here.
fn opens_with_dutch_inclusive_head(phrase: &str) -> bool {
    let mut words = phrase.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty());
    let (Some(first), second) = (words.next(), words.next()) else { return false };
    let is = |word: &str, wanted: &[&str]| wanted.iter().any(|w| word.eq_ignore_ascii_case(w));
    is(first, &["minstens", "minimaal", "hoogstens", "hooguit", "maximaal"])
        || (is(first, &["ten"]) && second.is_some_and(|s| is(s, &["minste", "hoogste"])))
}

/// A Dutch comparison head must share a line. The grammar can
/// leave `niet` before an unnegated window when the line ends between
/// `minder` and `dan`.
pub(super) fn dutch_gap(gap: &str, phrase: &str, separator_before_gap: bool) -> bool {
    use crate::one_pass_filters::{CUE_SEPARATORS, same_line_gap_char};
    let sep = |c| same_line_gap_char(c) || CUE_SEPARATORS.contains(&c);
    let head = phrase.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let comparison = head.eq_ignore_ascii_case("minder") || head.eq_ignore_ascii_case("meer");
    if !gap.chars().all(sep)
        && !(comparison && !separator_before_gap && crate::one_pass_temporal::comparison_dash_gap(gap))
    {
        return false;
    }
    if !comparison {
        return true;
    }
    let rest = &phrase[head.len()..];
    let link = rest.strip_prefix('-').unwrap_or_else(|| rest.trim_start_matches(sep));
    link.split(|c: char| !c.is_alphabetic()).next().is_some_and(|w| w.eq_ignore_ascii_case("dan"))
}

/// `on or after` and `on or before` a length take the length itself in
/// (`on or before the 24 hours` is at most 24 hours), and a negation
/// before them asks for the rest (`not on or before the 24 hours` is more
/// than 24 hours).
pub(crate) fn include_the_length(
    src: &str,
    toks: &[Span],
    span: Span,
    op: QueryComparisonOp,
    mut t: TemporalFilter,
) -> (Span, QueryComparisonOp, TemporalFilter) {
    let (included, negated) = match op {
        QueryComparisonOp::Gt => (QueryComparisonOp::Gte, QueryComparisonOp::Lt),
        QueryComparisonOp::Lt => (QueryComparisonOp::Lte, QueryComparisonOp::Gt),
        _ => return (span, op, t),
    };
    let relation = src[span.range()].split_whitespace().next().unwrap_or_default();
    let (Some((_, or)), Some((on, word)), first) = crate::one_pass_filters::prev_tokens(src, toks, span.start) else {
        return (span, op, t);
    };
    if t.kind != TimeKind::Duration
        || !["after", "before"].iter().any(|w| relation.eq_ignore_ascii_case(w))
        || !or.eq_ignore_ascii_case("or")
        || !["on", "at"].iter().any(|w| word.eq_ignore_ascii_case(w))
    {
        return (span, op, t);
    }
    let (start, op) = match first {
        Some((not, word)) if word.eq_ignore_ascii_case("not") => (not.start, negated),
        _ => (on.start, included),
    };
    t.start_inclusive = op != QueryComparisonOp::Gt;
    t.end_inclusive = op == QueryComparisonOp::Lte;
    (Span::new(start, span.end), op, t)
}
