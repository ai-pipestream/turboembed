//! Temporal comparison, determiner widening, and negation enrichment for
//! [`crate::OnePassQueryAnalyzer`].

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, Relation, TimeKind};

use crate::lang_model::{is_negatable_relation, joined_negation, with_lowercase};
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
    let already_bounded = t.start_epoch_seconds.is_some() != t.end_epoch_seconds.is_some();
    let (span, op, mut t) = relate_temporal(src, toks, val_span, t);
    if already_bounded {
        // The query profile already folded a leading negation cue into the
        // mention; the value span starts after it, as for an unnegated bound.
        value_span.start = after_negation_cue(src, value_span);
        if let Some(inner) = shifted_threshold(src, toks, value_span) {
            value_span = inner;
            t.origin = turbo_analysis_layers::Origin::Relative;
        }
        return (span, value_span, op, t);
    }
    let (span, op, t) = negate_temporal(src, toks, span, op, t);
    (span, value_span, op, t)
}

/// Strip the anchor and two-word comparison from a resolved shift.
/// Only bounded shifts reach here, so bare durations retain their own spans.
fn shifted_threshold(src: &str, toks: &[Span], span: Span) -> Option<Span> {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.end <= span.end);
    let words = toks.get(first..end)?;
    let word = |token: &Span| &src[token.range()];
    let (comparison, tail) = match words {
        [head, rest @ ..] if with_lowercase(word(head), |w| matches!(w, "in" | "en" | "hace")) => (rest, 0),
        [.., last] => (
            words,
            with_lowercase(word(last), |w| match w {
                "ago" | "later" | "después" | "despues" => Some(1),
                "now" => Some(2),
                "ahora" => Some(4),
                _ => None,
            })?,
        ),
        _ => return None,
    };
    let [cue, link, value @ ..] = comparison else { return None };
    if !with_lowercase(word(cue), |w| matches!(w, "more" | "less" | "más" | "mas" | "menos"))
        || !with_lowercase(word(link), |w| matches!(w, "than" | "de"))
    {
        return None;
    }
    let inner = value.get(..value.len().checked_sub(tail)?)?;
    Some(Span::new(inner.first()?.start, inner.last()?.end))
}

/// Where a mention starts once a leading `no` or `not` cue, joined to it as
/// [`joins_temporal_negation`] allows, is left out.
fn after_negation_cue(src: &str, span: Span) -> u32 {
    let text = &src[span.range()];
    let cue_len = text.find(|c: char| !c.is_alphabetic()).unwrap_or(text.len());
    let (cue, rest) = text.split_at(cue_len);
    if !(cue.eq_ignore_ascii_case("no") || cue.eq_ignore_ascii_case("not")) {
        return span.start;
    }
    // UAX #29 keeps a WORD JOINER or BOM right after the cue in its token.
    let joined = rest.trim_start_matches(['\u{2060}', '\u{feff}']);
    let (gap, phrase) = match joined.strip_prefix('-') {
        Some(phrase) => ("-", phrase),
        None => {
            let phrase = rest
                .trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{200b}' | '\u{2060}' | '\u{feff}'));
            (&rest[..rest.len() - phrase.len()], phrase)
        }
    };
    if gap.is_empty() {
        return span.start;
    }
    match !phrase.is_empty() && joins_temporal_negation(cue, gap, phrase) {
        true => span.end - phrase.len() as u32,
        false => span.start,
    }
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
        return is_negatable_relation(word);
    }
    gap.chars().all(|c| c.is_whitespace() || matches!(c, '\u{200b}' | '\u{2060}' | '\u{feff}'))
}

/// An adjacent `no` or `not` keeps the threshold of a one-sided comparison
/// and reverses direction and inclusivity. For example, `not before 3pm`
/// includes 3pm and later times, and `not over 2 weeks` includes two weeks
/// and shorter durations.
pub(crate) fn negate_temporal(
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
    // A joined relation starts inside the same token as its negation.
    let idx = toks.partition_point(|token| token.end <= span.start);
    let joined = toks.get(idx).filter(|token| token.start < span.start).and_then(|token| {
        let offset = joined_negation(&src[token.range()])?;
        (token.start as usize + offset == span.start as usize).then_some(Span::new(token.start, span.start))
    });
    let preceding = joined.or_else(|| toks[..idx].last().copied());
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BoundaryKind {
    Before,
    Until,
    Since,
    After,
}

pub(crate) fn existing_temporal_op(src: &str, val_span: Span, t: &TemporalFilter) -> Option<QueryComparisonOp> {
    match (t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation) {
        (_, _, Relation::After) if t.start_inclusive => Some(QueryComparisonOp::Gte),
        (_, _, Relation::After | Relation::More) => Some(QueryComparisonOp::Gt),
        (_, _, Relation::Since) => Some(QueryComparisonOp::Gte),
        (_, _, Relation::Before | Relation::Less) => Some(QueryComparisonOp::Lt),
        (_, _, Relation::Until) if t.end_inclusive => Some(QueryComparisonOp::Lte),
        (_, _, Relation::Until) => Some(QueryComparisonOp::Lt),
        (Some(_), Some(_), Relation::Approx) => Some(QueryComparisonOp::Range),
        (_, _, Relation::Approx) => Some(QueryComparisonOp::Eq),
        (Some(_), None, _) => {
            let low = src[val_span.range()].to_ascii_lowercase();
            Some(if low.starts_with("after ") { QueryComparisonOp::Gt } else { QueryComparisonOp::Gte })
        }
        (None, Some(_), _) => Some(QueryComparisonOp::Lt),
        _ => None,
    }
}

/// `or more` includes the stated duration. In `or more than 5 days`
/// the comparison belongs to the next value instead.
fn duration_suffix(src: &str, toks: &[Span], span: Span) -> Option<(Span, QueryComparisonOp)> {
    let next = toks.partition_point(|t| t.end <= span.end);
    let [link, cue, rest @ ..] = &toks[next..] else { return None };
    let adjacent = |a: Span, b: Span| {
        a.end < b.start
            && src[a.end as usize..b.start as usize]
                .chars()
                .all(|c| c.is_whitespace() && !turbo_unicode::whitespace::is_line_break(c as u32))
    };
    if !adjacent(span, *link)
        || !adjacent(*link, *cue)
        || rest
            .first()
            .is_some_and(|t| adjacent(*cue, *t) && with_lowercase(&src[t.range()], |w| matches!(w, "than" | "de")))
    {
        return None;
    }
    let op = with_lowercase(&src[link.range()], |link| {
        with_lowercase(&src[cue.range()], |cue| match (link, cue) {
            ("or", "more") | ("o", "más" | "mas") => Some(QueryComparisonOp::Gte),
            ("or", "less") | ("o", "menos") => Some(QueryComparisonOp::Lte),
            _ => None,
        })
    })?;
    Some((Span::new(span.start, cue.end), op))
}

fn relate_temporal(
    src: &str,
    toks: &[Span],
    val_span: Span,
    mut t: TemporalFilter,
) -> (Span, QueryComparisonOp, TemporalFilter) {
    if let Some(op) = existing_temporal_op(src, val_span, &t) {
        return (val_span, op, t);
    }
    if t.kind == TimeKind::Duration && t.duration_ms.is_some() {
        // Resolve these cues after date parsing so a duration can still compose with `ago`.
        if let (Some((_, connector)), Some((cue_span, cue)), _) = prev_tokens(src, toks, val_span.start) {
            let offset = joined_negation(cue).unwrap_or(0);
            let relation = with_lowercase(&cue[offset..], |cue| {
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
                return (Span::new(cue_span.start + offset as u32, val_span.end), op, t);
            }
        }
        let (span, op) = widen_numeric_cue(src, toks, val_span);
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
            return (span, op, t);
        }
        if let Some((span, op)) = duration_suffix(src, toks, val_span) {
            t.end_inclusive = op == QueryComparisonOp::Lte;
            return (span, op, t);
        }
    }
    // A directional word or sign, also across a determiner (`<= the 1990s`),
    // makes a one-sided bound.
    if let Some((cue_start, kind)) = find_directional_cue(src, toks, val_span, t.kind) {
        if t.kind == TimeKind::Duration && t.duration_ms.is_none() {
            return (val_span, QueryComparisonOp::Eq, t);
        }
        let op = apply_boundary(&mut t, kind);
        return (Span::new(cue_start, val_span.end), op, t);
    }
    let mut span = val_span;
    if let (Some((sp1, w1)), _, _) = prev_tokens(src, toks, val_span.start)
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
    (span, cmp, t)
}

fn find_directional_cue(src: &str, toks: &[Span], val: Span, value: TimeKind) -> Option<(u32, BoundaryKind)> {
    let val_start = val.start;
    let idx = toks.partition_point(|s| s.end <= val_start);
    let prefix = &toks[..idx];
    if let Some(found) = match_directional_cue(src, prefix, val_start, val.end) {
        return Some(found);
    }
    let det = prefix.last()?;
    if !src[det.end as usize..val_start as usize].chars().all(char::is_whitespace) {
        return None;
    }
    let spanish = match src[det.range()].to_ascii_lowercase().as_str() {
        "the" => false,
        "el" | "la" | "los" | "las" => true,
        _ => return None,
    };
    let (at, kind) = match_directional_cue(src, &prefix[..prefix.len() - 1], det.start, val.end)?;
    // The Spanish grammar reads a sign before an article and a clock
    // itself (`> las 15:00`), and leaves an hour count after one alone
    // (`> las 3 horas de espera`). Where it left the clock or the count
    // plain, the sign bounds nothing: not after `los` or `el`, not from
    // the line above, and not as a quote mark on a continuation line.
    let signed = src[at as usize..].starts_with(['<', '>', '\u{2264}', '\u{2265}', '\u{2a7d}', '\u{2a7e}']);
    if signed
        && (spanish && matches!(value, TimeKind::Time | TimeKind::Duration)
            || src[det.end as usize..val_start as usize]
                .chars()
                .any(|c| turbo_unicode::whitespace::is_line_break(c as u32)))
    {
        return None;
    }
    Some((at, kind))
}

fn match_directional_cue(src: &str, prefix: &[Span], anchor: u32, val_end: u32) -> Option<(u32, BoundaryKind)> {
    // The grammar's own sign rule: a sign glued after another operator
    // (`->`, `<>`), a `>` closing a markup tag (`<td>`) and a `<` whose
    // value ends at a glued closing bracket (`<tomorrow>`) compare nothing.
    let floor = prefix.last().map_or(0, |s| s.end as usize);
    if let Some((at, relation)) = turbo_grammar::time::comparison_sign(src, anchor as usize, val_end as usize)
        && at >= floor
    {
        let kind = match relation {
            Relation::Until => BoundaryKind::Until,
            Relation::Since => BoundaryKind::Since,
            Relation::After => BoundaryKind::After,
            _ => BoundaryKind::Before,
        };
        return Some((at as u32, kind));
    }

    let n = prefix.len();
    let tok_ws = |i: usize, next_start: u32| -> Option<(u32, String)> {
        let sp = prefix[i];
        src[sp.end as usize..next_start as usize].chars().all(char::is_whitespace).then(|| {
            let word = &src[sp.range()];
            let offset = joined_negation(word).unwrap_or(0);
            (sp.start + offset as u32, word[offset..].to_lowercase())
        })
    };
    let (s1, w1) = idx_checked(n, 1).and_then(|i| tok_ws(i, anchor))?;
    // The trailing word of `the day after` or `the day before` belongs
    // to that date when a line break separates it from the next date.
    if matches!(w1.as_str(), "after" | "before")
        && n >= 2
        && src[prefix[n - 2].range()].eq_ignore_ascii_case("day")
        && src[prefix[n - 1].end as usize..anchor as usize]
            .chars()
            .any(|c| turbo_unicode::whitespace::is_line_break(c as u32))
    {
        return None;
    }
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

fn apply_boundary(t: &mut TemporalFilter, kind: BoundaryKind) -> QueryComparisonOp {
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
    fn a_duration_without_a_length_cannot_supply_a_threshold() {
        let plan = OnePassQueryAnalyzer::builder().build().unwrap().analyze("3 hours").unwrap();
        let [filter] = plan.filters.as_slice() else { panic!("{:?}", plan.filters) };
        let StructuredFilterPayload::Temporal(duration) = &filter.payload else { panic!("{filter:?}") };
        let unresolved = TemporalFilter { duration_ms: None, ..duration.clone() };
        let amount = Span::new(6, 13);
        let tokens = [Span::new(2, 5), Span::new(6, 7), Span::new(8, 13)];
        let got = super::relate_temporal("> the 3 hours", &tokens, amount, unresolved.clone());
        assert_eq!(got, (amount, QueryComparisonOp::Eq, unresolved));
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
