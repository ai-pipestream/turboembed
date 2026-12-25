//! Bound checks shared by the document and query profiles.

use turbo_analysis::{Document, Key, Span};
use turbo_analysis_layers::{Portion, Relation, TimeKind, Times};

use crate::lang_model::with_lowercase;
use crate::model::TemporalFilter;
use crate::one_pass_filters::same_line_whitespace_gap;
use crate::one_pass_types::QueryComparisonOp;

/// The words right after a duration that bound it as `or less` does.
/// `or more` includes the stated duration; `max`, `maximum`, `at
/// most`, `or under` and Spanish `como máximo` bound it the same way,
/// and `o menos de experiencia` bounds it where no length follows
/// `de`. In `or more than 5 days` and `o menos de 5 días` the
/// comparison belongs to the next value instead.
pub(crate) fn duration_suffix(src: &str, toks: &[Span], span: Span) -> Option<(Span, QueryComparisonOp)> {
    let next = toks.partition_point(|t| t.end <= span.end);
    let tail = &toks[next..];
    let first = tail.first()?;
    let adjacent =
        |a: Span, b: Span| a.end < b.start && same_line_whitespace_gap(&src[a.end as usize..b.start as usize]);
    if turbo_grammar::engine::lexer::in_address(src, first.start as usize, first.end as usize)
        || !adjacent(span, *first)
    {
        return None;
    }
    let first_word = src[first.range()].to_lowercase();
    let (end, op) = match first_word.as_str() {
        // `7 days max`, `7 days maximum`.
        "max" | "maximum" => (first.end, QueryComparisonOp::Lte),
        _ => {
            let cue = tail.get(1)?;
            if turbo_grammar::engine::lexer::in_address(src, cue.start as usize, cue.end as usize)
                || !adjacent(*first, *cue)
            {
                return None;
            }
            // `or less than 5 days` and `o menos de 5 días` belong to
            // the next value; `o menos de experiencia` bounds this one.
            if tail[2..].first().is_some_and(|t| {
                adjacent(*cue, *t)
                    && with_lowercase(&src[t.range()], |w| {
                        matches!(w, "than") || (w == "de" && tail.get(3).is_some_and(|n| starts_value(src, *n)))
                    })
            }) {
                return None;
            }
            let cue_word = src[cue.range()].to_lowercase();
            let op = match (first_word.as_str(), cue_word.as_str()) {
                ("or", "more") => QueryComparisonOp::Gte,
                ("o", w) if crate::move_head::is_mas(w) => QueryComparisonOp::Gte,
                ("or", "less") | ("o", "menos") => QueryComparisonOp::Lte,
                ("or", "under") | ("at", "most") => QueryComparisonOp::Lte,
                ("como", "máximo" | "maximo" | "ma\u{0301}ximo") => QueryComparisonOp::Lte,
                _ => return None,
            };
            (cue.end, op)
        }
    };
    Some((Span::new(span.start, end), op))
}

/// Whether the token right after Spanish `de` opens the next value: a
/// numeral or a number word (`o menos de 5 días`, `o menos de cinco
/// días`). Any other word names the thing bounded (`o menos de
/// experiencia`).
fn starts_value(src: &str, token: Span) -> bool {
    let text = &src[token.range()];
    text.bytes().any(|b| b.is_ascii_digit())
        || with_lowercase(text, |w| matches!(w, "un" | "una") || crate::lang_model::is_es_number_word(w))
}

/// A split Spanish range leaves two plain day readings in the time
/// layer, one unresolved. Its connector belongs to the pair. Reusing
/// `desde` or `hasta` on the remaining day would discard one bound.
pub(crate) fn recovered_day(doc: &Document, span: Span, t: &TemporalFilter) -> bool {
    if t.kind != TimeKind::Date
        || !t.modifier.is_none()
        || t.start_epoch_seconds.is_none()
        || t.end_epoch_seconds.is_none()
    {
        return false;
    }
    let Some(times) = doc.get_key(&Key::<Times>::named(crate::extract::ES_TIMES)) else { return false };
    let view = times.spans.view();
    let raw = doc.from_source(view, span);
    let (starts, ends) = times.spans.columns();
    let Ok(i) = starts.binary_search(&raw.start) else { return false };
    if ends[i] != raw.end {
        return false;
    }
    [i.checked_sub(1), (i + 1 < starts.len()).then_some(i + 1)].into_iter().flatten().any(|j| {
        if times.kind[j] != TimeKind::Date
            || !times.modifier[j].is_none()
            || times.start[j].is_some()
            || times.end[j].is_some()
        {
            return false;
        }
        let gap = &doc.text(view)[ends[i.min(j)] as usize..starts[i.max(j)] as usize];
        crate::lang_model::with_lowercase(gap.trim(), |w| matches!(w, "hasta" | "al" | "a" | "y" | "-" | "~"))
    })
}

/// A bound with both ends is a window between its point and now
/// (`less than 3 days ago`), which compares as a range.
pub(crate) fn existing_temporal_op(t: &TemporalFilter) -> Option<QueryComparisonOp> {
    match (t.start_epoch_seconds, t.end_epoch_seconds, t.modifier.relation) {
        (Some(_), Some(_), Relation::After | Relation::Since | Relation::Before | Relation::Until) => {
            Some(QueryComparisonOp::Range)
        }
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
            // The start of a period is an instant that `<=` takes in.
            let instant = instant || t.modifier.portion == Portion::Start;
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

/// English and Spanish unit words, as the time lexicons spell them. The
/// query reads the source unfolded, so the accented and decomposed `día`
/// forms stand beside `dia`.
const NAMED_UNIT_EN: &[&str] = &[
    "year",
    "years",
    "yr",
    "yrs",
    "decade",
    "decades",
    "century",
    "centuries",
    "month",
    "months",
    "quarter",
    "quarters",
    "week",
    "weeks",
    "wk",
    "wks",
    "fortnight",
    "fortnights",
    "weekend",
    "weekends",
    "weekday",
    "weekdays",
    "day",
    "days",
    "night",
    "nights",
    "hour",
    "hours",
    "hr",
    "hrs",
    "minute",
    "minutes",
    "min",
    "mins",
    "second",
    "seconds",
    "sec",
    "secs",
];
const NAMED_UNIT_ES: &[&str] = &[
    "año",
    "años",
    "anos",
    "decada",
    "decadas",
    "decenio",
    "decenios",
    "siglo",
    "siglos",
    "mes",
    "meses",
    "trimestre",
    "trimestres",
    "semestre",
    "semestres",
    "semana",
    "semanas",
    "quincena",
    "quincenas",
    "finde",
    "findes",
    "dia",
    "dias",
    "día",
    "días",
    "noche",
    "noches",
    "hora",
    "horas",
    "hra",
    "hras",
    "hr",
    "hrs",
    "hs",
    "minuto",
    "minutos",
    "min",
    "mins",
    "segundo",
    "segundos",
    "seg",
    "segs",
];

/// Whether a cue that points the other way, an article and a unit word
/// stand right before token `i`, so a `before`, `after` or `después de`
/// cue there names that bare unit instead of bounding alone, as the
/// grammar guards read it: `until the week after christmas`. With no such
/// cue it bounds: `the days before christmas`.
pub(crate) fn names_bare_unit(src: &str, prefix: &[Span], i: usize) -> bool {
    if i < 3 || i >= prefix.len() {
        return false;
    }
    let (lead, article, unit, cue) = (prefix[i - 3], prefix[i - 2], prefix[i - 1], prefix[i]);
    for (a, b) in [(lead, article), (article, unit), (unit, cue)] {
        let gap = &src[a.end as usize..b.start as usize];
        if !gap.chars().all(char::is_whitespace) || turbo_grammar::engine::paragraph_break_in(gap) {
            return false;
        }
    }
    let opposite = with_lowercase(&src[cue.range()], |cue| {
        with_lowercase(&src[lead.range()], |lead| match cue {
            "before" => matches!(lead, "since" | "after"),
            _ => matches!(lead, "until" | "till" | "til" | "by" | "before" | "hasta"),
        })
    });
    opposite
        && with_lowercase(&src[article.range()], |article| {
            with_lowercase(&src[unit.range()], |unit| match article {
                "the" => NAMED_UNIT_EN.contains(&unit),
                "el" | "la" => NAMED_UNIT_ES.contains(&crate::lang_model::compose_es_accents(unit).as_ref()),
                _ => false,
            })
        })
}
