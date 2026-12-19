//! A quantity that reads a refused length back: inside a refused day
//! shift, or a fractional day-unit length that moves a day no temporal
//! filter reads (`1,5 weken na vandaag`) or from now with no day
//! (`1,5 weken geleden`). It is dropped with the phrase, so the length
//! stays free text.

use turbo_analysis::{Document, Span};

use super::refused_shifts::{is_day_unit, is_joining_word, is_relation_link, is_unit};
use super::written_amounts::amount_before;
use crate::lang_model::{is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::source_word_spans;

/// A day word in English, Spanish or Dutch: a relative day, a weekday
/// or a holiday. A fractional length that moves one of these with no
/// filter on it is refused with it, as one with a filter is.
#[rustfmt::skip]
fn is_day_word(lower: &str) -> bool {
    matches!(
        lower,
        "today" | "tomorrow" | "yesterday"
            | "monday" | "tuesday" | "wednesday" | "thursday" | "friday" | "saturday" | "sunday"
            | "christmas"
            | "hoy" | "ayer" | "mañana" | "manana"
            | "lunes" | "martes" | "miercoles" | "miércoles" | "jueves" | "viernes" | "sabado" | "sábado"
            | "domingo" | "navidad"
            | "vandaag" | "morgen" | "gisteren" | "overmorgen" | "eergisteren"
            | "maandag" | "dinsdag" | "woensdag" | "donderdag" | "vrijdag" | "zaterdag" | "zondag"
            | "kerst" | "kerstmis"
    )
}

/// A word that picks which day a day word names: `next monday`,
/// `volgende maandag`, `próximo lunes`.
fn is_day_modifier(lower: &str) -> bool {
    matches!(
        lower,
        "next"
            | "last"
            | "this"
            | "volgende"
            | "volgend"
            | "vorige"
            | "afgelopen"
            | "aankomende"
            | "aanstaande"
            | "komende"
            | "komend"
            | "deze"
            | "dit"
            | "proximo"
            | "próximo"
            | "pasado"
            | "pasada"
            | "este"
            | "esta"
    )
}

/// A half amount after a joining word: `een week en een half`, `2 days
/// and a half`, `2 días y medio`.
fn is_half_word(lower: &str) -> bool {
    matches!(lower, "half" | "medio" | "media")
}

/// Whether the word moves a length to a day after it. `ago` takes no
/// day after it, so it never heads this move.
fn is_move_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "from" | "antes" | "na" | "voor" | "vanaf") || is_despues(lower)
}

/// A word after its length that moves it from now with no day: `1.5
/// weeks ago`, `1,5 weken geleden`.
fn is_trailing_ago_word(lower: &str) -> bool {
    matches!(lower, "ago" | "geleden")
}

/// A word before its length that moves it from now with no day: `in 1.5
/// weeks`, `en 1,5 meses`, `over 1,5 weken`, `hace 1,5 semanas`.
fn is_leading_ago_word(lower: &str) -> bool {
    matches!(lower, "in" | "en" | "over" | "hace")
}

/// Whether `gap` keeps two words of one refused phrase together: an
/// inline comma or dash still joins, a sentence or line break ends it.
fn inline_gap(gap: &str) -> bool {
    gap.chars().all(|c| crate::one_pass_filters::same_line_gap_char(c) || c == ',' || turbo_unicode::props::dash(c))
}

/// How many words a joined continuation after a quantity can take: `en
/// een half`, `and 1.5 months`.
const MAX_CONTINUATION_WORDS: usize = 3;

/// The unit word of a quantity that reads a day-unit length: the last
/// word of the quantity. A quantity with another unit stays its own
/// reading, even inside a refused phrase, and so does an age (`1.5
/// years old`, `1,5 jaar oud`): its last word is no unit, and an age is
/// no length that moves a day.
fn length_unit(src: &str, toks: &[Span], qty: &QueryFilter) -> Option<usize> {
    let unit = toks.partition_point(|t| t.end <= qty.span.end).checked_sub(1)?;
    (toks[unit].start >= qty.span.start && with_lowercase(&src[toks[unit].range()], is_day_unit)).then_some(unit)
}

/// Whether the quantity reads a fractional day-unit length of a phrase
/// the time grammars refuse as a whole: one that moves a day no
/// temporal filter reads, or from now with no day at all. The quantity
/// is then no reading of the phrase either.
fn orphan_length_quantity(src: &str, toks: &[Span], filters: &[QueryFilter], qty: &QueryFilter) -> bool {
    let Some(unit) = length_unit(src, toks, qty) else { return false };
    let fractional = amount_before(src, toks, unit).is_some_and(|a| a.fraction);
    moves_unread_day(src, toks, filters, qty, fractional) || moves_from_now(src, toks, qty, fractional)
}

/// Whether the quantity moves a day no temporal filter reads through a
/// relation after it, with an optional joined continuation between them:
/// `1,5 weken na vandaag`, `een week en een half na vandaag`, `1,5
/// weken na volgende maandag`. Either the quantity or the continuation
/// holds the fraction that refuses the move.
fn moves_unread_day(src: &str, toks: &[Span], filters: &[QueryFilter], qty: &QueryFilter, fractional: bool) -> bool {
    let word = |k: usize| &src[toks[k].range()];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    let after = toks.partition_point(|t| t.start < qty.span.end);
    let last = (after + 2 + MAX_CONTINUATION_WORDS).min(toks.len());
    for relation in after..last {
        // The continuation is a joining word and its part, if any.
        let cont_frac = if relation == after {
            if !inline_gap(&src[qty.span.end as usize..toks[after].start as usize]) {
                break;
            }
            false
        } else {
            if !is(after, is_joining_word) || !inline_gap(&src[qty.span.end as usize..toks[after].start as usize]) {
                break;
            }
            let mut frac = false;
            let mut joined = true;
            for k in after + 1..=relation {
                if !inline_gap(&src[toks[k - 1].end as usize..toks[k].start as usize]) {
                    joined = false;
                    break;
                }
                if k < relation {
                    frac |= is(k, is_half_word) || super::written_amounts::has_decimal(word(k));
                }
            }
            if !joined {
                break;
            }
            frac
        };
        if !is(relation, is_move_relation) {
            continue;
        }
        let mut day = relation + 1;
        let mut prev_end = toks[relation].end;
        for _ in 0..2 {
            if day < toks.len()
                && is(day, is_relation_link)
                && inline_gap(&src[prev_end as usize..toks[day].start as usize])
            {
                prev_end = toks[day].end;
                day += 1;
            } else {
                break;
            }
        }
        for _ in 0..2 {
            if day < toks.len()
                && is(day, is_day_modifier)
                && inline_gap(&src[prev_end as usize..toks[day].start as usize])
            {
                prev_end = toks[day].end;
                day += 1;
            } else {
                break;
            }
        }
        if day >= toks.len() || !inline_gap(&src[prev_end as usize..toks[day].start as usize]) || !is(day, is_day_word)
        {
            continue;
        }
        let unread = !filters.iter().any(|f| matches!(f.kind, FilterKind::Temporal(_)) && f.span.overlaps(toks[day]));
        if unread && (fractional || cont_frac) {
            return true;
        }
    }
    false
}

/// Whether the quantity is a fractional length moved from now with no
/// day: `1,5 weken geleden`, `over 1,5 weken`, `hace 1,5 semanas`. A
/// joining `en` after a unit word is a conjunction, not `in`.
fn moves_from_now(src: &str, toks: &[Span], qty: &QueryFilter, fractional: bool) -> bool {
    if !fractional {
        return false;
    }
    let word = |k: usize| &src[toks[k].range()];
    let after = toks.partition_point(|t| t.start < qty.span.end);
    if after < toks.len()
        && inline_gap(&src[qty.span.end as usize..toks[after].start as usize])
        && with_lowercase(word(after), is_trailing_ago_word)
    {
        return true;
    }
    let before = toks.partition_point(|t| t.end <= qty.span.start);
    let Some(prev) = before.checked_sub(1) else { return false };
    if !inline_gap(&src[toks[prev].end as usize..qty.span.start as usize]) {
        return false;
    }
    if !with_lowercase(word(prev), is_leading_ago_word) {
        return false;
    }
    if with_lowercase(word(prev), |w| w == "en")
        && let Some(unit) = prev.checked_sub(1)
        && inline_gap(&src[toks[unit].end as usize..toks[prev].start as usize])
        && with_lowercase(word(unit), is_unit)
    {
        return false;
    }
    true
}

/// Drops quantity filters that read a refused length back: inside a
/// refused day shift, or a fractional day-unit length that moves a day
/// no temporal filter reads (`1,5 weken na vandaag`) or from now with
/// no day (`1,5 weken geleden`). The length stays free text.
pub(super) fn drop_quantities_in_refused_spans(doc: &Document, refused: &[Span], filters: &mut Vec<QueryFilter>) {
    if !filters.iter().any(|f| matches!(f.kind, FilterKind::Quantity(_))) {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let orphans: Vec<Span> = filters
        .iter()
        .filter(|f| matches!(f.kind, FilterKind::Quantity(_)))
        .filter(|q| orphan_length_quantity(src, &toks, filters, q))
        .map(|q| q.span)
        .collect();
    filters.retain(|f| {
        if !matches!(f.kind, FilterKind::Quantity(_)) {
            return true;
        }
        if orphans.contains(&f.span) {
            return false;
        }
        // Inside a refused day shift only a quantity that reads the
        // refused length itself goes with it. Any other quantity, such
        // as a length outside the supported range, keeps its filter.
        !refused.iter().any(|phrase| phrase.contains(f.span)) || length_unit(src, &toks, f).is_none()
    });
}
