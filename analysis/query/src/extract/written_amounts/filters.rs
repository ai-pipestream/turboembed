//! Filter-dropping passes for incomplete or ambiguous written amounts.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::TimeKind;

use super::currency::follows_priced_amount;
use super::{
    amount_before, half_after_span, halved_amount, is_vulgar, unit_before_half, unit_follows_half, vulgar_before,
};
use crate::extract::halved_money::{hundred, scale_goes_on, scale_power};
use crate::extract::refused_shifts::is_unit;
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::source_word_spans;

/// Drops the quantities with a half after them and no paragraph break
/// between (`3 meter en een half`, `2 miles and a half`, `3 km y medio`,
/// `50% and a half`, `een maand en een half na vandaag`): such a quantity
/// reads only its whole unit, so it is refused and stays free text. The
/// half closes the quantity only when it is no other unit's: the grammar
/// read it in a quantity of its own (`3 meters and a half square meter`),
/// or its unit follows it (`3 meter and a half liter`, `3 km y medio
/// litro`). Then the quantity before it stays.
///
/// A quantity with a half right after a hundred or a thousand in its
/// amount (`a hundred and a half kilometers`) is refused the same way:
/// [`half_after_hundred`].
pub(in crate::extract) fn drop_halved_quantities(doc: &Document, quantities: &mut Vec<QueryFilter>) {
    if quantities.is_empty() {
        return;
    }
    let src = doc.source();
    let toks = source_word_spans(doc);
    let read_apart =
        |half: usize| quantities.iter().any(|q| q.span.start <= toks[half].start && toks[half].end <= q.span.end);
    let halved: Vec<Span> = quantities
        .iter()
        .filter(|q| {
            let link = toks.partition_point(|t| t.start < q.span.end);
            half_after_span(src, &toks, q.span.end, link)
                .is_some_and(|half| !read_apart(half) && !unit_follows_half(src, &toks, link, half))
                || half_after_hundred(src, &toks, q.span)
        })
        .map(|q| q.span)
        .collect();
    quantities.retain(|q| !halved.contains(&q.span));
}

/// A half word in the English, Spanish or Dutch number grammars: `half`,
/// `halve`, `medio`, `media`.
fn is_half_word(lower: &str) -> bool {
    matches!(lower, "half" | "halve" | "medio" | "media")
}

/// Whether the words in `span` hold a half right after a hundred or a
/// thousand: `a hundred and a half`, `a thousand and one half`, `honderd
/// en een half`, `honderd en een halve`, `tweehonderd en een half`,
/// `ciento y medio`. The half may be half of the hundred (`ciento y
/// medio` is 150), so the amount has no reading.
fn half_after_hundred(src: &str, toks: &[Span], span: Span) -> bool {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.start < span.end);
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    (first..end).any(|k| {
        if !is(k, is_half_word) {
            return false;
        }
        let counted = k.checked_sub(1).filter(|&a| is(a, |w| matches!(w, "a" | "one" | "een" | "één")));
        let link = counted.unwrap_or(k).checked_sub(1).filter(|&l| is(l, |w| matches!(w, "and" | "en" | "y")));
        link.and_then(|l| l.checked_sub(1)).is_some_and(|w| w >= first && hundred(src, toks, w))
    })
}

/// Whether the words in `span`, a time reading, hold a unit with a half
/// after it and a hundred or a scale in the count before it: `a hundred
/// days and a half`, `cien días y medio`, `tweehonderd dagen en een half`.
/// As in money (`three hundred dollars and a half`), the half may be half
/// of the hundred, so the length has no reading. So does a count that a
/// hundred or a scale goes on into before the reading (`a hundred - 5
/// days and a half`, `cien y 5 días y medio`), as in money:
/// [`scale_goes_on`]. After digits or a count with no hundred it is half
/// of one unit (`100 days and a half`, `three days and a half`). When the
/// reading goes on with a unit of time, the half opens that unit and is
/// its own (`a hundred days and a half hour`).
fn half_after_scaled_unit(src: &str, toks: &[Span], span: Span) -> bool {
    let first = toks.partition_point(|t| t.end <= span.start);
    let end = toks.partition_point(|t| t.start < span.end);
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let led = scale_goes_on(src, toks, first) == Some(true);
    (first..end).any(|unit| {
        (led || (first..unit).any(|k| is(k, |w| scale_power(w).is_some())))
            && (unit + 1..end.min(unit + 4)).any(|half| {
                unit_before_half(src, toks, half) == Some(unit) && !(half + 1 < end && is(half + 1, is_unit))
            })
    })
}

/// Drops the lengths with a half right after a hundred or a thousand
/// (`a hundred and a half days`) or after the unit of one (`a hundred
/// days and a half`), which have no reading: [`half_after_hundred`],
/// [`half_after_scaled_unit`].
pub(in crate::extract) fn drop_hundred_halves(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| {
        f.surface.split(|c: char| !c.is_alphabetic()).any(|w| !w.is_empty() && with_lowercase(w, is_half_word))
    }) {
        return;
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| !half_after_hundred(src, &toks, f.span) && !half_after_scaled_unit(src, &toks, f.span));
}

/// A word that ends a written amount and starts the length's unit:
/// `days`, `business days`.
pub(super) fn is_unit_start(lower: &str) -> bool {
    is_unit(lower) || matches!(lower, "business" | "working")
}

/// A denominator, the fraction of a mixed number, or the unit alone. The
/// amount reader then refuses a paragraph break before it.
fn may_start_inside(src: &str, filter: &QueryFilter) -> bool {
    let before = src[..filter.span.start as usize].trim_end();
    before.ends_with(|c: char| c == '/' || c.is_ascii_digit() || is_vulgar(c))
}

/// Whether the filter ends at a digit, so it may be the amount of a unit
/// after it: `1/2` in `1/2 días`.
fn ends_on_digit(src: &str, filter: &QueryFilter) -> bool {
    matches!(filter.kind, FilterKind::Temporal(_))
        && src[..filter.span.end as usize].ends_with(|c: char| c.is_ascii_digit())
}

/// A day qualifier alone leaves a preceding slash date intact. English
/// `business` and `working` only open a length before `day` or `days`.
/// Spanish day qualifiers belong after the day word.
pub(super) fn standalone_qualifier(word: &str, day_follows: impl FnOnce() -> bool) -> bool {
    match crate::lang_model::compose_es_accents(word).as_ref() {
        "business" | "working" => !day_follows(),
        "laboral" | "laborales" | "laborable" | "laborables" | "hábil" | "hábiles" | "habil" | "habiles" => true,
        _ => false,
    }
}

fn starts_length_unit(src: &str, toks: &[Span], unit: usize) -> bool {
    let Some(word) = toks.get(unit) else { return false };
    with_lowercase(&src[word.range()], |w| {
        is_unit_start(w)
            && !standalone_qualifier(w, || {
                toks.get(unit + 1).is_some_and(|next| {
                    with_lowercase(&src[next.range()], |n| matches!(n, "day" | "days"))
                        && super::joins_words(&src[word.end as usize..next.start as usize])
                })
            })
    })
}

/// Whether the filter lies inside the written amount of the unit right
/// after it, so it reads the amount as something else: the slash date
/// `1/2` in `1/2 días después de hoy`, `hace 1/2 días` or `1/2 dag na
/// vandaag`. A fraction right before a unit is an amount, never a date.
/// The amount must hold a fraction and the filter must end where it ends,
/// so a full date keeps its reading: `02.01.2027 days`, `20270102 days`.
fn lies_inside(src: &str, toks: &[Span], filter: &QueryFilter) -> bool {
    let unit = toks.partition_point(|t| t.start < filter.span.end);
    let Some(u) = toks.get(unit).filter(|_| starts_length_unit(src, toks, unit)) else { return false };
    let prev_end = unit.checked_sub(1).map_or(0, |p| toks[p].end as usize);
    let tail = &src[prev_end..u.start as usize];
    let end = vulgar_before(tail)
        .map_or(prev_end, |at| prev_end + at + tail[at..].chars().next().map_or(0, |c| c.len_utf8()));
    end == filter.span.end as usize
        && amount_before(src, toks, unit).is_some_and(|a| a.fraction && a.start <= filter.span.start)
}

/// Whether a joining word follows the filter, so a shorter reading may
/// stop before `and a half`, `y medio` or `en een half`.
fn followed_by_joining_word(src: &str, filter: &QueryFilter) -> bool {
    let after = src[filter.span.end as usize..].trim_start();
    let link = after.split(char::is_whitespace).next().unwrap_or_default();
    ["and", "y", "en"].iter().any(|w| link.eq_ignore_ascii_case(w))
}

/// A shorter reading can end at the unit, as in `in 1 month` when the
/// query says `in 1 month and a half`. The filter must count the unit.
/// In `last week and half a dozen refunds`, the half starts a new phrase.
fn ends_before_half(src: &str, toks: &[Span], span: Span) -> bool {
    let unit = toks.partition_point(|t| t.end < span.end);
    if !toks.get(unit).is_some_and(|t| t.end == span.end && with_lowercase(&src[t.range()], is_unit)) {
        return false;
    }
    let amount = halved_amount(src, toks, unit);
    amount.first < unit
        && amount.start >= span.start
        && (unit + 2..toks.len().min(unit + 4)).any(|last| unit_before_half(src, toks, last) == Some(unit))
}

/// Whether a temporal filter is an invalid partial date that starts in a
/// priced `m/n` fraction.
pub(in crate::extract) fn priced_partial_temporal(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let partial = matches!(t.kind, TimeKind::Date | TimeKind::DateTime) && t.value_text.starts_with("XXXX-");
    partial && follows_priced_amount(src, filter.span.start as usize)
}

/// Drop a time or quantity filter that reads only part of a fraction, and
/// a temporal one that lies inside the amount of the unit after it.
pub(in crate::extract) fn drop_cut_amounts(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| may_start_inside(src, f) || followed_by_joining_word(src, f) || ends_on_digit(src, f)) {
        return;
    }
    let toks = source_word_spans(doc);
    // Selected filters are ordered and disjoint. The last digits of a
    // date or clock cannot count toward a later length (`12:30 1/2 hour`).
    let mut previous_end = 0;
    filters.retain(|f| {
        if priced_partial_temporal(src, f) {
            return false;
        }
        if followed_by_joining_word(src, f) && ends_before_half(src, &toks, f.span) {
            return false;
        }
        let boundary = std::mem::replace(&mut previous_end, f.span.end);
        let toks = &toks[toks.partition_point(|t| t.end <= boundary)..];
        if ends_on_digit(src, f) && lies_inside(src, toks, f) {
            return false;
        }
        if !may_start_inside(src, f) {
            return true;
        }
        // The filter starts on a word, or on a fraction symbol, which
        // has no word span: `½ hours ago` in `3000000 ½ hours ago`.
        let at = toks.partition_point(|t| t.start < f.span.start);
        let on_symbol = src[f.span.start as usize..].starts_with(is_vulgar);
        if toks.get(at).is_none_or(|t| t.start != f.span.start && !on_symbol) {
            return true;
        }
        let unit = (at..toks.len().min(at + 3)).find(|&u| with_lowercase(&src[toks[u].range()], is_unit_start));
        !unit.and_then(|u| amount_before(src, toks, u)).is_some_and(|a| a.fraction && a.start < f.span.start)
    });
}
