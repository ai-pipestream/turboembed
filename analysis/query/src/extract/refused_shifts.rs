//! A length that moves a day which the grammar refuses: `1.5 months
//! after today`, `less than 1.5 months after today`, `1,5 meses después
//! de hoy`, `minder dan 1,5 maand na vandaag`, `1.5 years ago`. The
//! grammar reads a length `after`, `before` or `from` a day (or `ago`),
//! with or without `less than` or `more than` before it, as one mention
//! or not at all: it refuses a length with no exact span from a day, a
//! fraction of a month, a year, a weekend or a working day, or days that
//! come to no whole second. Its parts can still read alone: the day after
//! the relation bounds the query at that day, which excludes the span the
//! query asks for, a bare `ago` reads as a month, and the length or the
//! comparison can read as a duration. So when no filter covers the phrase
//! from the comparison or the length to the day, the whole phrase is
//! refused: its filters are dropped and it stays free text. Only a whole
//! day with no time is moved: a length before the end of a day or before
//! a day moved by its own length reads apart from it.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Portion, TimeGrain, TimeKind};

use crate::lang_model::{is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter, TemporalFilter};
use crate::one_pass_filters::source_word_spans;

use super::written_amounts::{amount_before, halved_start, unit_before_half};

/// How many words a length can take between the comparison and the
/// relation: `1.5 business days`, `a month and a half`.
const MAX_LENGTH_WORDS: usize = 6;

fn is_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(lower)
}

/// A word between a relation and its day: `después de hoy`, `after the
/// 2026-07-01`, `después de la navidad`.
fn is_relation_link(lower: &str) -> bool {
    matches!(lower, "de" | "del" | "the" | "el" | "la" | "het")
}

/// The last word of a length of time, in English, Spanish or Dutch.
pub(super) fn is_unit(lower: &str) -> bool {
    is_clock_unit(lower) || is_day_unit(lower)
}

#[rustfmt::skip]
fn is_clock_unit(lower: &str) -> bool {
    matches!(
        lower,
        "second" | "seconds" | "sec" | "secs" | "minute" | "minutes" | "min" | "mins" | "hour" | "hours" | "hr" | "hrs"
            | "segundo" | "segundos" | "minuto" | "minutos" | "hora" | "horas"
            | "seconde" | "seconden" | "minuut" | "minuten" | "uur" | "uren"
    )
}

/// The last word of a length the grammar moves a day by on its own. A
/// clock length after a day reads as two mentions (`36 hours after
/// today`), so it is not one.
#[rustfmt::skip]
fn is_day_unit(lower: &str) -> bool {
    matches!(
        lower,
        "day" | "days" | "week" | "weeks" | "wk" | "wks" | "fortnight" | "fortnights" | "weekend" | "weekends"
            | "weekday" | "weekdays" | "month" | "months" | "year" | "years" | "yr" | "yrs"
            | "día" | "días" | "dia" | "dias" | "semana" | "semanas" | "quincena" | "quincenas" | "finde" | "findes"
            | "mes" | "meses" | "año" | "años" | "hábil" | "hábiles" | "habil" | "habiles"
            | "dag" | "dagen" | "werkdag" | "werkdagen" | "weken" | "maand" | "maanden" | "jaar" | "jaren"
    )
}

/// A word inside a length between its amount and its unit: `1.5
/// business days`, `1 month and 1.5 days`.
fn is_length_word(lower: &str) -> bool {
    is_unit(lower) || matches!(lower, "business" | "working" | "and" | "y" | "en")
}

/// Whether the grammar has a rule for the comparison `cue link` moving a
/// day by `relation`. `less than 3 days before christmas` has none, so it
/// is not refused here.
fn has_rule(cue: &str, link: &str, relation: &str) -> bool {
    let despues = is_despues(relation);
    match (cue, link) {
        ("less", "than") => relation == "after",
        ("more", "than") => matches!(relation, "after" | "before"),
        ("menos", "de") => despues,
        ("más" | "mas", "de") => despues || relation == "antes",
        ("minder", "dan") => relation == "na",
        ("meer", "dan") => matches!(relation, "na" | "voor"),
        ("langer", "dan") => relation == "voor",
        _ => false,
    }
}

/// Whether the grammar moves a day by a length with no comparison before
/// it through `relation`: `3 months after today`, `3 meses antes de hoy`,
/// `3 maanden vanaf vandaag`, `3 months ago`. Spanish `desde` has none.
fn has_bare_rule(relation: &str) -> bool {
    matches!(relation, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(relation)
}

/// Whether the filter is a day the grammar moves by a length and the
/// word before it, or its own first word, is a relation word, so it may
/// be the day of a moved length, or it is a bare `ago`, which reads as a
/// month.
fn may_follow_relation(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let before = src[..filter.span.start as usize].trim_end();
    let last = before.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let first = filter.surface.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let ago = with_lowercase(first, |w| w == "ago");
    ago || is_plain_day(filter, t)
        && (with_lowercase(last, |w| is_relation(w) || is_relation_link(w)) || with_lowercase(first, is_relation))
}

/// Whether the filter is a whole day with no time and no length of its
/// own, the only day the grammar moves by a length: `today`, `next
/// monday`, `2026-07-01`. The end of a day (`after the end of the day`)
/// and a day moved by its own length (`hace 2 días`) are not moved again,
/// so a length before them reads apart from them.
fn is_plain_day(filter: &QueryFilter, t: &TemporalFilter) -> bool {
    t.grain == TimeGrain::Day
        && t.modifier.portion == Portion::Whole
        && matches!(t.kind, TimeKind::Date | TimeKind::DateRange)
        && !filter.surface.split(|c: char| !c.is_alphabetic()).any(|w| with_lowercase(w, is_unit))
}

/// Where the phrase moving the day at `start` starts, when the words
/// before it read a length ending in a unit and the relation, all on one
/// line, and either a comparison the grammar has a rule for before the
/// length or a written fraction of a day unit with no comparison.
fn phrase_before(src: &str, toks: &[Span], start: u32) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let at = toks.partition_point(|t| t.end <= start);
    // The relation is in the filter (`after today`, `ago`) or just before
    // it. `ago` takes no day after it: `1.5 months ago today`.
    let mut relation =
        if toks.get(at).is_some_and(|t| t.start == start) && is(at, is_relation) { at } else { at.checked_sub(1)? };
    for _ in 0..2 {
        if is(relation, is_relation_link) {
            relation = relation.checked_sub(1)?;
        }
    }
    let ago_before = relation < at && is(relation, |w| w == "ago");
    if ago_before || !is(relation, is_relation) {
        return None;
    }
    // The length ends in its unit or in a half after it: `a month and a
    // half ago`, `un mes y medio después de hoy`.
    let last = relation.checked_sub(1)?;
    let halved = unit_before_half(src, toks, last);
    let unit = halved.unwrap_or(last);
    if !is(unit, is_unit) {
        return None;
    }
    let first = comparison_before(src, toks, relation)
        .or_else(|| bare_length_before(src, toks, unit, relation, halved.is_some()))?;
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    (!src[first as usize..start as usize].contains(line_break)).then_some(first)
}

/// Where the comparison starts when the words before the length ending
/// just before `relation` read a comparison the grammar has a rule for.
fn comparison_before(src: &str, toks: &[Span], relation: usize) -> Option<u32> {
    let word = |k: usize| &src[toks[k].range()];
    let first = relation.saturating_sub(MAX_LENGTH_WORDS + 1).max(1);
    let link = (first..relation - 1).rev().find(|&k| {
        with_lowercase(word(k - 1), |cue| {
            with_lowercase(word(k), |link| with_lowercase(word(relation), |rel| has_rule(cue, link, rel)))
        })
    })?;
    Some(toks[link - 1].start)
}

/// Where the length starts when the words before `relation` read a
/// length of a day unit at `unit` with a written fraction (`1.5 months`,
/// `1 1/2 months`, `1½ months`, `1 y medio meses`) or with a half after
/// it (`a month and a half`, `un mes y medio`), which the grammar moves
/// the day by through `relation` when it is exact. Two amounts of one
/// length have a length word between them: `1 month and 1.5 days`.
fn bare_length_before(src: &str, toks: &[Span], unit: usize, relation: usize, halved: bool) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    if !is(unit, is_day_unit) || !is(relation, has_bare_rule) {
        return None;
    }
    let (mut k, mut first, mut fraction) = (unit, None, halved);
    if halved {
        let start = halved_start(src, toks, unit);
        first = Some(start);
        match toks.partition_point(|t| t.start < start).checked_sub(1) {
            Some(word) if is(word, is_length_word) => k = word,
            _ => return first,
        }
    }
    while k + MAX_LENGTH_WORDS > unit {
        if let Some(amount) = amount_before(src, toks, k) {
            first = Some(amount.start);
            fraction |= amount.fraction;
            match amount.first.checked_sub(1) {
                Some(word) if is(word, is_length_word) => k = word,
                _ => break,
            }
        } else {
            match k.checked_sub(1) {
                Some(word) if is(word, is_length_word) => k = word,
                _ => break,
            }
        }
    }
    first.filter(|_| fraction)
}

/// Whether the filter is only the unit of a length with a written
/// fraction before or a half after it: `weekend` in `half a weekend after
/// today` or `a weekend and a half ago`, which a profile with no rule for
/// the length reads as this weekend. A unit with an amount is a length,
/// not a date.
fn is_unit_of_fraction(src: &str, toks: &[Span], filter: &QueryFilter) -> bool {
    let at = toks.partition_point(|t| t.start < filter.span.start);
    if toks.get(at) != Some(&filter.span) || !with_lowercase(&filter.surface, is_day_unit) {
        return false;
    }
    amount_before(src, toks, at).is_some_and(|amount| amount.fraction)
        || (at + 2..(at + 4).min(toks.len())).any(|last| unit_before_half(src, toks, last) == Some(at))
}

/// Drops the temporal filters of a phrase that moves a day by a length
/// the grammar refuses: the day's own filter, and any filter the length
/// or the comparison read alone. A unit of a fractional length read alone
/// as a date is dropped too.
pub(super) fn drop_refused_shifts(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    let lone_unit = |f: &QueryFilter| with_lowercase(&f.surface, is_day_unit);
    if !filters.iter().any(|f| may_follow_relation(src, f) || lone_unit(f)) {
        return;
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| !is_unit_of_fraction(src, &toks, f));
    let refused: Vec<Span> = filters
        .iter()
        .filter(|f| may_follow_relation(src, f))
        .filter_map(|f| {
            let first = phrase_before(src, &toks, f.span.start)?;
            (first < f.span.start).then(|| Span::new(first, f.span.end))
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
}
