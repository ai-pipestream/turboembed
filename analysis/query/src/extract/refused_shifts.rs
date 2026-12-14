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
fn is_unit(lower: &str) -> bool {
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

/// A written amount: `3`, `1.5`, `0,001`.
fn is_amount(word: &str) -> bool {
    word.bytes().any(|b| b.is_ascii_digit()) && word.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
}

/// Whether the text holds a written fraction, a digit, a decimal mark
/// and a digit: `1.5`, `0,001`. A whole length moves a day exactly, so
/// only a fraction can be refused.
fn has_fraction(text: &str) -> bool {
    text.as_bytes().windows(3).any(|w| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',') && w[2].is_ascii_digit())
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
    if ago_before || !is(relation, is_relation) || !is(relation.checked_sub(1)?, is_unit) {
        return None;
    }
    let first = comparison_before(src, toks, relation).or_else(|| bare_length_before(src, toks, relation))?;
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

/// Where the length starts when the words just before `relation` read a
/// length of a day unit with a written fraction, which the grammar moves
/// the day by through `relation` when it is exact.
fn bare_length_before(src: &str, toks: &[Span], relation: usize) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let unit = relation - 1;
    if !is(unit, is_day_unit) || !is(relation, has_bare_rule) {
        return None;
    }
    let words = (unit.saturating_sub(MAX_LENGTH_WORDS)..=unit)
        .rev()
        .take_while(|&k| is_amount(&src[toks[k].range()]) || is(k, is_length_word));
    let amount = words.filter(|&k| is_amount(&src[toks[k].range()])).last()?;
    let first = toks[amount].start;
    has_fraction(&src[first as usize..toks[unit].start as usize]).then_some(first)
}

/// Drops the temporal filters of a phrase that moves a day by a length
/// the grammar refuses: the day's own filter, and any filter the length
/// or the comparison read alone.
pub(super) fn drop_refused_shifts(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| may_follow_relation(src, f)) {
        return;
    }
    let toks = source_word_spans(doc);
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
