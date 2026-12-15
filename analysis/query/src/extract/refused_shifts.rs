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
//! a day moved by its own length reads apart from it. The grammar moves
//! no weekend, so a fraction moving one (`1.5 weeks after the weekend`)
//! is refused as before a day, with any comparison before the fraction
//! and one more word before a bare weekend (`after the long weekend`),
//! and a whole length reads apart from it. A
//! length whose unit one language shares with another (`week` is English
//! and Dutch) can read alone when no filter reads the day it moves at
//! all: `1,5 week na vandaag`. It is refused the same way.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Portion, TimeGrain, TimeKind};
use turbo_grammar::{DUTCH, DUTCH_TIMES, ENGLISH, ENGLISH_TIMES, Grammar, SPANISH, SPANISH_TIMES};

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

/// The first word of an English or Dutch weekend filter with no
/// determiner of its own: `weekend` in `after the long weekend`, not
/// `this weekend`.
fn is_weekend_noun(lower: &str) -> bool {
    matches!(lower, "weekend" | "weekends")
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

/// Whether `cue link` is a comparison the grammar reads before a length:
/// `less than`, `menos de`, `meer dan`.
fn is_comparison(cue: &str, link: &str) -> bool {
    matches!(
        (cue, link),
        ("less" | "more", "than") | ("menos" | "más" | "mas", "de") | ("minder" | "meer" | "langer", "dan")
    )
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
/// month, or it is a whole weekend, whose relation may stand one more
/// word back (`after the long weekend`).
fn may_follow_relation(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let before = src[..filter.span.start as usize].trim_end();
    let last = before.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let first = filter.surface.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let ago = with_lowercase(first, |w| w == "ago");
    ago || is_plain_weekend(t, &filter.surface)
        || is_plain_day(filter, t)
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

/// Whether the filter is a whole weekend with no length of its own: `after
/// the weekend`, `na het weekend`, `después del fin de semana`. The
/// grammar moves no weekend by a length, so only a fraction before one is
/// refused, as it is before a day: a whole length reads apart from it.
fn is_plain_weekend(t: &TemporalFilter, surface: &str) -> bool {
    t.grain == TimeGrain::Weekend
        && t.modifier.portion == Portion::Whole
        && !surface.bytes().any(|b| b.is_ascii_digit())
}

/// Where the phrase moving the day at `start` starts, when the words
/// before it read a length ending in a unit and the relation, all on one
/// line, and either a comparison the grammar has a rule for before the
/// length or a written fraction of a day unit with no comparison. With
/// `weekend`, the length must hold a written fraction of a day unit even
/// after a comparison, any comparison right before it is part of the
/// phrase, and a bare weekend may take one more word after the relation
/// and its links, with only spaces after it: `after the long weekend`.
fn phrase_before(src: &str, toks: &[Span], start: u32, weekend: bool) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let at = toks.partition_point(|t| t.end <= start);
    // The relation is in the filter (`after today`, `ago`) or just before
    // it. `ago` takes no day after it: `1.5 months ago today`.
    let mut relation =
        if toks.get(at).is_some_and(|t| t.start == start) && is(at, is_relation) { at } else { at.checked_sub(1)? };
    let spaced = |k: usize| src[toks[k].end as usize..toks[k + 1].start as usize].chars().all(char::is_whitespace);
    let word = |k: usize| src[toks[k].range()].chars().all(char::is_alphabetic);
    let adjective = !is(relation, is_relation) && !is(relation, is_relation_link) && word(relation);
    if weekend && relation + 1 == at && is(at, is_weekend_noun) && adjective && spaced(relation) {
        relation = relation.checked_sub(1)?;
    }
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
    let bare = bare_length_before(src, toks, unit, relation, halved.is_some());
    let first = if weekend {
        let length = bare?;
        comparison_just_before(src, toks, length).unwrap_or(length)
    } else {
        comparison_before(src, toks, relation).or(bare)?
    };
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

/// Where the comparison starts when the two words just before `length`
/// read one, with or without a rule for the relation after the length:
/// `less than` in `less than 1.5 weeks before the weekend`.
fn comparison_just_before(src: &str, toks: &[Span], length: u32) -> Option<u32> {
    let word = |k: usize| &src[toks[k].range()];
    let link = toks.partition_point(|t| t.start < length).checked_sub(1)?;
    let cue = link.checked_sub(1)?;
    with_lowercase(word(cue), |cue| with_lowercase(word(link), |link| is_comparison(cue, link)))
        .then_some(toks[cue].start)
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

/// Whether the filter is a length with a relation word right after it on
/// one line: `1,5 week` in `1,5 week na vandaag`.
fn may_precede_relation(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let after = src[filter.span.end as usize..].trim_start_matches([' ', '\t']);
    let word = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    t.kind == TimeKind::Duration && with_lowercase(word, has_bare_rule)
}

/// A word the English, Spanish or Dutch time grammar names a time by:
/// `vandaag`, `morgen`, `hoy`, `today`, `monday`.
fn is_time_word(lower: &str) -> bool {
    let grammars: [(&dyn Grammar, u16); 3] =
        [(&ENGLISH_TIMES, ENGLISH.dims()), (&SPANISH_TIMES, SPANISH.dims()), (&DUTCH_TIMES, DUTCH.dims())];
    grammars.iter().any(|&(times, numbers)| times.lexicon().lookup(lower).iter().any(|e| e.dim.0 >= numbers))
}

/// Where the day starts that the length `filter` moves through the
/// relation right after it, when a time grammar has a word for that day
/// and no filter reads it, all on one line: `vandaag` in `1,5 week na
/// vandaag`, which a profile without the Dutch grammar does not read and
/// the Dutch grammar refuses as a whole.
fn unread_day_after(src: &str, toks: &[Span], filters: &[QueryFilter], filter: &QueryFilter) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let relation = toks.partition_point(|t| t.start < filter.span.end);
    let mut day = relation + 1;
    while day < toks.len() && day <= relation + 2 && is(day, is_relation_link) {
        day += 1;
    }
    let word = *toks.get(day)?;
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    let read = filters.iter().any(|f| f.span.overlaps(word));
    (is(day, is_time_word) && !read && !src[filter.span.end as usize..word.start as usize].contains(line_break))
        .then_some(word.start)
}

/// Drops the temporal filters of a phrase that moves a day by a length
/// the grammar refuses: the day's own filter, and any filter the length
/// or the comparison read alone. A length that moves a day no filter
/// reads (`1,5 week na vandaag`) is refused the same way when the length
/// is one the grammar refuses to move a day by.
pub(super) fn drop_refused_shifts(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| may_follow_relation(src, f) || may_precede_relation(src, f)) {
        return;
    }
    let toks = source_word_spans(doc);
    let mut refused: Vec<Span> = filters
        .iter()
        .filter(|f| may_follow_relation(src, f))
        .filter_map(|f| {
            let weekend = matches!(&f.kind, FilterKind::Temporal(t) if t.grain == TimeGrain::Weekend);
            let first = phrase_before(src, &toks, f.span.start, weekend)?;
            (first < f.span.start).then(|| Span::new(first, f.span.end))
        })
        .collect();
    refused.extend(filters.iter().filter(|f| may_precede_relation(src, f)).filter_map(|f| {
        let day = unread_day_after(src, &toks, filters, f)?;
        let first = phrase_before(src, &toks, day, false)?;
        Some(Span::new(first, day))
    }));
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
}
