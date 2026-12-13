//! A comparison of a length that moves a day which the grammar refuses:
//! `less than 1.5 months after today`, `más de 1,5 meses después de
//! hoy`, `minder dan 1,5 maand na vandaag`. The grammar reads `less than`
//! or `more than` a length `after` or `before` a day as one mention or
//! not at all: it refuses a length with no exact span from a day, such as
//! a fraction of a month, a year or a working day, or days that come to
//! no whole second. Its parts can still read alone: the day after the
//! relation bounds the query at that day, which excludes the span the
//! query asks for, and the comparison can read as a duration. So when no
//! filter covers the phrase from the comparison to the day, the whole
//! phrase is refused: its filters are dropped and it stays free text.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::TimeGrain;

use crate::lang_model::{is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::source_word_spans;

/// How many words a length can take between the comparison and the
/// relation: `1.5 business days`, `a month and a half`.
const MAX_LENGTH_WORDS: usize = 6;

fn is_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "antes" | "na" | "voor") || is_despues(lower)
}

/// A word between a relation and its day: `después de hoy`, `after the
/// 2026-07-01`, `después de la navidad`.
fn is_relation_link(lower: &str) -> bool {
    matches!(lower, "de" | "del" | "the" | "el" | "la" | "het")
}

/// The last word of a length of time, in English, Spanish or Dutch.
#[rustfmt::skip]
fn is_unit(lower: &str) -> bool {
    matches!(
        lower,
        "second" | "seconds" | "sec" | "secs" | "minute" | "minutes" | "min" | "mins" | "hour" | "hours" | "hr" | "hrs"
            | "day" | "days" | "week" | "weeks" | "wk" | "wks" | "fortnight" | "fortnights" | "weekend" | "weekends"
            | "weekday" | "weekdays" | "month" | "months" | "year" | "years" | "yr" | "yrs"
            | "segundo" | "segundos" | "minuto" | "minutos" | "hora" | "horas" | "día" | "días" | "dia" | "dias"
            | "semana" | "semanas" | "quincena" | "quincenas" | "finde" | "findes" | "mes" | "meses" | "año" | "años"
            | "hábil" | "hábiles" | "habil" | "habiles"
            | "seconde" | "seconden" | "minuut" | "minuten" | "uur" | "uren" | "dag" | "dagen" | "werkdag" | "werkdagen"
            | "weken" | "maand" | "maanden" | "jaar" | "jaren"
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

/// Whether the filter is a day and the word before it, or its own first
/// word, is a relation word, so it may be the day of a moved length.
fn may_follow_relation(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let before = src[..filter.span.start as usize].trim_end();
    let last = before.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let first = filter.surface.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    t.grain == TimeGrain::Day
        && (with_lowercase(last, |w| is_relation(w) || is_relation_link(w)) || with_lowercase(first, is_relation))
}

/// Where the comparison starts when the words before the day at `start`
/// read a comparison the grammar has a rule for, a length ending in a
/// unit, and the relation, all on one line.
fn comparison_before(src: &str, toks: &[Span], start: u32) -> Option<u32> {
    let word = |k: usize| &src[toks[k].range()];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    let at = toks.partition_point(|t| t.end <= start);
    // The relation is in the filter (`after today`) or just before it.
    let mut relation =
        if toks.get(at).is_some_and(|t| t.start == start) && is(at, is_relation) { at } else { at.checked_sub(1)? };
    for _ in 0..2 {
        if is(relation, is_relation_link) {
            relation = relation.checked_sub(1)?;
        }
    }
    if !is(relation, is_relation) || !is(relation.checked_sub(1)?, is_unit) {
        return None;
    }
    let first = relation.saturating_sub(MAX_LENGTH_WORDS + 1).max(1);
    let link = (first..relation - 1).rev().find(|&k| {
        with_lowercase(word(k - 1), |cue| {
            with_lowercase(word(k), |link| with_lowercase(word(relation), |rel| has_rule(cue, link, rel)))
        })
    })?;
    let cue = toks[link - 1].start;
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    (!src[cue as usize..start as usize].contains(line_break)).then_some(cue)
}

/// Drops the temporal filters of a comparison that moves a day by a
/// length the grammar refuses: the day's own filter, and any filter the
/// comparison's length read alone.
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
            let cue = comparison_before(src, &toks, f.span.start)?;
            (cue < f.span.start).then(|| Span::new(cue, f.span.end))
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
}
