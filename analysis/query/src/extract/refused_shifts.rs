//! A length the grammar cannot move a day or the reference time by: `1.5 months
//! after today`, `less than 1.5 months after today`, `1,5 meses después
//! de hoy`, `minder dan 1,5 maand na vandaag`, `1.5 years ago`. The
//! grammar reads a length `after`, `before` or `from` a day (or `ago` or `from now`),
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
//! a day moved by its own length reads apart from it. A day-unit length
//! with a half after its unit before `ago` or `geleden` (`1 week and a
//! half ago`, `1 week en een half geleden`) is refused the same way:
//! the half reads with the length, so neither the length before it nor a
//! bare `ago` after it reads alone. Every part of a longer length is
//! refused with it (`1 maand en 1 week en een half geleden`), and a
//! quantity with such a tail is dropped whatever its unit (`1 hour, and
//! a half ago`), as the time pass refuses the length of any unit. A
//! quantity that reads a refused length reads it back, so it is dropped
//! with the phrase, even when no filter reads the day it moves; that
//! pass is in [`quantities`].

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Portion, TimeGrain, TimeKind};

use crate::lang_model::{is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter, TemporalFilter};
use crate::one_pass_filters::source_word_spans;

use super::written_amounts::{Amount, amount_before};

mod quantities;

pub(super) use quantities::drop_quantities_in_refused_spans;

/// How many words one part of a length can take after its amount: `1.5
/// business days`, `1,5 días hábiles`.
const MAX_PART_WORDS: usize = 3;

fn is_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(lower)
}

/// A relation after the length with no day after it: `3 days ago`, `3
/// dagen geleden`.
fn is_postposed(lower: &str) -> bool {
    matches!(lower, "ago" | "geleden")
}

/// Whether `gap` keeps two words of one phrase on one line: spaces, or
/// an inline comma or dash.
fn inline_gap(gap: &str) -> bool {
    gap.chars().all(|c| crate::one_pass_filters::same_line_gap_char(c) || c == ',' || turbo_unicode::props::dash(c))
}

/// A word between a relation and its day: `después de hoy`, `after the
/// 2026-07-01`, `después de la navidad`.
fn is_relation_link(lower: &str) -> bool {
    matches!(lower, "de" | "del" | "the" | "el" | "la" | "het")
}

/// In `after the day after tomorrow` the second `after` belongs to
/// the date. Find the relation just before that date.
fn outer_relation(src: &str, toks: &[Span], inner: usize) -> Option<usize> {
    let word = |k: usize| &src[toks[k].range()];
    let day = inner.checked_sub(1)?;
    let last = toks.get(inner + 1)?;
    if !word(day).eq_ignore_ascii_case("day")
        || !((word(inner).eq_ignore_ascii_case("after") && src[last.range()].eq_ignore_ascii_case("tomorrow"))
            || (word(inner).eq_ignore_ascii_case("before") && src[last.range()].eq_ignore_ascii_case("yesterday")))
    {
        return None;
    }
    let before = day.checked_sub(1)?;
    let outer = if word(before).eq_ignore_ascii_case("the") { before.checked_sub(1)? } else { before };
    let connected = (outer..=inner).all(|i| {
        crate::one_pass_filters::same_line_whitespace_gap(&src[toks[i].end as usize..toks[i + 1].start as usize])
    });
    (connected && with_lowercase(word(outer), is_relation)).then_some(outer)
}

/// A conjunction joins two parts of a length only if the words
/// on both sides belong to the same sentence.
fn joins_parts(src: &str, toks: &[Span], k: usize) -> bool {
    if k == 0 || k + 1 >= toks.len() {
        return false;
    }
    (k - 1..=k).all(|i| {
        let mut gap = &src[toks[i].end as usize..toks[i + 1].start as usize];
        // In “and ½ years” the amount sits in the gap before the unit.
        if i == k {
            gap = gap.trim_end_matches(crate::one_pass_filters::same_line_gap_char);
            let fraction = |c| matches!(c, '\u{BC}'..='\u{BE}' | '\u{2150}'..='\u{215E}');
            gap = gap.strip_suffix(fraction).unwrap_or(gap);
        }
        gap.chars().all(|c| crate::one_pass_filters::same_line_gap_char(c) || c == ',' || turbo_unicode::props::dash(c))
    })
}

#[test]
fn conjunction_before_a_fraction_symbol() {
    // A fraction symbol has no word span of its own.
    for (gap, joins) in [(" ½ ", true), (" ⅓ ", true), (" ¼ ", true), (". ½ ", false), ("\n½ ", false), (" ½! ", false)]
    {
        let src = format!("month and{gap}years");
        let end = src.len() as u32;
        let words = [Span::new(0, 5), Span::new(6, 9), Span::new(end - 5, end)];
        assert_eq!(joins_parts(&src, &words, 1), joins, "{src:?}");
    }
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

/// A word of one part of a length after its amount: `1.5 business
/// days`, `1,5 días hábiles`.
fn is_part_word(lower: &str) -> bool {
    is_unit(lower) || matches!(lower, "business" | "working")
}

/// A word joining two parts of one length: `1 month and 1.5 days`, `1
/// mes y 1,5 días`, `1 maand en 1,5 dag`.
fn is_joining_word(lower: &str) -> bool {
    matches!(lower, "and" | "y" | "en")
}

/// The word after a half tail (`en (een) half`, `and (a) half`, `y
/// medio` or `y media`) that starts right after the unit at `unit`,
/// when the words stand on one line.
fn tail_after(src: &str, toks: &[Span], unit: usize) -> Option<usize> {
    let word = |k: usize| toks.get(k).map(|t| &src[t.range()]);
    let is = |k: usize, f: fn(&str) -> bool| word(k).is_some_and(|w| with_lowercase(w, f));
    let gap =
        |k: usize| toks.get(k + 1).is_some_and(|next| inline_gap(&src[toks[k].end as usize..next.start as usize]));
    let join = unit.checked_add(1)?;
    if !gap(unit) {
        return None;
    }
    if is(join, |w| w == "y") {
        return (gap(join) && is(join + 1, |w| matches!(w, "medio" | "media"))).then_some(join + 2);
    }
    let dutch = is(join, |w| w == "en");
    if !dutch && !is(join, |w| w == "and") || !gap(join) {
        return None;
    }
    if is(join + 1, |w| w == "half") {
        return Some(join + 2);
    }
    let article = if dutch { is(join + 1, |w| w == "een") } else { is(join + 1, |w| w == "a") };
    (article && gap(join + 1) && is(join + 2, |w| w == "half")).then_some(join + 3)
}

/// The unit before a half tail (`en (een) half`, `and (a) half`, `y
/// medio` or `y media`) that ends right before the relation at
/// `relation`, when the words stand on one line.
fn tail_unit_before(src: &str, toks: &[Span], relation: usize) -> Option<usize> {
    let word = |k: usize| toks.get(k).map(|t| &src[t.range()]);
    let is = |k: usize, f: fn(&str) -> bool| word(k).is_some_and(|w| with_lowercase(w, f));
    let gap =
        |k: usize| toks.get(k + 1).is_some_and(|next| inline_gap(&src[toks[k].end as usize..next.start as usize]));
    let half = relation.checked_sub(1)?;
    if !gap(half) {
        return None;
    }
    if is(half, |w| matches!(w, "medio" | "media")) {
        let join = half.checked_sub(1)?;
        let unit = join.checked_sub(1)?;
        return (is(join, |w| w == "y") && gap(join) && gap(unit) && is(unit, is_unit)).then_some(unit);
    }
    if !is(half, |w| w == "half") {
        return None;
    }
    let prev = half.checked_sub(1)?;
    if !gap(prev) {
        return None;
    }
    if is(prev, |w| matches!(w, "en" | "and")) {
        let unit = prev.checked_sub(1)?;
        return (gap(unit) && is(unit, is_unit)).then_some(unit);
    }
    let dutch = is(prev, |w| w == "een");
    if !dutch && !is(prev, |w| w == "a") {
        return None;
    }
    let join = prev.checked_sub(1)?;
    let agree = if dutch { is(join, |w| w == "en") } else { is(join, |w| w == "and") };
    if !agree || !gap(join) {
        return None;
    }
    let unit = join.checked_sub(1)?;
    (gap(unit) && is(unit, is_unit)).then_some(unit)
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
/// be the day of a moved length. A length can also move `now`, and
/// an isolated `ago` can read as a month.
fn may_follow_relation(src: &str, filter: &QueryFilter) -> bool {
    let FilterKind::Temporal(t) = &filter.kind else { return false };
    let before = src[..filter.span.start as usize].trim_end();
    let last = before.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let first = filter.surface.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    let ago = with_lowercase(first, |w| w == "ago");
    ago || (t.value_text == "PRESENT_REF" || is_plain_day(filter, t))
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

/// The start of a fractional length on the same line as the anchor,
/// including a comparison if the grammar can use it for this relation.
fn phrase_before(src: &str, toks: &[Span], filters: &[QueryFilter], filter: &QueryFilter) -> Option<u32> {
    let start = filter.span.start;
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
    relation = outer_relation(src, toks, relation).unwrap_or(relation);
    // A sentence break separates two filters. An inline comma or dash
    // still joins the length to the relation.
    let gap = &src[toks[relation.checked_sub(1)?].end as usize..toks[relation].start as usize];
    if !inline_gap(gap) {
        return None;
    }
    let ago_before = relation < at && is(relation, |w| w == "ago");
    if ago_before || !is(relation, is_relation) {
        return None;
    }
    // A half after the unit can stand between the unit and the relation:
    // `1 week and a half ago`. It reads with the length only when no
    // duration spans it: a duration that already holds the half (`1
    // semana y media` in `1 semana y media ago`) reads with the length
    // before the relation itself.
    let tail = tail_unit_before(src, toks, relation).filter(|&unit| {
        !filters.iter().any(|f| {
            matches!(&f.kind, FilterKind::Temporal(t) if t.kind == TimeKind::Duration)
                && toks[unit + 1..relation].iter().any(|t| f.span.contains(*t))
        })
    });
    let unit = match tail {
        Some(unit) => unit,
        None if is(relation - 1, is_unit) => relation - 1,
        None => return None,
    };
    // Clock units move the reference instant, but read separately from
    // a day in phrases like `2.5 hours after today`.
    let clock = is(relation, |w| w == "ago")
        || matches!(&filter.kind, FilterKind::Temporal(t) if t.value_text == "PRESENT_REF");
    let length = fractional_length_before(src, toks, unit, clock, tail.is_some())?;
    let first = comparison_before(src, toks, length.first, relation)
        .or_else(|| ((clock || is(unit, is_day_unit)) && is(relation, has_bare_rule)).then_some(length.start))?;
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    (!src[first as usize..start as usize].contains(line_break)).then_some(first)
}

/// Where the comparison starts when the two words just before the length
/// at `length` read a comparison the grammar has a rule for. A comparison
/// further back belongs to another mention: `less than 3 kg 1.5 months
/// after today`.
fn comparison_before(src: &str, toks: &[Span], length: usize, relation: usize) -> Option<u32> {
    let word = |k: usize| &src[toks[k].range()];
    let (cue, link) = (length.checked_sub(2)?, length - 1);
    with_lowercase(word(cue), |cue| {
        with_lowercase(word(link), |link| with_lowercase(word(relation), |rel| has_rule(cue, link, rel)))
    })
    .then(|| toks[cue].start)
}

/// The first amount of a length with at least one fractional part.
/// Walk back through parts joined by `and`, `y` or `en` (`1 month and
/// 1.5 days`). A length without a joining word is a separate mention
/// (`2 days 1.5 months after today`). A half tail after the last unit
/// (`1 week and a half ago`) counts as a fractional part of a day unit,
/// or of any unit when the length moves the reference time.
fn fractional_length_before(src: &str, toks: &[Span], last: usize, clock: bool, tail: bool) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    // Ignore a joining word separated from either part by a sentence
    // or line break. The nearest amount still belongs to the move.
    let word = |k: usize| {
        let text = word(k);
        if with_lowercase(text, is_joining_word) && !joins_parts(src, toks, k) { "" } else { text }
    };
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    // The words of one part sit on one line in one sentence: in `version
    // 1.5. Months after today` the amount ends a sentence, so it is no
    // length of the unit after it.
    let inline_after = |k: usize| {
        src[toks[k].end as usize..toks[k + 1].start as usize]
            .chars()
            .all(|c| crate::one_pass_filters::same_line_gap_char(c) || turbo_unicode::props::dash(c))
    };
    let mut unit = last;
    let mut fraction = tail && (clock || is(last, is_day_unit));
    loop {
        // Back over the unit and the words inside the part to its amount:
        // `1.5 business days`, `1,5 días hábiles`.
        let mut part = unit;
        let amount = loop {
            if unit - part >= MAX_PART_WORDS || !is(part, is_part_word) {
                return None;
            }
            if let Some(amount) = amount_before(src, toks, part) {
                break amount;
            }
            part = part.checked_sub(1)?;
            if !inline_after(part) {
                return None;
            }
        };
        fraction |= amount.fraction && (clock || is(unit, is_day_unit));
        let first = amount.first;
        if first < 2 || !is(first - 1, is_joining_word) || !is(first - 2, is_unit) {
            return fraction.then_some(amount);
        }
        unit = first - 2;
    }
}

/// Whether the filter is a day-unit length (a duration or a quantity)
/// that a half tail may follow on one line: `1 week` in `1 week en een
/// half geleden`, `een week` there.
fn may_precede_tail(src: &str, filter: &QueryFilter) -> bool {
    may_precede_tail_unit(src, filter, is_day_unit)
}

/// Whether the filter is a length of `unit` that a half tail may follow
/// on one line. The quantity pass takes any time unit: the time pass
/// refuses a half-tailed length of any unit before `ago`, so a clock
/// quantity with such a tail (`1 hour` in `1 hour, and a half ago`) is
/// dropped with the day units.
fn may_precede_tail_unit(src: &str, filter: &QueryFilter, unit: fn(&str) -> bool) -> bool {
    let length = match &filter.kind {
        FilterKind::Temporal(t) => t.kind == TimeKind::Duration,
        FilterKind::Quantity(_) => true,
        _ => false,
    };
    if !length {
        return false;
    }
    let last = filter.surface.rsplit(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    if !with_lowercase(last, unit) {
        return false;
    }
    let after = src[filter.span.end as usize..].trim_start_matches(|c: char| {
        crate::one_pass_filters::same_line_gap_char(c) || c == ',' || turbo_unicode::props::dash(c)
    });
    let word = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    with_lowercase(word, |w| matches!(w, "en" | "and" | "y"))
}

/// The last unit of a length whose parts join forward from `unit` with
/// `en`, `and` or `y`: `week` in `1 maand en 1 week en een half
/// geleden`. Each hopped part carries its own amount starting after the
/// join, as [`fractional_length_before`] asks from the other end, and no
/// joining word stands between the join and that amount; a part without
/// one ends the walk, so only one clean length is crossed.
fn last_joined_unit(src: &str, toks: &[Span], unit: usize) -> usize {
    let word = |k: usize| &src[toks[k].range()];
    let mut last = unit;
    while let Some(join) = last.checked_add(1).filter(|&join| {
        tail_after(src, toks, last).is_none()
            && join + 1 < toks.len()
            && with_lowercase(word(join), is_joining_word)
            && joins_parts(src, toks, join)
    }) {
        let mut part = None;
        for v in (join + 1..toks.len()).take(MAX_PART_WORDS + 3) {
            if !with_lowercase(word(v), is_unit) {
                continue;
            }
            let clean = amount_before(src, toks, v).is_some_and(|a| {
                a.first > join && !(join + 1..a.first).any(|k| with_lowercase(word(k), is_joining_word))
            });
            if clean {
                part = Some(v);
                break;
            }
        }
        let Some(part) = part else { break };
        last = part;
    }
    last
}

/// The end of `ago` or `geleden` after a half tail that follows the
/// length ending at `end` on one line, if any: `1 week` in `1 week en
/// een half geleden`, `1 maand` in `1 maand en 1 week en een half
/// geleden`. The unit may be a clock unit: the time pass refuses a
/// half-tailed length of any unit before `ago`, so the quantity pass
/// drops the clock lengths with the day units.
fn postposed_after_tail(src: &str, toks: &[Span], end: u32) -> Option<u32> {
    let unit = toks.partition_point(|t| t.end <= end).checked_sub(1)?;
    if toks[unit].end != end || !with_lowercase(&src[toks[unit].range()], is_unit) {
        return None;
    }
    let unit = last_joined_unit(src, toks, unit);
    let post = tail_after(src, toks, unit)?;
    let post_span = toks.get(post)?;
    // The tail joins the postposed word only on one line.
    if !inline_gap(&src[toks[post - 1].end as usize..post_span.start as usize]) {
        return None;
    }
    with_lowercase(&src[post_span.range()], is_postposed).then_some(post_span.end)
}

/// Drops the temporal filters of a phrase that moves a day by a length
/// the grammar refuses: the day's own filter, and any filter the length
/// or the comparison read alone. Returns the refused spans so the caller
/// can drop other filters that read the same phrase back.
pub(super) fn drop_refused_shifts(doc: &Document, filters: &mut Vec<QueryFilter>) -> Vec<Span> {
    let src = doc.source();
    if !filters.iter().any(|f| may_follow_relation(src, f) || may_precede_tail(src, f)) {
        return Vec::new();
    }
    let toks = source_word_spans(doc);
    let mut refused: Vec<Span> = filters
        .iter()
        .filter(|f| may_follow_relation(src, f))
        .filter_map(|f| {
            let first = phrase_before(src, &toks, filters, f)?;
            (first < f.span.start).then(|| Span::new(first, f.span.end))
        })
        .collect();
    // A day-unit length with a half tail before `ago` or `geleden` is
    // refused with the tail and the postposed word: `1 week` in `1 week
    // en een half geleden`.
    refused.extend(
        filters
            .iter()
            .filter(|f| may_precede_tail(src, f))
            .filter_map(|f| postposed_after_tail(src, &toks, f.span.end).map(|end| Span::new(f.span.start, end))),
    );
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
    refused
}

/// Drops a quantity length that a half tail and `ago` or `geleden`
/// follow on one line: `een week` in `een week en een half geleden`,
/// `1 hour` in `1 hour, and a half ago`. The time grammar refuses the
/// whole phrase, so the quantity must not read its first length alone.
pub(super) fn drop_tailed_quantities(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if !filters.iter().any(|f| may_precede_tail_unit(src, f, is_unit)) {
        return;
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| postposed_after_tail(src, &toks, f.span.end).is_none());
}
