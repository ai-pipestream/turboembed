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
//! a day moved by its own length reads apart from it. A quantity that
//! reads the refused length reads it back, so it is dropped with the
//! phrase, even when no filter reads the day it moves.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Portion, TimeGrain, TimeKind};

use crate::lang_model::{is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter, TemporalFilter};
use crate::one_pass_filters::source_word_spans;

use super::written_amounts::{Amount, amount_before, halved_amount, unit_before_half};

/// How many words one part of a length can take after its amount: `1.5
/// business days`, `1,5 días hábiles`.
const MAX_PART_WORDS: usize = 3;

fn is_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(lower)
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
fn phrase_before(src: &str, toks: &[Span], filter: &QueryFilter) -> Option<u32> {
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
    if !gap.chars().all(|c| crate::one_pass_filters::same_line_gap_char(c) || c == ',' || turbo_unicode::props::dash(c))
    {
        return None;
    }
    let ago_before = relation < at && is(relation, |w| w == "ago");
    if ago_before || !is(relation, is_relation) {
        return None;
    }
    let last = relation.checked_sub(1)?;
    let unit = unit_before_half(src, toks, last).unwrap_or(last);
    if !is(unit, is_unit) {
        return None;
    }
    // Clock units move the reference instant, but read separately from
    // a day in phrases like `2.5 hours after today`.
    let clock = is(relation, |w| w == "ago")
        || matches!(&filter.kind, FilterKind::Temporal(t) if t.value_text == "PRESENT_REF");
    let length = fractional_length_before(src, toks, unit, unit != last, clock)?;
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
/// (`2 days 1.5 months after today`).
fn fractional_length_before(
    src: &str,
    toks: &[Span],
    mut unit: usize,
    mut halved: bool,
    clock: bool,
) -> Option<Amount> {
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
    let mut fraction = false;
    loop {
        // Back over the unit and the words inside the part to its amount:
        // `1.5 business days`, `1,5 días hábiles`.
        let mut part = unit;
        let amount = if halved {
            halved_amount(src, toks, unit)
        } else {
            loop {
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
            }
        };
        fraction |= amount.fraction && (clock || is(unit, is_day_unit));
        let first = amount.first;
        if first < 2 || !is(first - 1, is_joining_word) || !is(first - 2, is_unit) {
            return fraction.then_some(amount);
        }
        unit = first - 2;
        halved = false;
    }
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
/// as a date is dropped too. Returns the refused spans so the caller
/// can drop other filters that read the same phrase back.
pub(super) fn drop_refused_shifts(doc: &Document, filters: &mut Vec<QueryFilter>) -> Vec<Span> {
    let src = doc.source();
    let lone_unit = |f: &QueryFilter| with_lowercase(&f.surface, is_day_unit);
    if !filters.iter().any(|f| may_follow_relation(src, f) || lone_unit(f)) {
        return Vec::new();
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| !is_unit_of_fraction(src, &toks, f));
    let refused: Vec<Span> = filters
        .iter()
        .filter(|f| may_follow_relation(src, f))
        .filter_map(|f| {
            let first = phrase_before(src, &toks, f)?;
            (first < f.span.start).then(|| Span::new(first, f.span.end))
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
    refused
}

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
