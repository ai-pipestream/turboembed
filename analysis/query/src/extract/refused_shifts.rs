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
//! day with no time is moved: a length before the end of a day reads
//! apart from it, while a day moved by its own length merges with the
//! move (`3 days after 2 days ago` is one Range). A length whose unit
//! one language shares with another (`week` is English and Dutch) can
//! read alone when no filter reads the day it moves at all: `1,5 week na
//! vandaag`. It is refused the same way. A quantity that reads the
//! refused length reads it back, so it is dropped with the phrase, even
//! when no filter reads the day it moves.

use turbo_analysis::{Document, Span};
use turbo_analysis_layers::{Portion, TimeGrain, TimeKind};
use turbo_grammar::engine::paragraph_break_in;
use turbo_grammar::lang::names_day;

use crate::lang_model::{is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter, TemporalFilter};
use crate::one_pass_filters::source_word_spans;

use super::written_amounts::{Amount, amount_before, halved_amount, is_vulgar, joins_words, unit_before_half};

/// How many words one part of a length can take after its amount: `1.5
/// business days`, `1,5 días hábiles`.
const MAX_PART_WORDS: usize = 3;

fn is_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(lower)
}

/// A word between a relation and its day: `después de hoy`, `after the
/// 2026-07-01`, `después de la navidad`.
pub(super) fn is_relation_link(lower: &str) -> bool {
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
    let connected = (outer..=inner).all(|i| joins_words(&src[toks[i].end as usize..toks[i + 1].start as usize]));
    (connected && with_lowercase(word(outer), is_relation)).then_some(outer)
}

/// Whether `gap` holds only whitespace, commas and dashes, so no sentence
/// ends in it. One line break is part of a phrase, as in a grammar
/// mention; `phrase_before` and `joins_parts` refuse a paragraph break.
fn joins_phrase(gap: &str) -> bool {
    gap.chars().all(|c| c.is_whitespace() || c == ',' || turbo_unicode::props::dash(c))
}

/// A conjunction joins two parts of a length only if the words
/// on both sides belong to the same sentence and paragraph.
fn joins_parts(src: &str, toks: &[Span], k: usize) -> bool {
    if k == 0 || k + 1 >= toks.len() {
        return false;
    }
    (k - 1..=k).all(|i| {
        let gap = &src[toks[i].end as usize..toks[i + 1].start as usize];
        // In “and ½ years” the amount sits in the gap before the unit.
        let lead = if i == k { gap.trim_end().strip_suffix(is_vulgar).unwrap_or(gap) } else { gap };
        joins_phrase(lead) && !paragraph_break_in(gap)
    })
}

#[test]
fn conjunction_before_a_fraction_symbol() {
    // A fraction symbol has no word span of its own. One line break joins
    // as a space does, and a paragraph break on either side does not.
    for (gap, joins) in [
        (" ½ ", true),
        (" ⅓ ", true),
        (" ¼ ", true),
        ("\n½ ", true),
        (" ½\n", true),
        (". ½ ", false),
        ("\n\n½ ", false),
        (" ½\n\n", false),
        (" ½! ", false),
    ] {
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

/// The last word of a day-or-longer length in English, Spanish or
/// Dutch. A clock unit is not one: it never reads as a date.
#[rustfmt::skip]
pub(super) fn is_day_unit(lower: &str) -> bool {
    matches!(
        lower,
        "day" | "days" | "week" | "weeks" | "wk" | "wks" | "fortnight" | "fortnights" | "weekend" | "weekends"
            | "weekday" | "weekdays" | "month" | "months" | "year" | "years" | "yr" | "yrs"
            | "día" | "días" | "dia" | "dias" | "semana" | "semanas" | "quincena" | "quincenas" | "finde" | "findes"
            | "mes" | "meses" | "año" | "años" | "hábil" | "hábiles" | "habil" | "habiles"
            | "dag" | "dagen" | "werkdag" | "werkdagen" | "weken" | "maand" | "maanden" | "jaar" | "jaren"
    )
}

/// A unit the grammar stores as two weeks. A whole number of its halves
/// is whole weeks, which move a day as `3 weeks` does: `1.5 fortnights
/// after today`, `1 quincena y media después de hoy`.
fn is_two_week_unit(lower: &str) -> bool {
    matches!(lower, "fortnight" | "fortnights" | "quincena" | "quincenas")
}

/// A word of one part of a length after its amount: `1.5 business
/// days`, `1,5 días hábiles`.
fn is_part_word(lower: &str) -> bool {
    is_unit(lower) || matches!(lower, "business" | "working")
}

/// A word joining two parts of one length: `1 month and 1.5 days`, `1
/// mes y 1,5 días`, `1 maand en 1,5 dag`.
pub(super) fn is_joining_word(lower: &str) -> bool {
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
    ago || (t.value_text == "PRESENT_REF" || is_plain_day(t))
        && (with_lowercase(last, |w| is_relation(w) || is_relation_link(w)) || with_lowercase(first, is_relation))
}

/// A whole day can be moved again, including a day described by a
/// relative phrase such as `2 days ago` or `the day after tomorrow`.
fn is_plain_day(t: &TemporalFilter) -> bool {
    t.grain == TimeGrain::Day
        && t.modifier.portion == Portion::Whole
        && matches!(t.kind, TimeKind::Date | TimeKind::DateRange)
}

/// The filter's own words name a unit of time, as `2 days ago` does.
fn names_a_unit(filter: &QueryFilter) -> bool {
    filter.surface.split(|c: char| !c.is_alphabetic()).any(|w| with_lowercase(w, is_unit))
}

/// The start of a fractional length in the same paragraph as the anchor
/// (one line break is part of the phrase, as in a grammar mention),
/// including a comparison if the grammar can use it for this relation.
fn phrase_before(src: &str, toks: &[Span], start: u32, present: bool) -> Option<u32> {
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
    // A sentence break separates two filters. A comma or dash still
    // joins the length to the relation.
    if !joins_phrase(&src[toks[relation.checked_sub(1)?].end as usize..toks[relation].start as usize]) {
        return None;
    }
    let ago_before = relation < at && is(relation, |w| w == "ago");
    if ago_before || !is(relation, is_relation) {
        return None;
    }
    let last = relation.checked_sub(1)?;
    let unit = unit_before_half(src, toks, last).unwrap_or(last);
    // A sentence can end before the relation or between the relation
    // and its day: `We liggen 1,5 week voor. Morgen beginnen we.`
    let links = toks.get(last..=at)?;
    if !is(unit, is_unit)
        || !links.windows(2).all(|pair| joins_phrase(&src[pair[0].end as usize..pair[1].start as usize]))
    {
        return None;
    }
    // Clock units move the reference instant, but read separately from
    // a day in phrases like `2.5 hours after today`.
    let clock = present || is(relation, |w| w == "ago");
    let length = fractional_length_before(src, toks, unit, unit != last, clock)?;
    // A comparison no rule reads with a move from a day goes with the
    // refused move: `less than half a day before 2 days ago` is free text,
    // as `less than half a day before today` is, not a comparison over
    // `half a day` with `2 days ago` left over. From `now` the comparison
    // still reads alone (`less than 1.5 hours before now`). No paragraph
    // break sits inside the phrase. A comparison in the paragraph before
    // is no part of it, but the length on its own may still be refused.
    let in_paragraph = |first: &u32| !paragraph_break_in(&src[*first as usize..start as usize]);
    let cue = || (!clock).then(|| cue_before(src, toks, length.first)).flatten().filter(in_paragraph);
    let bare = || ((clock || is(unit, is_day_unit)) && is(relation, has_bare_rule)).then_some(length.start);
    comparison_before(src, toks, length.first, relation)
        .filter(in_paragraph)
        .or_else(|| bare().filter(in_paragraph).map(|first| cue().unwrap_or(first)))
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

/// Where a comparison cue ends right before the length at `length` starts:
/// `less than`, `no less than`, `al menos`, `niet minder dan`, and the
/// Spanish links `menos de` and `no más de`, which the shared table reads
/// only with `no menos de`.
fn cue_before(src: &str, toks: &[Span], length: usize) -> Option<u32> {
    let words: Vec<String> = (length.saturating_sub(3)..length).map(|k| src[toks[k].range()].to_lowercase()).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let taken = match words.as_slice() {
        [.., "niet", "minder" | "meer" | "langer", "dan"] | [.., "no", "menos" | "mas" | "más", "de"] => 3,
        [.., "minder" | "meer" | "langer", "dan"] | [.., "menos" | "mas" | "más", "de"] => 2,
        _ => turbo_grammar::time::comparison_cue(&words)?.0,
    };
    Some(toks[length - taken].start)
}

/// The first amount of a length with at least one fractional part.
/// Walk back through parts joined by `and`, `y` or `en` (`1 month and
/// 1.5 days`). A length without a joining word is a separate mention
/// (`2 days 1.5 months after today`). Halves of a unit of two weeks are
/// whole weeks and no fraction (`1.5 fortnights`).
fn fractional_length_before(
    src: &str,
    toks: &[Span],
    mut unit: usize,
    mut halved: bool,
    clock: bool,
) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    // Ignore a joining word separated from either part by a sentence
    // or paragraph break. The nearest amount still belongs to the move.
    let word = |k: usize| {
        let text = word(k);
        if with_lowercase(text, is_joining_word) && !joins_parts(src, toks, k) { "" } else { text }
    };
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    // The words of one part sit in one sentence: in `version 1.5. Months
    // after today` the amount ends a sentence, so it is no length of the
    // unit after it.
    let inline_after = |k: usize| {
        src[toks[k].end as usize..toks[k + 1].start as usize]
            .chars()
            .all(|c| c.is_whitespace() || turbo_unicode::props::dash(c))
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
        let whole_weeks = amount.halves && is(unit, is_two_week_unit);
        fraction |= amount.fraction && !whole_weeks && (clock || is(unit, is_day_unit));
        let first = amount.first;
        if first < 2 || !is(first - 1, is_joining_word) {
            return fraction.then_some(amount);
        }
        // An earlier part can also end in a half: “2 días y medio y 1,5 meses”.
        let last = first - 2;
        unit = unit_before_half(src, toks, last).unwrap_or(last);
        if !is(unit, is_unit) {
            return fraction.then_some(amount);
        }
        halved = unit != last;
    }
}

/// A length can be followed by its relation or by another part: `1,5 week
/// na vandaag`, `2 días y 1,5 meses después de hoy`. `phrase_before` then
/// refuses a paragraph break between them.
fn may_precede_relation(src: &str, filter: &QueryFilter) -> bool {
    let slash_date = match &filter.kind {
        FilterKind::Temporal(t) if t.kind == TimeKind::Duration => false,
        FilterKind::Quantity(_) => false,
        // The date reader can take just the amount in “1/2 meses después de hoy”.
        FilterKind::Temporal(t) if filter.surface.contains('/') && is_plain_day(t) && !names_a_unit(filter) => true,
        _ => return false,
    };
    let after = src[filter.span.end as usize..]
        .trim_start_matches(|c: char| c.is_whitespace() || c == ',' || turbo_unicode::props::dash(c));
    let word = after.split(|c: char| !c.is_alphabetic()).next().unwrap_or_default();
    with_lowercase(word, |w| if slash_date { is_part_word(w) } else { has_bare_rule(w) || is_joining_word(w) })
}

/// Where the day starts that the length `filter` moves through the
/// relation after it, when a time grammar has a word for that day
/// and no filter reads it, with no paragraph break: `vandaag` in `1,5 week na
/// vandaag`, which a profile without the Dutch grammar does not read and
/// the Dutch grammar refuses as a whole.
fn unread_day_after(src: &str, toks: &[Span], filters: &[QueryFilter], filter: &QueryFilter) -> Option<u32> {
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], f);
    let mut relation = toks.partition_point(|t| t.start < filter.span.end);
    // Only the first part or a slash date may have a filter. Look
    // ahead by one amount (at most “one and a half”) and its unit.
    // phrase_before checks the whole length and every conjunction.
    if relation < toks.len() && !is(relation, is_relation) {
        const MAX_AMOUNT_WORDS: usize = 4;
        relation =
            (relation + 1..toks.len()).take(MAX_AMOUNT_WORDS + MAX_PART_WORDS + 1).find(|&k| is(k, is_relation))?;
    }
    let mut day = relation + 1;
    while day < toks.len() && day <= relation + 2 && is(day, is_relation_link) {
        day += 1;
    }
    let word = *toks.get(day)?;
    if filters.iter().any(|f| f.span.overlaps(word)) {
        return None;
    }
    let next = toks
        .get(day + 1)
        .filter(|t| joins_words(&src[word.end as usize..t.start as usize]))
        .map_or("", |t| &src[t.range()]);
    with_lowercase(&src[word.range()], |first| with_lowercase(next, |second| names_day(first, second)))
        .then_some(word.start)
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

/// Drops the time and quantity filters of a phrase that moves a day by a length
/// the grammar refuses: the day's own filter, and any filter the length
/// or the comparison read alone. A length that moves a day no filter
/// reads (`1,5 week na vandaag`) is refused the same way when the length
/// is one the grammar refuses to move a day by. A unit of a fractional length
/// read alone as a date is dropped too. Returns the refused spans so the
/// caller can drop other filters that read the same phrase back.
pub(super) fn drop_refused_shifts(
    doc: &Document,
    filters: &mut Vec<QueryFilter>,
    quantities: &mut Vec<QueryFilter>,
) -> Vec<Span> {
    let src = doc.source();
    let lone_unit = |f: &QueryFilter| with_lowercase(&f.surface, is_day_unit);
    let may_move = |f: &QueryFilter| may_follow_relation(src, f) || may_precede_relation(src, f);
    if !filters.iter().chain(quantities.iter()).any(may_move) && !filters.iter().any(lone_unit) {
        return Vec::new();
    }
    let toks = source_word_spans(doc);
    filters.retain(|f| !is_unit_of_fraction(src, &toks, f));
    let mut refused: Vec<Span> = filters
        .iter()
        .filter(|f| may_follow_relation(src, f))
        .filter_map(|f| {
            let present = matches!(&f.kind, FilterKind::Temporal(t) if t.value_text == "PRESENT_REF");
            let first = phrase_before(src, &toks, f.span.start, present)?;
            (first < f.span.start).then(|| Span::new(first, f.span.end))
        })
        .collect();
    // A moved-day filter can read only the last part of a joined
    // fractional length: `1 week na vandaag` in `1,5 dagen en 1 week
    // na vandaag`, with the first part left as its own duration. The
    // grammar did not read the joined length, so refuse the whole
    // phrase from its first part to the day.
    refused.extend(filters.iter().filter_map(|f| {
        let FilterKind::Temporal(t) = &f.kind else { return None };
        if !is_plain_day(t) {
            return None;
        }
        let is = |k: usize, g: fn(&str) -> bool| with_lowercase(&src[toks[k].range()], g);
        let first_tok = toks.partition_point(|tok| tok.end <= f.span.start);
        // The filter is the tail part: a joining word stands before it.
        if first_tok == 0 || !is(first_tok - 1, is_joining_word) || !joins_parts(src, &toks, first_tok - 1) {
            return None;
        }
        let last_tok = toks.partition_point(|tok| tok.start < f.span.end);
        let relation = (first_tok + 1..last_tok)
            .find(|&k| is(k, is_relation) && (is(k - 1, is_unit) || unit_before_half(src, &toks, k - 1).is_some()))?;
        let mut day = relation + 1;
        while day < last_tok && day <= relation + 2 && is(day, is_relation_link) {
            day += 1;
        }
        let first = phrase_before(src, &toks, toks.get(day)?.start, false)?;
        (first < f.span.start).then(|| Span::new(first, f.span.end))
    }));
    // Only unread days can strand a length as a quantity. A filter on
    // `ago` alone can also follow an independent, very large quantity.
    let unread = refused.len();
    refused.extend(filters.iter().chain(quantities.iter()).filter(|f| may_precede_relation(src, f)).filter_map(|f| {
        let day = unread_day_after(src, &toks, filters, f)?;
        let first = phrase_before(src, &toks, day, false)?;
        (first <= f.span.start).then(|| Span::new(first, day))
    }));
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
    quantities.retain(|f| !refused[unread..].iter().any(|phrase| phrase.contains(f.span)));
    refused
}
