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
//! a day moved by its own length reads apart from it.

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
    // A comparison no rule reads with a move from a day goes with the
    // refused move: `less than half a day before 2 days ago` is free text,
    // as `less than half a day before today` is, not a comparison over
    // `half a day` with `2 days ago` left over. From `now` the comparison
    // still reads alone (`less than 1.5 hours before now`).
    let bare = || {
        let cue = (!clock).then(|| cue_before(src, toks, length.first)).flatten();
        cue.unwrap_or(length.start)
    };
    let first = comparison_before(src, toks, length.first, relation)
        .or_else(|| ((clock || is(unit, is_day_unit)) && is(relation, has_bare_rule)).then(bare))?;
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
            let first = phrase_before(src, &toks, f)?;
            (first < f.span.start).then(|| Span::new(first, f.span.end))
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|phrase| phrase.contains(f.span)));
}
