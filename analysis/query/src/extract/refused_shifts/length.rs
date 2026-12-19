//! Unit words, gap checks, punctuated half tails, and backward fractional
//! length walking for [`super::drop_refused_shifts`].

use turbo_analysis::Span;
use turbo_grammar::engine::paragraph_break_in;

use crate::lang_model::with_lowercase;

use super::super::written_amounts::{Amount, amount_before, halved_amount, is_vulgar, unit_before_half};

/// How many words one part of a length can take after its amount: `1.5
/// business days`, `1,5 días hábiles`.
pub(super) const MAX_PART_WORDS: usize = 3;

/// Whether `gap` holds only whitespace, commas and dashes, so no sentence
/// ends in it. One line break is part of a phrase, as in a grammar
/// mention; `phrase_before` and `joins_parts` refuse a paragraph break.
pub(super) fn joins_phrase(gap: &str) -> bool {
    gap.chars().all(|c| c.is_whitespace() || c == ',' || turbo_unicode::props::dash(c))
}

/// Whether `gap` keeps two words of one phrase on one line: spaces, or
/// an inline comma or dash (`1 hour, and a half ago`).
fn inline_gap(gap: &str) -> bool {
    gap.chars().all(|c| crate::one_pass_filters::same_line_gap_char(c) || c == ',' || turbo_unicode::props::dash(c))
}

/// The unit before a half tail (`en (een) half`, `and (a) half`, `y
/// medio` or `y media`) that ends right before the word at `after`,
/// when an inline comma or dash stands before the joining word, so
/// [`unit_before_half`]'s spaced gaps do not hold: `hour` in `1 hour,
/// and a half ago`. The article agrees with the joining word, as in
/// `unit_before_half`, and the words stand on one line.
pub(super) fn tail_unit_before(src: &str, toks: &[Span], after: usize) -> Option<usize> {
    let word = |k: usize| toks.get(k).map(|t| &src[t.range()]);
    let is = |k: usize, f: fn(&str) -> bool| word(k).is_some_and(|w| with_lowercase(w, f));
    let gap =
        |k: usize| toks.get(k + 1).is_some_and(|next| inline_gap(&src[toks[k].end as usize..next.start as usize]));
    let half = after.checked_sub(1)?;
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
pub(crate) fn is_unit(lower: &str) -> bool {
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
pub(super) fn is_part_word(lower: &str) -> bool {
    is_unit(lower) || matches!(lower, "business" | "working")
}

/// A word joining two parts of one length: `1 month and 1.5 days`, `1
/// mes y 1,5 días`, `1 maand en 1,5 dag`.
pub(super) fn is_joining_word(lower: &str) -> bool {
    matches!(lower, "and" | "y" | "en")
}

/// The first amount of a length with at least one fractional part.
/// Walk back through parts joined by `and`, `y` or `en` (`1 month and
/// 1.5 days`). A length without a joining word is a separate mention
/// (`2 days 1.5 months after today`). Halves of a unit of two weeks are
/// whole weeks and no fraction (`1.5 fortnights`).
pub(super) fn fractional_length_before(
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
        unit = unit_before_half(src, toks, last).or_else(|| tail_unit_before(src, toks, last + 1)).unwrap_or(last);
        if !is(unit, is_unit) {
            return fraction.then_some(amount);
        }
        halved = unit != last;
    }
}
