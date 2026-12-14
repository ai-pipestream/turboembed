//! A counted move by a length the grammar refuses: `1.5 to 3 months from
//! today`, `between 1.5 and 3 years before today`, `de 1,5 a 3 meses
//! después de hoy`, `hace de 1,5 a 3 meses`. The grammar reads a counted
//! move as one window only when both counts have an exact length
//! (`Duration::exact`): a fraction of a month, a year, a weekend or a
//! working day has none, and neither has a fraction of a day or a week
//! that comes to no whole second. Without the window, the upper count
//! still reads as a single move (`3 months from today`) and leaves the
//! lower count in free text. So the whole phrase is refused, as a single
//! move by such a length is (`1.5 months after today`): every filter that
//! touches it is dropped and it stays free text.

use turbo_analysis::{Document, Span};

use crate::lang_model::{is_despues, with_lowercase};
use crate::model::QueryFilter;
use crate::one_pass_filters::source_word_spans;

/// How many words a length can take after its upper count: `3 working
/// days`, `3 días hábiles`.
const MAX_LENGTH_WORDS: usize = 4;

/// A written amount: `3`, `1.5`, `0,001`.
fn is_amount(word: &str) -> bool {
    word.bytes().any(|b| b.is_ascii_digit()) && word.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
}

/// Whether the text holds a written fraction, a digit, a decimal mark
/// and a digit: `1.5`, `0,001`.
fn has_fraction(text: &str) -> bool {
    text.as_bytes().windows(3).any(|w| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',') && w[2].is_ascii_digit())
}

/// The word that moves the counted day: `from today`, `después de hoy`,
/// `na vandaag`, `ago`.
fn is_relation(lower: &str) -> bool {
    matches!(lower, "after" | "before" | "from" | "ago" | "antes" | "na" | "voor" | "vanaf") || is_despues(lower)
}

/// A word between a relation and its day: `después de hoy`, `after the
/// 2026-07-01`.
fn is_relation_link(lower: &str) -> bool {
    matches!(lower, "de" | "del" | "the" | "el" | "la" | "het")
}

/// A word of a length in days or longer: `3 working days`, `3 días
/// hábiles`. A clock length is always exact, so it is no part of one.
fn is_length_word(lower: &str) -> bool {
    is_inexact_unit(lower) || day_unit_seconds(lower).is_some()
}

/// The word between two counts: `1.5 to 3`, `1,5 a 3`, `1,5 tot 3`.
fn is_connector(lower: &str) -> bool {
    matches!(lower, "to" | "through" | "thru" | "a" | "al" | "hasta" | "tot")
}

/// The word that opens a counted pair joined by `and`, `y` or `en`.
fn is_between(lower: &str) -> bool {
    matches!(lower, "between" | "entre" | "tussen")
}

/// A word that opens a counted pair joined by a connector.
fn is_opener(lower: &str) -> bool {
    matches!(lower, "from" | "de" | "desde" | "van")
}

/// A unit whose fraction has no exact length: a month, a year, a weekend
/// or a working day.
#[rustfmt::skip]
fn is_inexact_unit(lower: &str) -> bool {
    matches!(
        lower,
        "month" | "months" | "year" | "years" | "yr" | "yrs" | "weekend" | "weekends" | "weekday" | "weekdays"
            | "business" | "working"
            | "mes" | "meses" | "año" | "años" | "finde" | "findes" | "trimestre" | "trimestres" | "semestre"
            | "semestres" | "hábil" | "hábiles" | "habil" | "habiles" | "laborable" | "laborables" | "laboral"
            | "laborales"
            | "maand" | "maanden" | "jaar" | "jaren" | "werkdag" | "werkdagen"
    )
}

/// The seconds in one day unit, whose fraction is exact when it comes to
/// whole seconds.
fn day_unit_seconds(lower: &str) -> Option<u128> {
    match lower {
        "day" | "days" | "día" | "días" | "dia" | "dias" | "dag" | "dagen" => Some(86_400),
        "week" | "weeks" | "wk" | "wks" | "semana" | "semanas" | "weken" => Some(7 * 86_400),
        _ => None,
    }
}

/// Whether a written fraction of a day unit comes to no whole second:
/// `0.001 days` is 86.4 seconds. A fraction with more digits than the
/// arithmetic holds is no whole second either.
fn splits_a_second(amount: &str, seconds: u128) -> bool {
    let Some((_, fraction)) = amount.split_once(['.', ',']) else { return false };
    let Ok(digits) = u32::try_from(fraction.len()) else { return true };
    let (Some(scale), Ok(value)) = (10u128.checked_pow(digits), fraction.parse::<u128>()) else { return true };
    value.checked_mul(seconds).is_none_or(|v| v % scale != 0)
}

/// Whether a written amount has a fraction other than zero: `1.5`, not
/// `1.0`, which is a whole count.
fn is_fractional(amount: &str) -> bool {
    has_fraction(amount) && amount.split_once(['.', ',']).is_some_and(|(_, f)| f.bytes().any(|b| b != b'0'))
}

/// Whether the counts, in the length from `upper` to `unit`, have no
/// exact length.
fn inexact(src: &str, toks: &[Span], counts: [&str; 2], upper: usize, unit: usize) -> bool {
    let word = |k: usize| &src[toks[k].range()];
    if !counts.iter().any(|c| is_fractional(c)) {
        return false;
    }
    if (upper + 1..=unit).any(|k| with_lowercase(word(k), is_inexact_unit)) {
        return true;
    }
    let Some(seconds) = with_lowercase(word(unit), day_unit_seconds) else { return false };
    counts.iter().any(|c| splits_a_second(c, seconds))
}

/// The counted pair whose upper count is token `upper`, with where it
/// starts: its opener (`from`, `between`, `de`, `entre`, `hace`) or its
/// lower count. The counts are joined by a word (`1.5 to 3`, `between
/// 1.5 and 3`) or by a hyphen, which is no token (`1.5-3`).
fn pair_at<'s>(src: &'s str, toks: &[Span], upper: usize) -> Option<(usize, [&'s str; 2])> {
    let word = |k: usize| &src[toks[k].range()];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    if !is_amount(word(upper)) || upper == 0 {
        return None;
    }
    let hyphen = src[toks[upper - 1].end as usize..toks[upper].start as usize].trim() == "-";
    let lower = if hyphen { upper - 1 } else { upper.checked_sub(2)? };
    if !is_amount(word(lower)) {
        return None;
    }
    let between = !hyphen && is(upper - 1, |w| matches!(w, "and" | "y" | "en"));
    if !hyphen && !between && !is(upper - 1, is_connector) {
        return None;
    }
    let mut first = lower;
    if between {
        first = first.checked_sub(1).filter(|&k| is(k, is_between))?;
    } else if first > 0 && is(first - 1, is_opener) {
        first -= 1;
    }
    if first > 0 && is(first - 1, |w| w == "hace") {
        first -= 1;
    }
    Some((first, [word(lower), word(upper)]))
}

/// Where the counted move whose upper count is at `upper` ends: the end of
/// the day after its relation (`from today`, `después de hoy`, `a partir
/// de hoy`), the end of `ago`, or the end of the length after `hace`.
fn move_end(src: &str, toks: &[Span], first: usize, upper: usize) -> Option<(usize, u32)> {
    let is = |k: usize, f: fn(&str) -> bool| toks.get(k).is_some_and(|t| with_lowercase(&src[t.range()], f));
    let length = (upper + 1..toks.len()).take(MAX_LENGTH_WORDS).take_while(|&k| is(k, is_length_word));
    let unit = length.last()?;
    if is(first, |w| w == "hace") {
        return Some((unit, toks[unit].end));
    }
    let mut at = unit + 1;
    if is(at, |w| w == "a") && is(at + 1, |w| w == "partir") {
        at += 1;
    } else if !is(at, is_relation) {
        return None;
    }
    if is(at, |w| w == "ago") {
        return Some((unit, toks[at].end));
    }
    for _ in 0..2 {
        if is(at + 1, is_relation_link) {
            at += 1;
        }
    }
    Some((unit, toks.get(at + 1)?.end))
}

/// Drops every filter that touches a counted move by a length the grammar
/// refuses, so the phrase stays free text.
pub(super) fn drop_refused_counted_moves(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if filters.is_empty() || !has_fraction(src) {
        return;
    }
    let toks = source_word_spans(doc);
    let line_break = |c: char| turbo_unicode::whitespace::is_line_break(c as u32);
    let refused: Vec<Span> = (0..toks.len())
        .filter_map(|upper| {
            let (first, counts) = pair_at(src, &toks, upper)?;
            let (unit, end) = move_end(src, &toks, first, upper)?;
            let phrase = Span::new(toks[first].start, end);
            (inexact(src, &toks, counts, upper, unit) && !src[phrase.range()].contains(line_break)).then_some(phrase)
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|p| p.start < f.span.end && f.span.start < p.end));
}
