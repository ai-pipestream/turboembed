//! A counted move by a length the grammar refuses: `1.5 to 3 months from
//! today`, `between 1.5 and 3 years before today`, `de 1,5 a 3 meses
//! después de hoy`, `hace de 1,5 a 3 meses`, `1,5 tot 3 maanden geleden`.
//! The grammar reads a counted move as one window only when both counts
//! have an exact length (`Duration::exact`): a fraction of a month, a
//! year, a weekend or a working day has none, and neither has a fraction
//! of a day or a week that comes to no whole second. Without the window,
//! the upper count still reads as a single move (`3 months from today`)
//! and leaves the lower count in free text. So the whole phrase is
//! refused, as a single move by such a length is (`1.5 months after
//! today`): every filter that touches it is dropped and it stays free
//! text.

use turbo_analysis::{Document, Span};

use super::refused_shifts::{has_fraction, is_ago, is_amount, is_plain_day, is_relation, is_relation_link};
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};
use crate::refused_comparison::is_length_word;
use crate::one_pass_filters::source_word_spans;

/// How many words a length can take after its upper count: `3 working
/// days`, `3 días hábiles`.
const MAX_LENGTH_WORDS: usize = 4;

/// A word of a length after its upper count: a word of a length that
/// moves a day ([`is_length_word`]), a unit whose fraction has no exact
/// length (`3 trimestres`), or a day unit whose fraction is exact when
/// whole seconds (`3 nights`). A clock length is always exact, so the
/// refusal never takes one.
fn is_count_length_word(lower: &str) -> bool {
    is_length_word(lower) || is_inexact_unit(lower) || day_unit_seconds(lower).is_some()
}

/// The word between two counts: `1.5 to 3`, `1,5 a 3`, `1,5 tot 3`,
/// `1.5 until 3`.
fn is_connector(lower: &str) -> bool {
    matches!(lower, "to" | "through" | "thru" | "until" | "till" | "til" | "~" | "a" | "al" | "hasta" | "tot")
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
            | "business" | "working" | "quarter" | "quarters"
            | "mes" | "meses" | "año" | "años" | "finde" | "findes" | "trimestre" | "trimestres" | "semestre"
            | "semestres" | "hábil" | "hábiles" | "habil" | "habiles" | "laborable" | "laborables" | "laboral"
            | "laborales"
            | "maand" | "maanden" | "jaar" | "jaren" | "werkdag" | "werkdagen" | "kwartaal" | "kwartalen"
            | "weekenden" | "weekdag" | "weekdagen" | "jr" | "mnd"
    )
}

/// The seconds in one day unit, whose fraction is exact when it comes to
/// whole seconds.
fn day_unit_seconds(lower: &str) -> Option<u128> {
    match lower {
        "day" | "days" | "día" | "días" | "dia" | "dias" | "dag" | "dagen" => Some(86_400),
        "week" | "weeks" | "wk" | "wks" | "semana" | "semanas" | "weken" => Some(7 * 86_400),
        "night" | "nights" | "nacht" | "nachten" => Some(86_400),
        "fortnight" | "fortnights" | "quincena" | "quincenas" => Some(14 * 86_400),
        _ => None,
    }
}

/// The digits after the decimal mark: the last separator when both are
/// present (`1,234.5`), else the single one.
fn fraction_part(amount: &str) -> Option<&str> {
    let mark = match (amount.rfind('.'), amount.rfind(',')) {
        (Some(dot), Some(comma)) => dot.max(comma),
        (Some(dot), None) => dot,
        (None, Some(comma)) => comma,
        (None, None) => return None,
    };
    Some(&amount[mark + 1..])
}

/// Whether a written fraction of a day unit comes to no whole second:
/// `0.001 days` is 86.4 seconds. A fraction with more digits than the
/// arithmetic holds is no whole second either.
fn splits_a_second(amount: &str, seconds: u128) -> bool {
    let Some(fraction) = fraction_part(amount) else { return false };
    let Ok(digits) = u32::try_from(fraction.len()) else { return true };
    let (Some(scale), Ok(value)) = (10u128.checked_pow(digits), fraction.parse::<u128>()) else { return true };
    value.checked_mul(seconds).is_none_or(|v| v % scale != 0)
}

/// Whether a written amount has a fraction other than zero: `1.5`, not
/// `1.0`, which is a whole count.
fn is_fractional(amount: &str) -> bool {
    has_fraction(amount) && fraction_part(amount).is_some_and(|f| f.bytes().any(|b| b != b'0'))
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
    let gap = src[toks[upper - 1].end as usize..toks[upper].start as usize].trim();
    let hyphen = matches!(gap, "-" | "\u{2013}" | "~");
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
/// de hoy`), the end of `ago` or `geleden`, or the end of the length after
/// `hace`.
fn move_end(src: &str, toks: &[Span], first: usize, upper: usize) -> Option<(usize, u32)> {
    let is = |k: usize, f: fn(&str) -> bool| toks.get(k).is_some_and(|t| with_lowercase(&src[t.range()], f));
    let length = (upper + 1..toks.len()).take(MAX_LENGTH_WORDS).take_while(|&k| is(k, is_count_length_word));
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
    if is(at, is_ago) {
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
    // After `hace` or before `ago` the move has no day; otherwise a time
    // filter must read the words from the relation on, so `1.5 to 3 months
    // from boston` moves no day and keeps its place.
    let moves_a_day = |unit: usize, end: u32| {
        let relation = toks.get(unit + 1).map_or(end, |t| t.start.min(end));
        let ago = toks.get(unit + 1).is_some_and(|t| with_lowercase(&src[t.range()], is_ago));
        if relation == end || ago {
            return true;
        }
        // The anchor is the token ending at `end`: it moves the day only
        // when a plain whole day covers it. A `now` anchor still moves
        // it, since the move is relative to the anchor date.
        let anchor = toks.iter().rposition(|t| t.end == end).and_then(|i| toks.get(i).map(|t| (i, t)));
        let Some((at, anchor)) = anchor else { return false };
        if with_lowercase(&src[anchor.range()], |w| w == "now") {
            return true;
        }
        // An anchor opening an `until`/`till` range keeps its bound:
        // `1.5 to 3 months from today until next week` is a window, not
        // a moved day.
        let opens_range =
            toks.get(at + 1).is_some_and(|t| with_lowercase(&src[t.range()], |w| matches!(w, "until" | "till")));
        if opens_range {
            return false;
        }
        filters.iter().any(|f| {
            let FilterKind::Temporal(t) = &f.kind else { return false };
            is_plain_day(t) && f.span.start <= anchor.start && anchor.end <= f.span.end
        })
    };
    let refused: Vec<Span> = (0..toks.len())
        .filter_map(|upper| {
            let (first, counts) = pair_at(src, &toks, upper)?;
            let (unit, end) = move_end(src, &toks, first, upper)?;
            let phrase = Span::new(toks[first].start, end);
            (inexact(src, &toks, counts, upper, unit)
                && moves_a_day(unit, end)
                && !src[phrase.range()].contains(line_break))
            .then_some(phrase)
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|p| p.start < f.span.end && f.span.start < p.end));
}
