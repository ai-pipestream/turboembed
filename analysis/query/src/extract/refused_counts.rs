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
use turbo_analysis_layers::{Times, Tokens};
use turbo_grammar::engine::paragraph_break_in;

use super::is_unit;
use super::refused_shifts::{is_ago, is_plain_day, is_relation, is_relation_link, joins_phrase};
use crate::lang_model::with_lowercase;
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::source_word_spans;

/// How many words a length can take after its upper count: `3 working
/// days`, `3 días hábiles`.
const MAX_LENGTH_WORDS: usize = 4;

/// A word of a length after its upper count: a time unit, a unit whose
/// fraction has no exact length (`3 trimestres`), or a day unit whose
/// fraction is exact when whole seconds (`3 nights`).
fn is_count_length_word(lower: &str) -> bool {
    is_unit(lower) || is_inexact_unit(lower) || day_unit_seconds(lower).is_some()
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
/// lower count. The counts are joined by a connector (`1.5 to 3`, `1,5
/// tot en met 3`, `1,5 t/m 3`, `between 1.5 and 3`) or by a hyphen,
/// which is no token (`1.5-3`).
fn pair_at<'s>(src: &'s str, toks: &[Span], upper: usize) -> Option<(usize, [&'s str; 2])> {
    let word = |k: usize| &src[toks[k].range()];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    if !is_amount(word(upper)) || upper == 0 {
        return None;
    }
    let gap = src[toks[upper - 1].end as usize..toks[upper].start as usize].trim();
    let (lower, between) = if matches!(gap, "-" | "\u{2013}" | "~") {
        (upper - 1, false)
    } else if upper >= 4
        && is(upper - 3, |w| w == "tot")
        && is(upper - 2, |w| w == "en")
        && is(upper - 1, |w| w == "met")
    {
        (upper - 4, false)
    } else if upper >= 3
        && is(upper - 2, |w| w == "t")
        && is(upper - 1, |w| w == "m")
        && src[toks[upper - 2].end as usize..toks[upper - 1].start as usize].trim() == "/"
    {
        (upper - 3, false)
    } else if upper >= 2 && is(upper - 1, |w| matches!(w, "and" | "y" | "en")) {
        (upper - 2, true)
    } else if upper >= 2 && is(upper - 1, is_connector) {
        (upper - 2, false)
    } else {
        return None;
    };
    if !is_amount(word(lower)) {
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

/// The unit and last token of the counted move whose upper count is at
/// `upper`: the anchor after its relation (`from today`, `después de hoy`,
/// `a partir de hoy`, `desde ahora`, `gerekend vanaf vandaag`), `ago` or
/// `geleden`, or the unit after `hace`.
fn move_end(src: &str, toks: &[Span], first: usize, upper: usize) -> Option<(usize, usize)> {
    let is = |k: usize, f: fn(&str) -> bool| toks.get(k).is_some_and(|t| with_lowercase(&src[t.range()], f));
    let length = (upper + 1..toks.len()).take(MAX_LENGTH_WORDS).take_while(|&k| is(k, is_count_length_word));
    let unit = length.last()?;
    if is(first, |w| w == "hace") {
        return Some((unit, unit));
    }
    let mut at = unit + 1;
    if (is(at, |w| w == "a") && is(at + 1, |w| w == "partir"))
        || (is(at, |w| w == "gerekend") && is(at + 1, |w| w == "vanaf"))
    {
        at += 1;
    } else if !is(at, |w| w == "desde" || is_relation(w)) {
        return None;
    }
    if is(at, is_ago) {
        return Some((unit, at));
    }
    for _ in 0..2 {
        if is(at + 1, is_relation_link) {
            at += 1;
        }
    }
    (at + 1 < toks.len()).then_some((unit, at + 1))
}

/// Whether adjacent tokens in `first..=last` sit in one sentence and one
/// paragraph, allowing `~` before `upper` and `/` inside `t/m`.
fn inline_phrase(src: &str, toks: &[Span], first: usize, upper: usize, last: usize) -> bool {
    !paragraph_break_in(&src[toks[first].start as usize..toks[last].end as usize])
        && (first..last).all(|k| {
            let gap = &src[toks[k].end as usize..toks[k + 1].start as usize];
            joins_phrase(gap)
                || (k + 1 == upper && gap.trim() == "~")
                || (k + 2 == upper && gap.trim() == "/" && src[toks[k].range()].eq_ignore_ascii_case("t"))
        })
}

/// The end token of a range connector right after token `k` in the same
/// sentence and paragraph.
fn connector_after(src: &str, toks: &[Span], k: usize) -> Option<usize> {
    let same_clause = |i: usize| {
        toks.get(i + 1).is_some_and(|next| {
            let gap = &src[toks[i].end as usize..next.start as usize];
            joins_phrase(gap) && !paragraph_break_in(gap)
        })
    };
    if !same_clause(k) {
        return None;
    }
    let is = |i: usize, f: fn(&str) -> bool| toks.get(i).is_some_and(|t| with_lowercase(&src[t.range()], f));
    if is(k + 1, |w| w == "tot")
        && same_clause(k + 1)
        && is(k + 2, |w| w == "en")
        && same_clause(k + 2)
        && is(k + 3, |w| w == "met")
    {
        return Some(k + 3);
    }
    if is(k + 1, |w| w == "t") && is(k + 2, |w| w == "m") {
        let slash = &src[toks[k + 1].end as usize..toks[k + 2].start as usize];
        if !paragraph_break_in(slash) && slash.chars().all(|c| c.is_whitespace() || c == '/') && slash.contains('/') {
            return Some(k + 2);
        }
    }
    is(k + 1, is_connector).then_some(k + 1)
}

/// Whether the anchor at `at` opens a temporal range (`from now until next
/// year`, `from today to 2026-08-01`) rather than moving a single day.
fn opens_range(src: &str, toks: &[Span], filters: &[QueryFilter], relation: u32, at: usize) -> bool {
    let has_bound_after = |conn: usize| {
        let mut bound = conn + 1;
        while bound < toks.len() && bound <= conn + 2 && with_lowercase(&src[toks[bound].range()], is_relation_link) {
            bound += 1;
        }
        let Some(target) = toks.get(bound) else { return false };
        let connected = (conn..bound).all(|i| {
            let gap = &src[toks[i].end as usize..toks[i + 1].start as usize];
            joins_phrase(gap) && !paragraph_break_in(gap)
        });
        connected
            && filters.iter().any(|f| {
                matches!(f.kind, FilterKind::Temporal(_))
                    && f.span.start >= relation
                    && f.span.end > toks[conn].end
                    && f.span.start <= target.start
            })
    };
    if connector_after(src, toks, at).is_some_and(has_bound_after) {
        return true;
    }
    let anchor = toks[at];
    filters.iter().any(|f| {
        matches!(f.kind, FilterKind::Temporal(_))
            && f.span.start >= relation
            && f.span.start <= anchor.start
            && anchor.end < f.span.end
            && (at + 1..toks.len())
                .take_while(|&k| toks[k].end <= f.span.end)
                .any(|k| connector_after(src, toks, k).is_some_and(has_bound_after))
    })
}

/// A range like `from today until next year` can be read as starting
/// three months late, or disappear if that puts the start past the end.
/// Split before the relation so both bounds resolve against the original
/// reference. The English cursor already supplies separate day bounds
/// when the grammar leaves them alone. Preserve those readings.
pub(crate) fn find_counted_ranges(text: &str, tokens: &Tokens, window: Span, find: impl Fn(&str) -> Times) -> Times {
    let src = &text[window.range()];
    if !has_fraction(src) {
        return find(src);
    }
    let (starts, ends) = tokens.spans.columns();
    let lo = starts.partition_point(|&s| s < window.start);
    let hi = ends.partition_point(|&e| e <= window.end);
    let toks: Vec<Span> = (lo..hi).map(|i| Span::new(starts[i], ends[i])).collect();
    let mut original = None;
    let mut cuts = Vec::new();
    for upper in 0..toks.len() {
        let Some((first, counts)) = pair_at(text, &toks, upper) else { continue };
        let Some((unit, last)) = move_end(text, &toks, first, upper) else { continue };
        if last <= unit + 1
            || !inexact(text, &toks, counts, upper, unit)
            || !inline_phrase(text, &toks, first, upper, last)
        {
            continue;
        }
        let Some(conn) = connector_after(text, &toks, last) else { continue };
        if conn + 1 >= toks.len() {
            continue;
        }
        let cut = toks[unit + 1].start - window.start;
        if with_lowercase(&text[toks[last].range()], |w| matches!(w, "today" | "tomorrow" | "yesterday")) {
            let parsed = original.get_or_insert_with(|| find(src));
            if !parsed.spans.iter().any(|(_, s)| s.start < cut && s.end > toks[conn].end - window.start) {
                continue;
            }
        }
        cuts.push(cut);
    }
    if cuts.is_empty() {
        return original.unwrap_or_else(|| find(src));
    }
    let mut out = Times::new(tokens.spans.view());
    let mut start = 0;
    for end in cuts.into_iter().chain([window.end - window.start]) {
        let times = find(&src[start as usize..end as usize]);
        for (ix, span) in times.spans.iter() {
            let mut m = times.get(ix);
            m.span = Span::new(span.start + start, span.end + start);
            out.push(m);
        }
        start = end;
    }
    out
}

/// Drops every filter that touches a counted move by a length the grammar
/// refuses, so the phrase stays free text.
pub(super) fn drop_refused_counted_moves(doc: &Document, filters: &mut Vec<QueryFilter>) {
    let src = doc.source();
    if filters.is_empty() || !has_fraction(src) {
        return;
    }
    let toks = source_word_spans(doc);
    // After `hace` or before `ago` the move has no day; otherwise a time
    // filter must read the words from the relation on, so `1.5 to 3 months
    // from boston` moves no day and keeps its place.
    let refused_end = |unit: usize, last: usize| -> Option<u32> {
        if last <= unit + 1 {
            return Some(toks[last].end);
        }
        let anchor = toks[last];
        let day_or_now = with_lowercase(&src[anchor.range()], |w| matches!(w, "now" | "ahora" | "nu"))
            || filters.iter().any(|f| {
                let FilterKind::Temporal(t) = &f.kind else { return false };
                (is_plain_day(t) || t.value_text == "PRESENT_REF")
                    && f.span.start <= anchor.start
                    && anchor.end <= f.span.end
            });
        if !day_or_now {
            return None;
        }
        let relation = toks[unit + 1].start;
        Some(if opens_range(src, &toks, filters, relation, last) { toks[unit].end } else { toks[last].end })
    };
    let refused: Vec<Span> = (0..toks.len())
        .filter_map(|upper| {
            let (first, counts) = pair_at(src, &toks, upper)?;
            let (unit, last) = move_end(src, &toks, first, upper)?;
            if !inexact(src, &toks, counts, upper, unit) || !inline_phrase(src, &toks, first, upper, last) {
                return None;
            }
            refused_end(unit, last).map(|end| Span::new(toks[first].start, end))
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|p| p.start < f.span.end && f.span.start < p.end));
}

/// A written amount: `3`, `1.5`, `0,001`.
pub(super) fn is_amount(word: &str) -> bool {
    word.bytes().any(|b| b.is_ascii_digit()) && word.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b',')
}

/// Whether the text holds a written fraction, a digit, a decimal mark
/// and a digit: `1.5`, `0,001`. A whole length moves a day exactly, so
/// only a fraction can be refused.
pub(super) fn has_fraction(text: &str) -> bool {
    text.as_bytes().windows(3).any(|w| w[0].is_ascii_digit() && matches!(w[1], b'.' | b',') && w[2].is_ascii_digit())
}
