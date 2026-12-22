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
use turbo_analysis_layers::{TimeKind, Times, Tokens};
use turbo_grammar::engine::paragraph_break_in;
use turbo_grammar::lang::{counted_time_unit, names_day};
use turbo_grammar::time::Unit;
use turbo_grammar::{Grammar, SPANISH_TIMES};

use super::refused_shifts::{
    is_ago, is_part_word, is_plain_day, is_plain_weekend, is_relation, is_relation_link, joins_phrase, unread_day,
    weekend_anchor,
};
use super::written_amounts::{Amount, amount_ending_at, is_number_word, is_whole, joins_words};
use crate::lang_model::{compose_es_accents, is_despues, with_lowercase};
use crate::model::{FilterKind, QueryFilter};
use crate::one_pass_filters::source_word_spans;
use crate::refused_comparison::{has_fraction, inexact_fraction};

/// How many words a length can take after its upper count: `3 working
/// days`, `3 días hábiles`.
const MAX_LENGTH_WORDS: usize = 4;

/// The word between two counts: `1.5 to 3`, `1,5 a 3`, `1,5 tot 3`,
/// `1.5 until 3`.
pub(super) fn is_connector(lower: &str) -> bool {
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

/// A decimal mark may also open a count: `.5 to 3 months`.
fn has_count_fraction(src: &str) -> bool {
    has_fraction(src) || src.as_bytes().windows(2).any(|w| matches!(w[0], b'.' | b',') && w[1].is_ascii_digit())
}

/// In a pair the connector distinguishes a bare half from a clock
/// reading. A quarter with an article also counts a fraction of the
/// shared unit, as in `a quarter to three months`.
fn count_at(src: &str, toks: &[Span], unit: usize, end: usize) -> Option<Amount> {
    let word = |k: usize| &src[toks[k].range()];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    if let Some(mut amount) = amount_ending_at(src, toks, unit, end) {
        // The tokenizer splits `twenty-one`. Its hyphen belongs to the
        // cardinal, unlike the one in `two-three months`.
        let i = amount.first;
        if i > 0
            && i < unit
            && &src[toks[i - 1].end as usize..toks[i].start as usize] == "-"
            && is(i, |w| matches!(w, "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"))
            && is(i - 1, |w| {
                matches!(w, "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy" | "eighty" | "ninety")
            })
        {
            amount.first -= 1;
            amount.start = toks[i - 1].start;
        }
        return Some(amount);
    }
    let prev = |k: usize| k.checked_sub(1).filter(|&j| joins_words(&src[toks[j].end as usize..toks[k].start as usize]));
    let p = unit.checked_sub(1)?;
    if !joins_words(&src[toks[p].end as usize..end]) {
        return None;
    }
    let halves = is(p, |w| w == "half");
    let mut first = if halves {
        p
    } else if is(p, |w| matches!(w, "quarter" | "cuarto" | "kwart")) {
        prev(p).filter(|&i| is(i, |w| matches!(w, "a" | "un" | "een")))?
    } else {
        return None;
    };
    if let Some(link) = prev(first).filter(|&i| is(i, |w| matches!(w, "and" | "y" | "en")))
        && let Some(n) = prev(link).filter(|&i| is_whole(word(i)) || is(i, is_number_word))
    {
        first = n;
    }
    Some(Amount { first, start: toks[first].start, fraction: true, halves })
}

/// The connector usually identifies the grammar. For counts joined by
/// a dash, use the opener (`hace`) or the relation (`geleden`) instead.
fn phrase_language(w: &str) -> Option<&'static str> {
    match w {
        "tot" | "t" | "en" | "van" | "tussen" | "vanaf" | "na" | "voor" | "geleden" | "gerekend" => Some("nl"),
        "a" | "al" | "hasta" | "y" | "hace" | "de" | "desde" | "entre" | "antes" => Some("es"),
        _ if is_despues(w) => Some("es"),
        _ => None,
    }
}

struct CountPair {
    first: usize,
    start: u32,
    upper_inexact: bool,
    lower: Span,
    base: Unit,
}

/// Find the two amounts by reading back from their shared unit. The
/// lower count ends at a word connector or a dash in the token gap.
fn pair_before(src: &str, toks: &[Span], unit: usize, last_unit: usize) -> Option<CountPair> {
    let word = |k: usize| &src[toks[k].range()];
    let is = |k: usize, f: fn(&str) -> bool| with_lowercase(word(k), f);
    let mut upper = count_at(src, toks, unit, toks[unit].start as usize)?;
    // The English article in the shared cardinal table also spells
    // the Spanish connector: `de 1,5 a tres meses`.
    if !upper.fraction
        && upper.first + 1 < unit
        && let Some(link) = (upper.first..unit - 1).rev().find(|&k| is(k, |w| w == "a"))
    {
        upper.first = link + 1;
        upper.start = toks[upper.first].start;
    }
    let u = upper.first;
    let before = u.checked_sub(1).map_or(0, |p| toks[p].end as usize);
    let gap = &src[before..upper.start as usize];
    let (connector, end, between) = if let Some(left) = gap.trim_end().strip_suffix(['-', '\u{2013}', '~']) {
        (u, before + left.len(), false)
    } else {
        let last = u.checked_sub(1)?;
        let between = is(last, |w| matches!(w, "and" | "y" | "en"));
        let connector = if u >= 3 && is(u - 3, |w| w == "tot") && is(u - 2, |w| w == "en") && is(last, |w| w == "met") {
            u - 3
        } else if u >= 2
            && is(u - 2, |w| w == "t")
            && is(last, |w| w == "m")
            && src[toks[u - 2].end as usize..toks[last].start as usize].trim() == "/"
        {
            u - 2
        } else if between || is(last, is_connector) {
            last
        } else {
            return None;
        };
        if !joins_words(gap)
            || (connector..last).any(|k| {
                let gap = &src[toks[k].end as usize..toks[k + 1].start as usize];
                !joins_words(gap) && gap.trim() != "/"
            })
        {
            return None;
        }
        (connector, toks[connector].start as usize, between)
    };
    let mut lower = count_at(src, toks, connector, end)?;
    // In `2026-07-01 1/2 months ago` the last dash belongs to the
    // date. If a real pair follows it (`01 1/2 to 3 months ago`), read
    // the lower count again without the date or clock's last digits.
    if src[..lower.start as usize]
        .strip_suffix(['-', '/', ':'])
        .is_some_and(|s| s.ends_with(|c: char| c.is_ascii_digit()))
    {
        let after = toks[lower.first].end as usize;
        if after >= end || !src[after..end].starts_with(char::is_whitespace) {
            return None;
        }
        let skip = lower.first + 1;
        lower = count_at(src, &toks[skip..], connector - skip, end)?;
        lower.first += skip;
    }
    if !lower.fraction && !upper.fraction {
        return None;
    }
    let mut first = lower.first;
    if between {
        first = first.checked_sub(1).filter(|&k| is(k, is_between))?;
    } else if first > 0 && is(first - 1, is_opener) {
        first -= 1;
    }
    if first > 0 && is(first - 1, |w| w == "hace") {
        first -= 1;
    }
    let language = [
        (connector < u).then_some(connector),
        (first < lower.first).then_some(first),
        (last_unit + 1 < toks.len()).then_some(last_unit + 1),
    ]
    .into_iter()
    .flatten()
    .find_map(|i| with_lowercase(word(i), phrase_language));
    // Spanish builds bare `hábil` by rule, only after a numeral.
    // The adjective in `un hábil carpintero` names no duration.
    let (base, times, style) =
        if unit == last_unit && is(unit, |w| matches!(compose_es_accents(w).as_ref(), "hábil" | "habil")) {
            if !word(unit.checked_sub(1)?).ends_with(|c: char| c.is_ascii_digit()) {
                return None;
            }
            (Unit::BusinessDay, 1, SPANISH_TIMES.style())
        } else {
            (unit..=last_unit)
                .find_map(|i| with_lowercase(word(i), |w| counted_time_unit(&compose_es_accents(w), language)))?
        };
    let base = if unit == last_unit { base } else { Unit::BusinessDay };
    let inexact =
        |count: Amount, end| count.fraction && inexact_fraction(&src[count.start as usize..end], base, times, style);
    let upper_inexact = inexact(upper, toks[unit].start as usize);
    if !upper_inexact && !inexact(lower, end) {
        return None;
    }
    let start = if first < lower.first { toks[first].start } else { lower.start };
    let amount = src[lower.start as usize..end].trim_end();
    let lower = Span::new(lower.start, lower.start + amount.len() as u32);
    Some(CountPair { first, start, upper_inexact, lower, base })
}

/// The final word of the move is the anchor after its relation (`from today`, `después de hoy`,
/// `a partir de hoy`, `desde ahora`, `gerekend vanaf vandaag`), `ago` or
/// `geleden`, or the unit after `hace`.
fn move_end(src: &str, toks: &[Span], first: usize, unit: usize) -> Option<usize> {
    let is = |k: usize, f: fn(&str) -> bool| toks.get(k).is_some_and(|t| with_lowercase(&src[t.range()], f));
    if is(first, |w| w == "hace") {
        return Some(unit);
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
        return Some(at);
    }
    for _ in 0..2 {
        if is(at + 1, is_relation_link) {
            at += 1;
        }
    }
    (at + 1 < toks.len()).then_some(at + 1)
}

fn counted_part(w: &str) -> bool {
    is_part_word(w) || matches!(w, "century" | "centuries" | "siglo" | "siglos" | "eeuw" | "eeuwen")
}

/// A unit can have a qualifier on either side, as in `business days`
/// and `días hábiles`.
fn unit_end(src: &str, toks: &[Span], from: usize) -> Option<usize> {
    (from..toks.len())
        .take(MAX_LENGTH_WORDS)
        .take_while(|&k| with_lowercase(&src[toks[k].range()], counted_part))
        .last()
}

/// Continue through any joined lengths of the upper move, as in
/// `1.5 to 3 months and 2 days from today`. A conjunction followed by
/// anything other than an amount and its unit starts another phrase.
fn joined_unit(src: &str, toks: &[Span], unit: usize) -> Option<usize> {
    let link = toks.get(unit + 1)?;
    if !with_lowercase(&src[link.range()], |w| matches!(w, "and" | "y" | "en")) {
        return None;
    }
    let first = unit + 2;
    let next = (first..toks.len()).take(MAX_LENGTH_WORDS + 1).find(|&k| {
        with_lowercase(&src[toks[k].range()], counted_part)
            && count_at(src, toks, k, toks[k].start as usize).is_some_and(|a| a.first == first)
    })?;
    unit_end(src, toks, next)
}

struct RefusedMove {
    pair: CountPair,
    unit: usize,
    last: usize,
}

fn refused_move(src: &str, toks: &[Span], from: usize) -> Option<RefusedMove> {
    let mut unit = unit_end(src, toks, from)?;
    let pair = pair_before(src, toks, from, unit)?;
    while let Some(next) = joined_unit(src, toks, unit) {
        unit = next;
    }
    let last = move_end(src, toks, pair.first, unit)?;
    if paragraph_break_in(&src[pair.start as usize..toks[last].end as usize])
        || !(from..last).all(|k| joins_phrase(&src[toks[k].end as usize..toks[k + 1].start as usize]))
    {
        return None;
    }
    Some(RefusedMove { unit, last, pair })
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

/// The word after Spanish `a la` or `a las` may open a clock.
fn clock_candidate(src: &str, toks: &[Span], conn: usize) -> Option<u32> {
    let [at, article, clock, ..] = toks.get(conn..)? else { return None };
    (src[at.range()].eq_ignore_ascii_case("a")
        && with_lowercase(&src[article.range()], |w| matches!(w, "la" | "las"))
        && (conn..conn + 2).all(|i| joins_words(&src[toks[i].end as usize..toks[i + 1].start as usize])))
    .then_some(clock.start)
}

/// A range like `from today until next year` can be read as starting
/// three months late, or disappear if that puts the start past the end.
/// Split before the relation so both bounds resolve against the original
/// reference. The English cursor already supplies separate day bounds
/// when the grammar leaves them alone. Preserve those readings.
pub(crate) fn find_counted_ranges(text: &str, tokens: &Tokens, window: Span, find: impl Fn(&str) -> Times) -> Times {
    let src = &text[window.range()];
    if !has_count_fraction(src) {
        return find(src);
    }
    let (starts, ends) = tokens.spans.columns();
    let lo = starts.partition_point(|&s| s < window.start);
    let hi = ends.partition_point(|&e| e <= window.end);
    let toks: Vec<Span> = (lo..hi).map(|i| Span::new(starts[i], ends[i])).collect();
    let mut original = None;
    let mut cuts = Vec::new();
    for from in 0..toks.len() {
        let Some(RefusedMove { unit, last, pair }) = refused_move(text, &toks, from) else { continue };
        if last <= unit + 1 {
            continue;
        }
        let Some(conn) = connector_after(text, &toks, last).filter(|&i| i + 1 < toks.len()) else { continue };
        let date = calendar_start(text, &toks, &pair);
        // A later `a la` or `a las` can start a clock. Leave
        // independent phrases alone. If the move absorbed the
        // clock, split there to preserve it when the move is refused.
        if let Some(clock) = clock_candidate(text, &toks, conn) {
            let parsed = original.get_or_insert_with(|| find(src));
            let at = toks[conn].start - window.start;
            let pos = clock - window.start;
            let Some((ix, _)) = parsed.spans.iter().find(|(_, s)| s.start < at && pos < s.end) else { continue };
            if matches!(parsed.get(ix).kind, TimeKind::Time | TimeKind::DateTime | TimeKind::DateTimeRange) {
                if !matches!(date, Some(CalendarStart::Slash)) {
                    cuts.push(at);
                }
                continue;
            }
        }
        let cut = toks[unit + 1].start - window.start;
        // In `7/14 to 3 months after tomorrow until Friday` the
        // duration moves the start of a second range. Keep it when
        // the grammar reads the slash date and this range separately.
        if !pair.upper_inexact
            && matches!(date, Some(CalendarStart::Slash))
            && with_lowercase(&text[toks[unit + 1].range()], |w| w == "after" || w == "na" || is_despues(w))
        {
            let parsed = original.get_or_insert_with(|| find(src));
            let day = Span::new(pair.lower.start - window.start, pair.lower.end - window.start);
            if parsed.spans.iter().any(|(ix, s)| {
                s.contains(day)
                    && s.end == day.end
                    && matches!(parsed.get(ix).kind, TimeKind::Date | TimeKind::DateRange)
            }) && parsed.spans.iter().any(|(ix, s)| {
                s.start < cut && s.end > toks[conn].end - window.start && parsed.get(ix).kind == TimeKind::DateRange
            }) {
                continue;
            }
        }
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

/// An explicit cue on the same phrase can disambiguate `on 1/2`
/// or `dated 1/2`. A plain `from` can also introduce a counted move.
fn date_cue(src: &str, toks: &[Span], start: u32) -> bool {
    let mut end = start as usize;
    let mut preceding = toks[..toks.partition_point(|s| s.end <= start)].iter().rev();
    let mut previous = || {
        let span = preceding.next()?;
        let joins = joins_words(&src[span.end as usize..end]);
        end = span.start as usize;
        joins.then(|| &src[span.range()])
    };
    let Some(word) = previous() else { return false };
    if word.eq_ignore_ascii_case("of") {
        return previous().is_some_and(|w| w.eq_ignore_ascii_case("as"));
    }
    with_lowercase(word, |w| {
        matches!(w, "dated" | "on" | "since" | "fecha" | "fechado" | "fechada" | "op" | "sinds") || names_day(w, "")
    })
}

/// An unmarked slash with two possible months needs a complete
/// day range and a day unit. A later clock gives no date cue.
enum CalendarStart {
    Slash,
    RangeOnly,
    Number,
}

fn calendar_start(src: &str, toks: &[Span], pair: &CountPair) -> Option<CalendarStart> {
    let date = &src[pair.lower.range()];
    let Some((a, b)) = date.split_once('/') else {
        return date.bytes().all(|b| b.is_ascii_digit()).then_some(CalendarStart::Number);
    };
    let (x, y) = (a.parse::<u8>().ok()?, b.parse::<u8>().ok()?);
    let padded = |field: &str| field.len() == 2 && field.starts_with('0');
    match (x.min(y), x.max(y)) {
        (1..=12, 13..=31) => Some(CalendarStart::Slash),
        (1..=12, 1..=12) if padded(a) || padded(b) || date_cue(src, toks, pair.lower.start) => {
            Some(CalendarStart::Slash)
        }
        (1..=12, 1..=12) if !pair.upper_inexact && pair.base == Unit::Day => Some(CalendarStart::RangeOnly),
        _ => None,
    }
}

/// Comparisons can have just one bound (`before 01/02`). A full
/// calendar range can also start after its opener when the opener
/// and the range belong to different languages (`desde 01/02 to ...`).
fn calendar_reading(date: CalendarStart, lower: Span, end: u32, filters: &[QueryFilter]) -> Option<Span> {
    filters.iter().find_map(|f| {
        let FilterKind::Temporal(t) = &f.kind else { return None };
        t.start_epoch_seconds.or(t.end_epoch_seconds)?;
        let range = !matches!(date, CalendarStart::Number)
            && f.span.contains(Span::new(lower.start, end))
            && t.kind == TimeKind::DateRange
            && (t.start_epoch_seconds.is_some() && t.end_epoch_seconds.is_some() || f.span.start < lower.start);
        let day = !matches!(date, CalendarStart::RangeOnly)
            && (matches!(date, CalendarStart::Slash) || f.span.start < lower.start)
            && f.span.contains(lower)
            && f.span.end == lower.end
            && is_plain_day(t);
        (range || day).then_some(f.span)
    })
}

/// Drops every filter that touches a counted move by a length the grammar
/// refuses, so the phrase stays free text.
pub(super) fn drop_refused_counted_moves(doc: &Document, filters: &mut Vec<QueryFilter>, shifts: &[Span]) {
    let src = doc.source();
    if filters.is_empty() || !has_count_fraction(src) {
        return;
    }
    let toks = source_word_spans(doc);
    // After `hace` or before `ago` the move has no day. Otherwise the
    // grammar must recognize the anchor, so `1.5 to 3 months from boston`
    // moves no day and keeps its place.
    let refused_end = |from: usize, unit: usize, last: usize| -> Option<u32> {
        if last <= unit + 1 {
            return Some(toks[last].end);
        }
        let anchor = toks[last];
        // A clock on its own can anchor only clock units. A day can
        // still move by a mixed length and resolve to a date and time.
        let is_clock = |i: usize| {
            with_lowercase(&src[toks[i].range()], |w| counted_time_unit(w, None)).is_some_and(|(u, _, _)| u.is_clock())
        };
        let clock = is_clock(unit);
        let clock_only =
            clock && (from..unit).all(|i| !with_lowercase(&src[toks[i].range()], counted_part) || is_clock(i));
        let mut end = anchor.end;
        let anchored = with_lowercase(&src[anchor.range()], |w| matches!(w, "now" | "ahora" | "nu"))
            // A refused upper move can take its own day filter with it
            // (`3.5 months after July 15`). Use its original span before
            // checking for a day word that had no filter at all.
            || shifts.iter().any(|s| s.start <= toks[from].start && anchor.end <= s.end)
            || unread_day(src, &toks, filters, last).is_some()
            || filters.iter().any(|f| {
                let FilterKind::Temporal(t) = &f.kind else { return false };
                if is_plain_weekend(t)
                    && weekend_anchor(src, &toks, f.span.start) <= anchor.start
                    && anchor.end <= f.span.end
                {
                    end = f.span.end;
                    return true;
                }
                (is_plain_day(t)
                    || t.value_text == "PRESENT_REF"
                    || clock_only && matches!(t.kind, TimeKind::Time | TimeKind::TimeRange)
                    || clock && matches!(t.kind, TimeKind::DateTime | TimeKind::DateTimeRange))
                    && f.span.start <= anchor.start
                    && anchor.end <= f.span.end
            });
        if !anchored {
            return None;
        }
        let relation = toks[unit + 1].start;
        Some(if opens_range(src, &toks, filters, relation, last) { toks[unit].end } else { end })
    };
    let refused: Vec<Span> = (0..toks.len())
        .filter_map(|from| {
            let RefusedMove { unit, last, pair } = refused_move(src, &toks, from)?;
            let phrase = Span::new(pair.start, refused_end(from, unit, last)?);
            let date = calendar_start(src, &toks, &pair);
            if let Some(date) = date.and_then(|d| calendar_reading(d, pair.lower, phrase.end, filters)) {
                // When the relation opens another range, keep the date
                // and both bounds. A separate duration such as `3 months`
                // can also stand unless it is itself inexact.
                return (pair.upper_inexact
                    && last > unit + 1
                    && phrase.end == toks[unit].end
                    && date.end < phrase.end)
                    .then(|| Span::new(date.end, phrase.end));
            }
            Some(phrase)
        })
        .collect();
    filters.retain(|f| !refused.iter().any(|p| p.overlaps(f.span)));
}
