//! Date-free clocks with an inline `Z` or numeric offset (`15:00-05:00`,
//! `T07:30-0500`, `15:00Z`): one time at the written clock, found beside
//! the calendar timestamps of the parent module. The `T` and the `Z` may
//! be written in lowercase.

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, Relation};

use super::super::spec::{DateSpec, Range, TimeValue};
use super::super::zone::{self, Zone};
use super::{Fraction, Literal, identifier, list_item};
use crate::engine::{Ctx, Dim, Output, Parser};

/// The two ASCII digits at `at` as a number.
fn two_digits(b: &[u8], at: usize) -> Option<u32> {
    let (hi, lo) = (*b.get(at)?, *b.get(at + 1)?);
    (hi.is_ascii_digit() && lo.is_ascii_digit()).then(|| u32::from(hi - b'0') * 10 + u32::from(lo - b'0'))
}

/// Whether the character at `at` glues the token into a larger word.
fn identifier_at(text: &str, at: usize) -> bool {
    text[at..].chars().next().is_some_and(identifier)
}

/// The end of the signed numeric field chain written at `at`: digits joined
/// by a colon or a decimal separator, so a malformed offset owns its whole
/// field. A comma that delimits a following date or clock ends the chain.
fn field_end(text: &str, mut at: usize) -> usize {
    let b = text.as_bytes();
    if matches!(b.get(at), Some(b'+' | b'-')) {
        at += 1;
    }
    loop {
        let start = at;
        while b.get(at).is_some_and(u8::is_ascii_digit) {
            at += 1;
        }
        if at == start {
            return at;
        }
        let separator = b.get(at).copied();
        if !matches!(separator, Some(b':' | b'.' | b',')) || !b.get(at + 1).is_some_and(u8::is_ascii_digit) {
            return at;
        }
        if separator == Some(b',') && list_item(&text[at + 1..]) {
            return at;
        }
        at += 1;
    }
}

/// Whether the bytes at `at` continue a written offset as a decimal
/// fraction rather than ending it or delimiting a following date or clock.
fn decimal_at(text: &str, at: usize) -> bool {
    let b = text.as_bytes();
    if !b.get(at + 1).is_some_and(u8::is_ascii_digit) {
        return false;
    }
    match b.get(at) {
        Some(b'.') => true,
        Some(b',') => !list_item(&text[at + 1..]),
        _ => false,
    }
}

/// The suffix of a date-free clock written at `clock_end`: its zone and the
/// token end, or a malformed numeric field that owns the token without
/// resolving it. `start` is the clock in seconds after midnight.
///
/// A `+` or `Z` suffix can only be an offset. A `-` also separates the two
/// clocks of a range, so it reads as an offset only for a `T` time or when
/// the range reading would have to move its written end by twelve hours:
/// the first clock is an unambiguous 24-hour time and the second, read as
/// a 12-hour clock, is lifted past it. A forward range (`07:30-09:30`), a
/// range whose end stays as written overnight (`23:00-01:00`) and an end
/// past the largest legal offset (`15:00-16:00`) stay ranges.
fn clock_suffix(
    text: &str,
    clock_end: usize,
    hour: u32,
    start: u32,
    t_prefixed: bool,
) -> Option<(Option<Zone>, usize)> {
    let b = text.as_bytes();
    match b.get(clock_end) {
        Some(b'Z' | b'z') => {
            let end = clock_end + 1;
            (!identifier_at(text, end)).then_some((Some(Zone::Fixed(0)), end))
        }
        Some(b'+' | b'-') if t_prefixed || b[clock_end] == b'+' => {
            let signed = &text[clock_end..];
            let parsed = zone::numeric(signed).filter(|_| signed.as_bytes().get(2).is_some_and(u8::is_ascii_digit));
            match parsed {
                Some((offset, n)) if !identifier_at(text, clock_end + n) && !decimal_at(text, clock_end + n) => {
                    Some((Some(Zone::Fixed(offset)), clock_end + n))
                }
                _ if b.get(clock_end + 1).is_some_and(u8::is_ascii_digit) => Some((None, field_end(text, clock_end))),
                _ => None,
            }
        }
        Some(b'-') => {
            if b.get(clock_end + 3) != Some(&b':') {
                return None;
            }
            let (end_hour, end_minute) = (two_digits(b, clock_end + 1)?, two_digits(b, clock_end + 4)?);
            let end = clock_end + 6;
            if b.get(end).is_some_and(|c| c.is_ascii_digit() || *c == b':') {
                return None;
            }
            // A field that is neither a legal offset minute count nor a
            // range end owns the token, as a malformed timestamp field does.
            if end_hour > 24 || end_minute > 59 || end_hour == 24 && end_minute != 0 || decimal_at(text, end) {
                return Some((None, field_end(text, clock_end)));
            }
            if identifier_at(text, end) {
                return None;
            }
            let offset = zone::numeric(&text[clock_end..]).filter(|&(_, n)| n == 6).map(|(o, _)| o)?;
            let end_clock = end_hour * 3600 + end_minute * 60;
            let shifted =
                hour >= 13 && (1..=12).contains(&end_hour) && end_clock <= start && end_clock + 43_200 > start;
            shifted.then_some((Some(Zone::Fixed(offset)), end))
        }
        _ => None,
    }
}

/// Finds date-free clocks with an inline suffix, outside the calendar
/// timestamps in `dated`. A clock the grammar composes with a written
/// calendar date before it is left to the grammar, as is any clock the
/// lexer does not expose at its first digit (a web address, a longer
/// numeral).
pub(super) fn date_free_clocks<'a>(
    parser: &Parser,
    text: &'a str,
    dated: &[(usize, usize)],
    out: &mut Vec<Literal<'a>>,
    breaks: &mut Vec<usize>,
) {
    let b = text.as_bytes();
    let lexemes = &parser.lexed().lexemes;
    let mut floor = 0;
    let mut dated = dated.iter().peekable();
    let mut previous_date_end = None;
    for at in (0..b.len()).filter(|&i| b[i] == b':') {
        let Some(start) = at.checked_sub(2) else { continue };
        let (Some(hour), Some(minute)) = (two_digits(b, start), two_digits(b, at + 1)) else { continue };
        let mut clock_end = at + 3;
        let mut second = 0;
        if b.get(clock_end) == Some(&b':') {
            let Some(s) = two_digits(b, clock_end + 1) else { continue };
            second = s;
            clock_end += 3;
            if b.get(clock_end).is_some_and(|c| c.is_ascii_digit() || *c == b':') {
                continue;
            }
        } else if b.get(clock_end).is_some_and(u8::is_ascii_digit) {
            continue;
        }
        if hour > 23 || minute > 59 || second > 59 || !matches!(b.get(clock_end), Some(b'Z' | b'z' | b'+' | b'-')) {
            continue;
        }
        let t_prefixed = start > 0 && matches!(b[start - 1], b'T' | b't');
        let token_start = if t_prefixed { start - 1 } else { start };
        while let Some(&(_, end)) = dated.next_if(|&&(_, end)| end <= token_start) {
            previous_date_end = Some(end);
        }
        if token_start < floor || dated.peek().is_some_and(|&&(start, _)| start < clock_end) {
            continue;
        }
        let aligned = lexemes
            .get(lexemes.partition_point(|l| (l.start as usize) < token_start))
            .is_some_and(|l| l.start as usize == token_start);
        // A reserved literal establishes a comma boundary even if the
        // initial lexer groups digits across it.
        let after_literal = token_start.checked_sub(1).is_some_and(|comma| {
            b[comma] == b','
                && (floor != 0 && comma == floor || Some(comma) == previous_date_end)
                && list_item(&text[token_start..])
        });
        if !(aligned || after_literal)
            || text[..token_start].chars().next_back().is_some_and(|c| identifier(c) || matches!(c, '+' | '-' | ':'))
        {
            continue;
        }
        let prefix = text[..token_start].trim_end();
        let date_before = prefix
            .get(prefix.len().saturating_sub(10)..)
            .filter(|_| prefix.len() >= 10)
            .and_then(Date::parse)
            .is_some()
            && !prefix[..prefix.len() - 10].chars().next_back().is_some_and(|c| identifier(c) || c == '-');
        if date_before && (prefix.len() < token_start || t_prefixed) {
            continue;
        }
        let seconds = hour * 3600 + minute * 60 + second;
        let Some((zone, token_end)) = clock_suffix(text, clock_end, hour, seconds, t_prefixed) else { continue };
        let (span_start, relation) = super::super::comparison::literal_sign(text, token_start, token_end)
            .unwrap_or((token_start, Relation::None));
        if b.get(token_end) == Some(&b',') && list_item(&text[token_end + 1..]) {
            breaks.push(token_end);
        }
        out.push(Literal {
            span: Span::new(span_start as u32, token_end as u32),
            local: &text[start..clock_end],
            value: None,
            clock: zone.is_some().then_some(seconds),
            zone,
            relation,
            fraction: Fraction::None,
            moved: false,
        });
        floor = token_end;
    }
}

/// A covering grammar node takes precedence only when it supplies a date.
pub(super) fn drop_composed(parser: &Parser, text: &str, out: &mut Vec<Literal<'_>>) {
    if out.iter().all(|literal| literal.clock.is_none()) {
        return;
    }
    let grammar = parser.grammar();
    let lexemes = &parser.lexed().lexemes;
    out.retain(|literal| {
        if literal.clock.is_none() {
            return true;
        }
        !parser.chart().nodes.iter().any(|node| {
            if node.dim == Dim::DEAD || grammar.output(node.dim) != Some(Output::Time) || node.end <= node.start {
                return false;
            }
            let (start, end) = (node.start as usize, node.end as usize);
            if lexemes[start].start >= literal.span.start || lexemes[end - 1].end < literal.span.end {
                return false;
            }
            let dated = match parser.times().get(&node.value) {
                Some(TimeValue::Point { point, .. }) => point.date != DateSpec::None,
                Some(TimeValue::Range { range: Range::Between { start, end, .. }, .. }) => {
                    start.date != DateSpec::None || end.date != DateSpec::None
                }
                Some(TimeValue::Range { range: Range::For { start, .. }, .. }) => start.date != DateSpec::None,
                _ => false,
            };
            if !dated {
                return false;
            }
            let ctx = Ctx { text, lexed: parser.lexed(), start, end, times: parser.times(), chart: parser.chart() };
            grammar.keep(Output::Time, node, &ctx)
        })
    });
}
