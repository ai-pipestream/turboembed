//! Extended calendar timestamps are one written token, even when an invalid
//! field prevents resolution. Their minutes, seconds and offsets are never
//! independent clock mentions. A date-free clock carrying an inline `Z` or
//! numeric offset is the same kind of token: one time at the written clock,
//! with the offset kept in the TIMEX and never read as a second clock.

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, DateTime, Modifier, Relation, TimeGrain, TimeKind, TimeMention, Times};

use super::zone::{self, Region, Zone};
use crate::engine::Parser;

mod clock;
pub(crate) mod counted;
#[cfg(test)]
mod span_tests;

pub(crate) struct Literal<'a> {
    pub span: Span,
    /// The written local part: a calendar timestamp, or the clock of a
    /// date-free token without its `T`.
    local: &'a str,
    value: Option<DateTime>,
    /// Seconds after midnight of a date-free clock.
    clock: Option<u32>,
    zone: Option<Zone>,
    relation: Relation,
    fraction: Fraction,
    /// A counted length before the relation phrase moved this instant:
    /// the value and TIMEX name the moved instant, and the span opens
    /// at the count (#4759).
    pub moved: bool,
}

/// Which written field a `.` or `,` fraction belongs to. Bounds are
/// whole local seconds, so a fraction never adds precision below one
/// second: a fraction of a second bounds at its whole second, as
/// `DateTime::parse` reads one, and a fraction of a minute reads as
/// its whole seconds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fraction {
    None,
    Second,
    Minute,
}

/// The whole seconds in a fraction of a minute: the floor of
/// `0.digits * 60`, computed digit by digit so any number of written
/// digits stays exact.
fn minute_fraction_seconds(digits: &[u8]) -> i64 {
    let mut carry = 0i64;
    for &d in digits.iter().rev() {
        carry = (i64::from(d - b'0') * 60 + carry) / 10;
    }
    carry
}

/// The instant a written clock names, at whole-second grain, and the
/// field its fraction belongs to when it has one. `local` is the whole
/// `yyyy-MM-ddTHH:mm[:ss]` text the clock ends.
fn clock_value(local: &str, clock: &[u8]) -> Option<(DateTime, Fraction)> {
    if clock.len() == 5 {
        return stamp(local).map(|v| (v, Fraction::None));
    }
    // A two-digit fraction of a minute is as long as `HH:mm:ss`, so the
    // separator after the minutes, not the length, picks the form.
    if clock.len() > 6 && matches!(clock[5], b'.' | b',') && clock[6..].iter().all(u8::is_ascii_digit) {
        let extra = minute_fraction_seconds(&clock[6..]);
        return stamp(&local[..16]).and_then(|v| v.plus_seconds(extra)).map(|v| (v, Fraction::Minute));
    }
    if clock.len() == 8 {
        return stamp(local).map(|v| (v, Fraction::None));
    }
    if clock.len() > 9 && matches!(clock[8], b'.' | b',') && clock[9..].iter().all(u8::is_ascii_digit) {
        return stamp(&local[..19]).map(|v| (v, Fraction::Second));
    }
    None
}

/// The date-time of a `yyyy-MM-ddTHH:mm[:ss]` text whose separator is
/// written `T` or `t`.
fn stamp(local: &str) -> Option<DateTime> {
    let date = Date::parse(local.get(..10)?)?;
    DateTime::parse(local).or_else(|| {
        let clock = DateTime::parse(&["1970-01-01T", local.get(11..)?].concat())?;
        local[10..].starts_with('t').then(|| DateTime::at(date, clock.second_of_day())).flatten()
    })
}

/// Writes a timestamp's local text with its separator as `T`.
fn push_local(timex: &mut String, local: &str) {
    timex.push_str(&local[..10]);
    timex.push('T');
    timex.push_str(&local[11..]);
}

/// Whether the text can hold a token this module reads: a `T` or `t`
/// timestamp separator or a clock colon.
pub(crate) fn may_contain(text: &str) -> bool {
    text.as_bytes().iter().any(|b| matches!(b, b'T' | b't' | b':'))
}

fn identifier(c: char) -> bool {
    c == '_' || c.is_alphanumeric() || turbo_unicode::category::general_category(c).is_mark()
}

fn calendar_prefix(b: &[u8]) -> bool {
    matches!(b.get(10), Some(b'T' | b't'))
        && b[..10].iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            _ => c.is_ascii_digit(),
        })
}

/// Byte length of a clock's AM or PM suffix through the M, including
/// same-line spaces and an optional internal dot. A query token can
/// end before the final period of `p.m.`.
pub fn meridiem_suffix_len(text: &str) -> usize {
    let gap = super::comparison::horizontal_space;
    let tail = text.trim_start_matches(gap);
    let Some(rest) = tail.strip_prefix(['a', 'A', 'p', 'P']) else { return 0 };
    let rest = rest.strip_prefix('.').map_or(rest, |s| s.trim_start_matches(gap));
    let Some(after) = rest.strip_prefix(['m', 'M']) else { return 0 };
    if after.starts_with(identifier) { 0 } else { text.len() - after.len() }
}

// After a fraction or signed offset, only a written date or clock
// establishes the comma as a list delimiter.
fn list_item(text: &str) -> bool {
    let clock_text = text.strip_prefix(['T', 't']).unwrap_or(text);
    let end = if text.get(..10).and_then(Date::parse).is_some() {
        10
    } else {
        let hour_len = clock_text.bytes().take(2).take_while(u8::is_ascii_digit).count();
        let (hour, rest) = clock_text.split_at(hour_len);
        let twelve_hour = hour.parse::<u8>().is_ok_and(|h| (1..=12).contains(&h));
        if twelve_hour && meridiem_suffix_len(rest) != 0 {
            return true;
        }
        let Some(tail) = rest.strip_prefix(':') else {
            return false;
        };
        if !hour.parse::<u8>().is_ok_and(|h| h <= 24) {
            return false;
        }
        let two = |s: &[u8]| matches!(s, [b'0'..=b'5', b'0'..=b'9', ..]);
        let tail = tail.as_bytes();
        if !two(tail) {
            return false;
        }
        let mut end = hour.len() + 3;
        if tail.get(2) == Some(&b':') && tail.get(3).is_some_and(u8::is_ascii_digit) {
            if !two(&tail[3..]) {
                return false;
            }
            end += 3;
        }
        if twelve_hour && meridiem_suffix_len(&clock_text[end..]) != 0 {
            return true;
        }
        end += text.len() - clock_text.len();
        end + usize::from(matches!(text.as_bytes().get(end), Some(b'Z' | b'z')))
    };
    !text[end..].chars().next().is_some_and(identifier)
}

fn literal_end(text: &str) -> usize {
    let mut signed_offset = false;
    let mut fraction = false;
    for (at, c) in text.char_indices() {
        if matches!(c, '+' | '-') {
            signed_offset = true;
            continue;
        }
        if identifier(c) {
            continue;
        }
        // Keep decimal continuations in the candidate so validation can
        // reject them. A comma can also delimit the next calendar timestamp.
        let after = &text.as_bytes()[at + 1..];
        if after.first().is_some_and(u8::is_ascii_digit) {
            if c == ':' {
                continue;
            }
            if c == ',' && (fraction || signed_offset) && (calendar_prefix(after) || list_item(&text[at + 1..])) {
                return at;
            }
            if matches!(c, '.' | ',')
                && (fraction || ((signed_offset || matches!(at, 5 | 8)) && !calendar_prefix(after)))
            {
                fraction |= !signed_offset;
                continue;
            }
        }
        return at;
    }
    text.len()
}

/// Whether `c`, glued before a comparison sign, makes that sign the end of
/// another operator (`->`, `=>`, `<>`, `!>`, `|>`), which compares nothing.
/// Timestamps and the grammar's own comparison rules share this test.
pub(crate) fn operator_char(c: char) -> bool {
    matches!(
        c,
        '!' | '%'
            | '&'
            | '*'
            | '+'
            | '-'
            | '/'
            | '<'
            | '='
            | '>'
            | '?'
            | '^'
            | '|'
            | '~'
            | '\u{2264}'
            | '\u{2265}'
            | '\u{2a7d}'
            | '\u{2a7e}'
    )
}

/// Finds a complete `>`, `>=`, `<`, `<=`, `≤`, `≥`, `⩽`, or `⩾` immediately
/// before a time expression and returns its byte offset and relation. The
/// input ends at the expression start and may include horizontal whitespace.
/// Keeping the original prefix prevents punctuation such as `->` from being
/// split.
pub fn comparison_prefix(text: &str) -> Option<(usize, Relation)> {
    let prefix = text.trim_end_matches(super::comparison::horizontal_space);
    // A spaced two-character operator (`> =`, `< =`) on one line compares
    // like its glued form, except that a spaced line-initial `>` still
    // starts a quote. The grammar reads these the same way, so the query
    // window must widen to the sign for both spellings.
    if let Some(head) = prefix.strip_suffix('=') {
        let head = head.trim_end_matches(super::comparison::horizontal_space);
        if head.len() < prefix.len() - 1 {
            for (sign, relation) in [('>', Relation::Since), ('<', Relation::Until)] {
                if let Some(before) = head.strip_suffix(sign) {
                    if sign == '>' && (closes_tag(before) || super::comparison::quote_prefix(before)) {
                        return None;
                    }
                    return (!before.chars().next_back().is_some_and(operator_char))
                        .then_some((before.len(), relation));
                }
            }
        }
    }
    for (sign, relation) in [
        (">=", Relation::Since),
        ("<=", Relation::Until),
        ("\u{2265}", Relation::Since),
        ("\u{2264}", Relation::Until),
        ("\u{2a7e}", Relation::Since),
        ("\u{2a7d}", Relation::Until),
        (">", Relation::After),
        ("<", Relation::Before),
    ] {
        if let Some(before) = prefix.strip_suffix(sign) {
            // The sign must start at an operator boundary, and a `>` that
            // closes a markup tag (`<updated>`, `</td>`) compares nothing.
            // The cheap tag test runs first: only a `>` it lets through
            // is tried as a quote marker or the end of a bracketed time.
            let operator = before.chars().next_back().is_some_and(operator_char);
            let tag = sign.starts_with('>') && closes_tag(before);
            if operator || tag || (sign == ">" && super::comparison::is_closing_or_quote(before)) {
                return None;
            }
            return Some((before.len(), relation));
        }
    }
    None
}

/// Whether `before`, the text up to a `>`, ends inside an open markup tag:
/// its last `<` starts a tag name (`<td`, `</td`, `<time datetime="x"`)
/// and no `>` follows it. A tag is short, so the look back stops after 256
/// characters, and a long text without a `<` costs no more than that.
pub(crate) fn closes_tag(before: &str) -> bool {
    for (at, c) in before.char_indices().rev().take(256) {
        match c {
            '>' => return false,
            '<' => {
                let name = &before[at + 1..];
                let name = name.strip_prefix('/').unwrap_or(name);
                return name.starts_with(|c: char| c.is_ascii_alphabetic());
            }
            _ => {}
        }
    }
    false
}

/// The negation cues that read a relation word as the negated bound the
/// chart's negated builders build. A negated phrase is not the plain
/// word's bound: a timestamp after one stays unsigned, as the negated
/// builders reach points only.
const NEGATIONS: [&str; 2] = ["not", "no"];

/// Whether a negation cue joins the phrase whose first word starts at
/// `start`: `not before`, `no antes de`, and the glued-dash spelling
/// `not-before`, all on one line. A line break between the cue and the
/// word leaves the plain word's bound, as the chart's negated builders
/// hold the join on one line and the plain rule reads on.
fn negated_before(text: &str, start: usize) -> bool {
    let before = &text[..start];
    let word_end = before.char_indices().rev().find(|&(_, c)| identifier(c)).map_or(0, |(i, c)| i + c.len_utf8());
    if word_end == 0 {
        return false;
    }
    let at =
        before[..word_end].char_indices().rev().find(|&(_, c)| !identifier(c)).map_or(0, |(i, c)| i + c.len_utf8());
    let gap = &before[word_end..];
    let joined = gap == "-" || gap.chars().all(super::comparison::horizontal_space);
    joined && NEGATIONS.iter().any(|&n| before[at..word_end].eq_ignore_ascii_case(n))
}

/// A relation word or phrase immediately before a timestamp, and the
/// relation it states, from the language's
/// [`Grammar::iso_relations`](crate::engine::Grammar::iso_relations)
/// table. A timestamp is read outside the chart, so a relation word
/// binds it here the way a sign does through
/// [`super::comparison::literal_sign`]: across one article on the same
/// line, with the span starting at the phrase. A negation cue before
/// the phrase leaves the timestamp unsigned.
fn relation_prefix(
    text: &str,
    start: usize,
    cues: &'static [(&'static [&'static str], Relation)],
) -> Option<(usize, Relation)> {
    // The words before the timestamp, nearest first. The gap between the
    // nearest word and the timestamp, and each gap between two words,
    // must be horizontal space alone: a line break ends the phrase, as a
    // line break between a sign's article and its timestamp leaves the
    // time unsigned, and a hyphen reads `earlier-than` like a query
    // reads it, as one word that binds nothing.
    let before = &text[..start];
    let end = before.char_indices().rev().find(|&(_, c)| identifier(c)).map_or(0, |(i, c)| i + c.len_utf8());
    if !before[end..].chars().all(super::comparison::horizontal_space) {
        return None;
    }
    let words = counted::words_before(text, start);
    // One article may stand between the phrase and the timestamp, as it
    // may between a sign and its time.
    let mut at = 0;
    if let Some(&(_, first)) = words.first()
        && super::comparison::ARTICLES.iter().any(|a| first.eq_ignore_ascii_case(a))
    {
        at = 1;
    }
    for &(cue, relation) in cues {
        let Some(taken) = words.get(at..at + cue.len()) else { continue };
        if taken.iter().rev().zip(cue.iter()).all(|(&(_, w), &c)| w.eq_ignore_ascii_case(c)) {
            let span_start = taken.last()?.0;
            return if negated_before(&text[..end], span_start) { None } else { Some((span_start, relation)) };
        }
    }
    None
}

pub(crate) fn parse<'a>(parser: &mut Parser, text: &'a str, region: Option<Region>) -> Vec<Literal<'a>> {
    parser.lex(text, std::iter::empty());
    let mut out = Vec::new();
    let mut breaks = Vec::new();
    let mut dated = Vec::new();
    // Use the lexer's visible T tokens so a skipped URL cannot produce a row.
    let mut consumed = 0;
    let mut covered: Vec<[u32; 2]> = Vec::new();
    for t in &parser.lexed().lexemes {
        let at = t.start as usize;
        if at < 10 || at < consumed || !matches!(text.as_bytes()[at], b'T' | b't') || t.end != t.start + 1 {
            continue;
        }
        let start = at - 10;
        if !calendar_prefix(&text.as_bytes()[start..]) {
            continue;
        }
        let tail = &text[at + 1..];
        let clock_start = tail.strip_prefix(':').unwrap_or(tail);
        if !clock_start.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            continue;
        }
        let len = literal_end(tail);
        let tail = &tail[..len];
        let clock_end = tail.find(['Z', 'z', '+', '-']).unwrap_or(len);
        let local = &text[start..at + 1 + clock_end];
        let mut end = at + 1 + len;
        let standalone = !text[..start].chars().next_back().is_some_and(|c| identifier(c) || matches!(c, '+' | '-'));
        let (mut value, fraction) =
            match standalone.then(|| clock_value(local, &tail.as_bytes()[..clock_end])).flatten() {
                Some((value, fraction)) => (Some(value), fraction),
                None => (None, Fraction::None),
            };
        let zone = match &tail[clock_end..] {
            "" => region.filter(|_| value.is_some()).and_then(|r| zone::on_line(text, end, r)).map(|z| {
                end = z.end;
                z.zone
            }),
            "Z" | "z" => Some(Zone::Fixed(0)),
            signed => match zone::numeric(signed) {
                Some((offset, n)) if n == signed.len() && signed.as_bytes().get(2).is_some_and(u8::is_ascii_digit) => {
                    // Do not let a numeral cross this comma when the chart
                    // reads the following clock or date (e.g. "-03:30,18:45").
                    if value.is_some() && matches!(&text.as_bytes()[end..], [b',', b'0'..=b'9', ..]) {
                        breaks.push(end);
                    }
                    Some(Zone::Fixed(offset))
                }
                _ => {
                    value = None;
                    None
                }
            },
        };
        consumed = end;
        dated.push((start, end));
        let mut moved = false;
        let (start, relation) = if let Some((signed, sign_relation)) = super::comparison::literal_sign(text, start, end)
        {
            (signed, sign_relation)
        } else if let Some((at, word_relation)) = relation_prefix(text, start, parser.grammar().iso_relations()) {
            // A counted length before the phrase moves the instant, as
            // the chart's counted-move rules move a day (`3 days before
            // 2026-07-14` is 2026-07-11): the whole phrase is one
            // mention at the moved instant (#4759). Anything the move
            // refuses keeps the relation's bound.
            match counted::counted_move(text, at, word_relation, parser.grammar()) {
                Some((count_at, shift)) if value.is_some() => {
                    moved = true;
                    value = value.and_then(|v| v.plus_seconds(shift));
                    (count_at, Relation::None)
                }
                _ => (at, word_relation),
            }
        } else {
            (start, Relation::None)
        };
        out.push(Literal {
            span: Span::new(start as u32, end as u32),
            local,
            value,
            clock: None,
            zone,
            relation,
            fraction,
            moved,
        });
        if value.is_some() {
            // A resolved literal is the reading selection keeps; the chart
            // skips its clock part, from the `T` on. The calendar date
            // stays on the chart: a reading that starts before the
            // literal and ends at its date (`3 hours before 2026-12-25`)
            // is dropped by selection, but first keeps a shorter reading
            // from taking its count (`the week 3`). An unresolved literal
            // (an invalid field, an embedded token, a window cut short)
            // keeps the whole chart parse, which supplies the partial
            // readings.
            covered.push([at as u32, end as u32]);
        }
    }
    clock::date_free_clocks(parser, text, &dated, &mut out, &mut breaks);
    out.sort_by_key(|literal| literal.span.start);
    breaks.sort_unstable();
    if !breaks.is_empty() {
        parser.lex(text, breaks.into_iter());
    }
    parser.parse_lexed_covered(text, &covered);
    clock::drop_composed(parser, text, &mut out);
    out
}

impl Literal<'_> {
    pub fn push(&self, times: &mut Times, timex: &mut String) {
        if let Some(seconds) = self.clock {
            timex.clear();
            timex.push('T');
            timex.push_str(self.local);
            let mut start = Some(i64::from(seconds));
            if let Some(zone) = self.zone {
                if let Some(offset) = zone::offset_for(zone, None) {
                    zone::suffix(timex, offset).expect("writing to String");
                } else {
                    timex.clear();
                    start = None;
                }
            }
            let end = match self.relation {
                Relation::Before | Relation::Until => start.take(),
                _ => None,
            };
            times.push(TimeMention {
                span: self.span,
                kind: if self.relation == Relation::None { TimeKind::Time } else { TimeKind::TimeRange },
                grain: if self.local.len() == 5 { TimeGrain::Minute } else { TimeGrain::Second },
                modifier: Modifier::relation(self.relation),
                start,
                end,
                duration_ms: None,
                ambiguous: false,
                relative: false,
                timex,
            });
            return;
        }
        let Some(value) = self.value else { return };
        timex.clear();
        if self.moved {
            // The counted move lands on a new instant, which the TIMEX
            // names at the precision the timestamp was written with.
            use std::fmt::Write as _;
            write!(timex, "{}T{:02}:{:02}", value.date(), value.hour(), value.minute()).expect("writing to String");
            if self.local.len() != 16 {
                write!(timex, ":{:02}", value.second()).expect("writing to String");
            }
        } else {
            match self.fraction {
                // A fraction of a minute is written out at its whole
                // seconds; a fraction of a second stays in the TIMEX, its
                // separator normalized to a dot.
                Fraction::Minute => {
                    use std::fmt::Write as _;
                    write!(timex, "{value}").expect("writing to String");
                }
                Fraction::Second if self.local.as_bytes()[19] == b',' => {
                    push_local(timex, &self.local[..19]);
                    timex.push('.');
                    timex.push_str(&self.local[20..]);
                }
                Fraction::None | Fraction::Second => push_local(timex, self.local),
            }
        }
        let mut start = Some(value.local_seconds());
        if let Some(zone) = self.zone {
            if let Some(offset) = zone::offset_for(zone, Some(value)) {
                zone::suffix(timex, offset).expect("writing to String");
            } else {
                timex.clear();
                start = None;
            }
        }
        let end = match self.relation {
            Relation::Before | Relation::Until => start.take(),
            _ => None,
        };
        times.push(TimeMention {
            span: self.span,
            kind: if self.relation == Relation::None { TimeKind::DateTime } else { TimeKind::DateTimeRange },
            grain: if self.local.len() == 16 { TimeGrain::Minute } else { TimeGrain::Second },
            modifier: Modifier::relation(self.relation),
            start,
            end,
            duration_ms: None,
            ambiguous: false,
            relative: false,
            timex,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::minute_fraction_seconds;

    #[test]
    fn a_fraction_of_a_minute_floors_to_whole_seconds_exactly() {
        for (digits, seconds) in
            [(b"5".as_slice(), 30), (b"25", 15), (b"1", 6), (b"05", 3), (b"123", 7), (b"999", 59), (b"0", 0)]
        {
            assert_eq!(minute_fraction_seconds(digits), seconds, "{}", String::from_utf8_lossy(digits));
        }
        // More digits than any integer type holds still floor exactly:
        // 0.016666...7 of a minute is just over one second, and the
        // same digits ending in 6 stay just under it.
        assert_eq!(minute_fraction_seconds(b"016666666666666666666666666667"), 1);
        assert_eq!(minute_fraction_seconds(b"016666666666666666666666666666"), 0);
    }
}
