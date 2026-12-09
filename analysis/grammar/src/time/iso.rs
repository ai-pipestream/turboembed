//! Extended calendar timestamps are one written token, even when an invalid
//! field prevents resolution. Their minutes, seconds and offsets are never
//! independent clock mentions. A date-free clock carrying an inline `Z` or
//! numeric offset is the same kind of token: one time at the written clock,
//! with the offset kept in the TIMEX and never read as a second clock.

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, DateTime, Modifier, Relation, TimeGrain, TimeKind, TimeMention, Times};

use super::spec::{DateSpec, Range, TimeValue};
use super::zone::{self, Region, Zone};
use crate::engine::{Ctx, Dim, Output, Parser};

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
}

/// Whether the text can hold a token this module reads: a `T` timestamp
/// separator or a clock colon.
pub(crate) fn may_contain(text: &str) -> bool {
    text.as_bytes().iter().any(|b| matches!(b, b'T' | b':'))
}

fn identifier(c: char) -> bool {
    c == '_' || c.is_alphanumeric() || turbo_unicode::category::general_category(c).is_mark()
}

fn calendar_prefix(b: &[u8]) -> bool {
    b.get(10) == Some(&b'T')
        && b[..10].iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b'-',
            _ => c.is_ascii_digit(),
        })
}

// A bare digit run after a signed offset can be a malformed fraction. Only
// a written date or clock supplies a separate temporal item after the comma.
fn list_item(text: &str) -> bool {
    let clock_text = text.strip_prefix('T').unwrap_or(text);
    let end = if text.get(..10).and_then(Date::parse).is_some() {
        10
    } else {
        let hour_len = clock_text.bytes().take(2).take_while(u8::is_ascii_digit).count();
        let (hour, rest) = clock_text.split_at(hour_len);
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
        end += text.len() - clock_text.len();
        end + usize::from(text.as_bytes().get(end) == Some(&b'Z'))
    };
    !text[end..].chars().next().is_some_and(identifier)
}

fn literal_end(text: &str) -> usize {
    let mut signed_offset = false;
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
            if c == ',' && signed_offset && list_item(&text[at + 1..]) {
                return at;
            }
            if matches!(c, '.' | ',') && (at == 5 || at == 8 || signed_offset) && !calendar_prefix(after) {
                continue;
            }
        }
        return at;
    }
    text.len()
}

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

/// Whether `c`, glued before a `<` or `>`, makes that sign the end of
/// another operator (`->`, `=>`, `<>`, `!>`, `|>`), which compares nothing.
/// Timestamps and the grammar's own comparison rules share this test.
pub(crate) fn operator_char(c: char) -> bool {
    matches!(c, '!' | '%' | '&' | '*' | '+' | '-' | '/' | '<' | '=' | '>' | '?' | '^' | '|' | '~')
}

/// Finds a complete `>`, `>=`, `<`, or `<=` immediately before a time
/// expression and returns its byte offset and relation. The input ends at
/// the expression start and may include intervening whitespace. Keeping the
/// original prefix prevents punctuation such as `->` from being split.
pub fn comparison_prefix(text: &str) -> Option<(usize, Relation)> {
    let prefix = text.trim_end();
    for (sign, relation) in
        [(">=", Relation::Since), ("<=", Relation::Until), (">", Relation::After), ("<", Relation::Before)]
    {
        if let Some(before) = prefix.strip_suffix(sign) {
            // The sign must start at an operator boundary, and a `>` that
            // closes a markup tag (`<updated>`, `</td>`) compares nothing.
            let operator = before.chars().next_back().is_some_and(operator_char);
            let tag = sign.starts_with('>') && closes_tag(before);
            return (!operator && !tag).then_some((before.len(), relation));
        }
    }
    None
}

/// Whether `before`, the text up to a `>`, ends inside an open markup tag:
/// its last `<` starts a tag name (`<td`, `</td`, `<time datetime="x"`)
/// and no `>` follows it. A tag is short, so the look back stops after 256
/// characters, and a long text without a `<` costs no more than that.
fn closes_tag(before: &str) -> bool {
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
        Some(b'Z') => {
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
fn date_free_clocks<'a>(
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
        if hour > 23 || minute > 59 || second > 59 || !matches!(b.get(clock_end), Some(b'Z' | b'+' | b'-')) {
            continue;
        }
        let t_prefixed = start > 0 && b[start - 1] == b'T';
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
        let (span_start, relation) = comparison_prefix(&text[..token_start]).unwrap_or((token_start, Relation::None));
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
        });
        floor = token_end;
    }
}

/// A covering grammar node takes precedence only when it supplies a date.
fn drop_composed(parser: &Parser, text: &str, out: &mut Vec<Literal<'_>>) {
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
            let ctx = Ctx { text, lexed: parser.lexed(), start, end, times: parser.times() };
            grammar.keep(Output::Time, node, &ctx)
        })
    });
}

pub(crate) fn parse<'a>(parser: &mut Parser, text: &'a str, region: Option<Region>) -> Vec<Literal<'a>> {
    parser.lex(text, std::iter::empty());
    let mut out = Vec::new();
    let mut breaks = Vec::new();
    let mut dated = Vec::new();
    // Use the lexer's visible T tokens so a skipped URL cannot produce a row.
    let mut consumed = 0;
    for t in &parser.lexed().lexemes {
        let at = t.start as usize;
        if at < 10 || at < consumed || text.as_bytes()[at] != b'T' || t.end != t.start + 1 {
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
        let clock = tail.find(['Z', '+', '-']).unwrap_or(len);
        let local = &text[start..at + 1 + clock];
        let mut end = at + 1 + len;
        let mut value = (!text[..start].chars().next_back().is_some_and(|c| identifier(c) || matches!(c, '+' | '-'))
            && matches!(clock, 5 | 8))
        .then(|| DateTime::parse(local))
        .flatten();
        let zone = match &tail[clock..] {
            "" => region.filter(|_| value.is_some()).and_then(|r| zone::on_line(text, end, r)).map(|z| {
                end = z.end;
                z.zone
            }),
            "Z" => Some(Zone::Fixed(0)),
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
        let (start, relation) = comparison_prefix(&text[..start]).unwrap_or((start, Relation::None));
        out.push(Literal { span: Span::new(start as u32, end as u32), local, value, clock: None, zone, relation });
    }
    date_free_clocks(parser, text, &dated, &mut out, &mut breaks);
    out.sort_by_key(|literal| literal.span.start);
    breaks.sort_unstable();
    if !breaks.is_empty() {
        parser.lex(text, breaks.into_iter());
    }
    parser.parse_lexed(text);
    drop_composed(parser, text, &mut out);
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
                timex,
            });
            return;
        }
        let Some(value) = self.value else { return };
        timex.clear();
        timex.push_str(self.local);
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
            timex,
        });
    }
}
