//! Extended calendar timestamps are one written token, even when an invalid
//! field prevents resolution. Their minutes, seconds and offsets are never
//! independent clock mentions.

use turbo_analysis::Span;
use turbo_analysis_layers::{Date, DateTime, Modifier, Relation, TimeGrain, TimeKind, TimeMention, Times};

use super::zone::{self, Region, Zone};
use crate::engine::Parser;

pub(crate) struct Literal<'a> {
    pub span: Span,
    local: &'a str,
    value: Option<DateTime>,
    zone: Option<Zone>,
    relation: Relation,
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
    let end = if text.get(..10).and_then(Date::parse).is_some() {
        10
    } else {
        let hour_len = text.bytes().take(2).take_while(u8::is_ascii_digit).count();
        let (hour, rest) = text.split_at(hour_len);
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
        end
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

/// Whether `c`, glued before a `<` or `>`, makes that sign the end of
/// another operator (`->`, `=>`, `<>`, `!>`, `|>`), which compares nothing.
/// Timestamps and the grammar's own comparison rules share this test.
pub(crate) fn operator_char(c: char) -> bool {
    matches!(c, '!' | '%' | '&' | '*' | '+' | '-' | '/' | '<' | '=' | '>' | '?' | '^' | '|' | '~')
}

/// Finds a complete `>`, `>=`, `<`, or `<=` immediately before a time
/// expression and returns its byte offset and relation. The input ends at
/// the expression start and may include horizontal whitespace. Keeping the
/// original prefix prevents punctuation such as `->` from being split.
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
                    if sign == '>' && super::comparison::quote_prefix(before) {
                        return None;
                    }
                    return (!before.chars().next_back().is_some_and(operator_char))
                        .then_some((before.len(), relation));
                }
            }
        }
    }
    for (sign, relation) in
        [(">=", Relation::Since), ("<=", Relation::Until), (">", Relation::After), ("<", Relation::Before)]
    {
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

pub(crate) fn parse<'a>(parser: &mut Parser, text: &'a str, region: Option<Region>) -> Vec<Literal<'a>> {
    parser.lex(text, std::iter::empty());
    let mut out = Vec::new();
    let mut breaks = Vec::new();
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
        let (start, relation) = comparison_prefix(&text[..start])
            .filter(|&(_, relation)| relation != Relation::Before || super::comparison_suffix_len(&text[end..]) == 0)
            .unwrap_or((start, Relation::None));
        out.push(Literal { span: Span::new(start as u32, end as u32), local, value, zone, relation });
    }
    if !breaks.is_empty() {
        parser.lex(text, breaks.into_iter());
    }
    parser.parse_lexed(text);
    out
}

impl Literal<'_> {
    pub fn push(&self, times: &mut Times, timex: &mut String) {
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
