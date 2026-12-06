//! Extended calendar timestamps are one written token, even when an invalid
//! field prevents resolution. Their minutes, seconds and offsets are never
//! independent clock mentions.

use turbo_analysis::Span;
use turbo_analysis_layers::{DateTime, Modifier, TimeGrain, TimeKind, TimeMention, Times};

use super::zone::{self, Region, Zone};
use crate::engine::Lexed;

pub(crate) struct Literal<'a> {
    pub span: Span,
    local: &'a str,
    value: Option<DateTime>,
    zone: Option<Zone>,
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
            if matches!(c, '.' | ',') && (at == 5 || at == 8 || signed_offset) && !calendar_prefix(after) {
                continue;
            }
        }
        return at;
    }
    text.len()
}

pub(crate) fn literals<'a>(text: &'a str, lex: &Lexed, region: Option<Region>) -> Vec<Literal<'a>> {
    let mut out = Vec::new();
    // Use the lexer's visible T tokens so a skipped URL cannot produce a row.
    if !text.as_bytes().contains(&b'T') {
        return out;
    }
    let mut consumed = 0;
    for t in &lex.lexemes {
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
            "" => region.filter(|_| value.is_some()).and_then(|r| zone::at(text, end, r)).map(|z| {
                end = z.end;
                z.zone
            }),
            "Z" => Some(Zone::Fixed(0)),
            signed => match zone::numeric(signed) {
                Some((offset, n)) if n == signed.len() && signed.as_bytes().get(2).is_some_and(u8::is_ascii_digit) => {
                    Some(Zone::Fixed(offset))
                }
                _ => {
                    value = None;
                    None
                }
            },
        };
        consumed = end;
        out.push(Literal { span: Span::new(start as u32, end as u32), local, value, zone });
    }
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
        times.push(TimeMention {
            span: self.span,
            kind: TimeKind::DateTime,
            grain: if self.local.len() == 16 { TimeGrain::Minute } else { TimeGrain::Second },
            modifier: Modifier::NONE,
            start,
            end: None,
            duration_ms: None,
            ambiguous: false,
            timex,
        });
    }
}
