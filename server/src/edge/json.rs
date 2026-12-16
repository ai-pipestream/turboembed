//! The JSON the edge reads and writes, by hand: a strict RFC 8259 reader
//! that walks one request shape field by field, and the string, number
//! and base64 spellings of an answer. Nothing here knows a proto message,
//! and the server links no JSON crate (bench/tests/tree/front_end.rs).

use std::fmt::Write;

/// Why a request body is not the JSON a route takes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Bad(pub(crate) String);

pub(crate) type Read<T> = Result<T, Bad>;

/// A cursor over one JSON document.
pub(crate) struct Reader<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Reader<'a> {
    /// A reader at the start of `body`, which must be UTF-8.
    pub(crate) fn new(body: &'a [u8]) -> Read<Reader<'a>> {
        let text =
            std::str::from_utf8(body).map_err(|e| Bad(format!("the body is not UTF-8 at byte {}", e.valid_up_to())))?;
        Ok(Reader { text, at: 0 })
    }

    fn bad<T>(&self, what: &str) -> Read<T> {
        Err(Bad(format!("byte {}: {what}", self.at)))
    }

    /// The next byte that is not white space, not consumed.
    pub(crate) fn peek(&mut self) -> Option<u8> {
        let rest = &self.text.as_bytes()[self.at..];
        let skip = rest.iter().take_while(|b| matches!(b, b' ' | b'\t' | b'\n' | b'\r')).count();
        self.at += skip;
        rest.get(skip).copied()
    }

    fn eat(&mut self, byte: u8) -> bool {
        let hit = self.peek() == Some(byte);
        self.at += usize::from(hit);
        hit
    }

    /// An object: `field` is called at each member's value with its name,
    /// and must read that value. A name given twice is refused.
    pub(crate) fn object(&mut self, mut field: impl FnMut(&mut Self, &str) -> Read<()>) -> Read<()> {
        if !self.eat(b'{') {
            return self.bad("expected an object");
        }
        let mut seen: Vec<String> = Vec::new();
        if self.eat(b'}') {
            return Ok(());
        }
        loop {
            let name = self.string()?;
            if seen.contains(&name) {
                return self.bad(&format!("`{name}` is given twice"));
            }
            if !self.eat(b':') {
                return self.bad("expected `:`");
            }
            field(self, &name)?;
            seen.push(name);
            if self.eat(b'}') {
                return Ok(());
            }
            if !self.eat(b',') {
                return self.bad("expected `,` or `}`");
            }
        }
    }

    /// An array: `item` is called at each element and must read it.
    pub(crate) fn array(&mut self, mut item: impl FnMut(&mut Self) -> Read<()>) -> Read<()> {
        if !self.eat(b'[') {
            return self.bad("expected an array");
        }
        if self.eat(b']') {
            return Ok(());
        }
        loop {
            item(self)?;
            if self.eat(b']') {
                return Ok(());
            }
            if !self.eat(b',') {
                return self.bad("expected `,` or `]`");
            }
        }
    }

    /// Whether the value here is `null`, consumed when it is.
    pub(crate) fn null(&mut self) -> bool {
        let hit = self.peek() == Some(b'n') && self.text[self.at..].starts_with("null");
        self.at += if hit { 4 } else { 0 };
        hit
    }

    /// A string, its escapes resolved.
    pub(crate) fn string(&mut self) -> Read<String> {
        if !self.eat(b'"') {
            return self.bad("expected a string");
        }
        let mut out = String::new();
        loop {
            let rest = &self.text[self.at..];
            let Some(stop) = rest.bytes().position(|b| b == b'"' || b == b'\\' || b < 0x20) else {
                self.at = self.text.len();
                return self.bad("the string does not end");
            };
            out.push_str(&rest[..stop]);
            self.at += stop + 1;
            match rest.as_bytes()[stop] {
                b'"' => return Ok(out),
                b'\\' => out.push(self.escape()?),
                _ => {
                    self.at -= 1;
                    return self.bad("a control character in a string");
                }
            }
        }
    }

    /// The character an escape stands for, the backslash already read.
    fn escape(&mut self) -> Read<char> {
        let Some(&kind) = self.text.as_bytes().get(self.at) else {
            return self.bad("the string does not end");
        };
        self.at += 1;
        Ok(match kind {
            b'"' => '"',
            b'\\' => '\\',
            b'/' => '/',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let high = self.hex4()?;
                let scalar = match high {
                    0xD800..=0xDBFF => {
                        if !self.text[self.at..].starts_with("\\u") {
                            return self.bad("a high surrogate with no low surrogate after it");
                        }
                        self.at += 2;
                        let low = self.hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return self.bad("a high surrogate with no low surrogate after it");
                        }
                        0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00)
                    }
                    _ => high,
                };
                match char::from_u32(scalar) {
                    Some(c) => c,
                    None => return self.bad("a low surrogate with no high surrogate before it"),
                }
            }
            _ => {
                self.at -= 1;
                return self.bad("an escape JSON does not have");
            }
        })
    }

    fn hex4(&mut self) -> Read<u32> {
        let digits = self.text.as_bytes().get(self.at..self.at + 4).filter(|d| d.iter().all(u8::is_ascii_hexdigit));
        let Some(digits) = digits else {
            return self.bad("expected four hex digits");
        };
        self.at += 4;
        // Four ASCII hex digits always parse.
        Ok(digits.iter().fold(0, |n, d| n * 16 + (*d as char).to_digit(16).unwrap_or(0)))
    }

    /// An integer: a JSON number with no fraction and no exponent, within
    /// an int64.
    pub(crate) fn integer(&mut self) -> Read<i64> {
        self.peek();
        let rest = &self.text.as_bytes()[self.at..];
        let sign = usize::from(rest.first() == Some(&b'-'));
        let digits = rest[sign..].iter().take_while(|b| b.is_ascii_digit()).count();
        let end = sign + digits;
        if digits == 0 || (digits > 1 && rest[sign] == b'0') {
            return self.bad("expected an integer");
        }
        if matches!(rest.get(end), Some(b'.' | b'e' | b'E')) {
            return self.bad("expected an integer, not a fraction or an exponent");
        }
        let Ok(value) = self.text[self.at..self.at + end].parse::<i64>() else {
            return self.bad("the integer is outside an int64");
        };
        self.at += end;
        Ok(value)
    }

    /// `true` or `false`.
    pub(crate) fn boolean(&mut self) -> Read<bool> {
        self.peek();
        for (word, value) in [("true", true), ("false", false)] {
            if self.text[self.at..].starts_with(word) {
                self.at += word.len();
                return Ok(value);
            }
        }
        self.bad("expected true or false")
    }

    /// A number: any JSON number a float64 holds.
    pub(crate) fn number(&mut self) -> Read<f64> {
        self.peek();
        let rest = &self.text.as_bytes()[self.at..];
        let digits = |from: usize| rest.get(from..).map_or(0, |r| r.iter().take_while(|b| b.is_ascii_digit()).count());
        let mut end = usize::from(rest.first() == Some(&b'-'));
        let whole = digits(end);
        if whole == 0 || (whole > 1 && rest[end] == b'0') {
            return self.bad("expected a number");
        }
        end += whole;
        if rest.get(end) == Some(&b'.') {
            let fraction = digits(end + 1);
            if fraction == 0 {
                return self.bad("expected a digit after the decimal point");
            }
            end += 1 + fraction;
        }
        if matches!(rest.get(end), Some(b'e' | b'E')) {
            let sign = usize::from(matches!(rest.get(end + 1), Some(b'+' | b'-')));
            let exponent = digits(end + 1 + sign);
            if exponent == 0 {
                return self.bad("expected a digit in the exponent");
            }
            end += 1 + sign + exponent;
        }
        match self.text[self.at..self.at + end].parse::<f64>() {
            Ok(value) if value.is_finite() => {
                self.at += end;
                Ok(value)
            }
            _ => self.bad("the number is outside a float64"),
        }
    }

    /// Skips one JSON value of any kind, bounded to `depth` levels of nesting.
    pub(crate) fn skip(&mut self, depth: u8) -> Read<()> {
        if depth == 0 {
            return self.bad("JSON nesting is too deep");
        }
        match self.peek() {
            Some(b'"') => self.string().map(|_| ()),
            Some(b'{') => self.object(|r, _| r.skip(depth - 1)),
            Some(b'[') => self.array(|r| r.skip(depth - 1)),
            Some(b't' | b'f') => self.boolean().map(|_| ()),
            Some(b'n') if self.null() => Ok(()),
            Some(b'-' | b'0'..=b'9') => self.number().map(|_| ()),
            _ => self.bad("expected a JSON value"),
        }
    }

    /// Nothing but white space is left.
    pub(crate) fn end(&mut self) -> Read<()> {
        match self.peek() {
            None => Ok(()),
            Some(_) => self.bad("text after the JSON value"),
        }
    }
}

/// `text` as a JSON string, quotes included.
pub(crate) fn string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `value` when `finite`, as Rust prints it: the shortest decimal that
/// reads back as the same float. Answers `finite`.
fn number(out: &mut String, value: impl std::fmt::Display, finite: bool) -> bool {
    if finite {
        let _ = write!(out, "{value}");
    }
    finite
}

/// `value` as a JSON number: the shortest decimal that reads back as the
/// same float32. False, and nothing written, for a value JSON has no
/// number for (an infinity or a NaN).
pub(crate) fn float(out: &mut String, value: f32) -> bool {
    number(out, value, value.is_finite())
}

/// `value` as a JSON number: the shortest decimal that reads back as the
/// same float64. False, and nothing written, for an infinity or a NaN.
pub(crate) fn double(out: &mut String, value: f64) -> bool {
    number(out, value, value.is_finite())
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// `bytes` in base64 (RFC 4648, section 4), padded.
pub(crate) fn base64(out: &mut String, bytes: &[u8]) {
    let (triples, tail) = bytes.as_chunks::<3>();
    let sextet = |n: u32, shift: u32| ALPHABET[(n >> shift) as usize & 63] as char;
    for t in triples {
        let n = u32::from_be_bytes([0, t[0], t[1], t[2]]);
        out.extend([sextet(n, 18), sextet(n, 12), sextet(n, 6), sextet(n, 0)]);
    }
    match *tail {
        [a] => {
            let n = u32::from(a) << 16;
            out.extend([sextet(n, 18), sextet(n, 12), '=', '=']);
        }
        [a, b] => {
            let n = u32::from(a) << 16 | u32::from(b) << 8;
            out.extend([sextet(n, 18), sextet(n, 12), sextet(n, 6), '=']);
        }
        _ => {}
    }
}

#[cfg(test)]
#[path = "json_tests.rs"]
mod tests;
