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

/// `value` as a JSON number: the shortest decimal that reads back as the
/// same float32. False, and nothing written, for a value JSON has no
/// number for (an infinity or a NaN).
pub(crate) fn float(out: &mut String, value: f32) -> bool {
    if value.is_finite() {
        let _ = write!(out, "{value}");
    }
    value.is_finite()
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
mod tests {
    use super::*;

    fn read_string(json: &str) -> Read<String> {
        let mut r = Reader::new(json.as_bytes())?;
        let s = r.string()?;
        r.end()?;
        Ok(s)
    }

    fn read_integer(json: &str) -> Read<i64> {
        let mut r = Reader::new(json.as_bytes())?;
        let n = r.integer()?;
        r.end()?;
        Ok(n)
    }

    #[test]
    fn strings_resolve_every_escape_and_refuse_what_json_does_not_have() {
        assert_eq!(read_string(r#""plain caf\u00e9 \u00E9""#).unwrap(), "plain caf\u{e9} \u{e9}");
        assert_eq!(read_string(r#""\"\\\/\b\f\n\r\t""#).unwrap(), "\"\\/\u{8}\u{c}\n\r\t");
        assert_eq!(read_string(r#""\ud83d\ude00 \uD83D\uDE00""#).unwrap(), "\u{1f600} \u{1f600}");
        assert_eq!(read_string("\"\u{1f600}\u{e9}\"").unwrap(), "\u{1f600}\u{e9}");
        assert_eq!(read_string(" \t\r\n\"\" \n").unwrap(), "");
        for bad in [
            r#""open"#,
            r#""bad \x escape""#,
            r#""\ud83d alone""#,
            r#""\ud83d\u0041""#,
            r#""\ude00""#,
            r#""\u12g4""#,
            r#""\u12"#,
            "\"a\nb\"",
            "\"a\u{1}b\"",
            r#""a" "b""#,
            "'single'",
            r#""ends in a backslash\"#,
        ] {
            assert!(read_string(bad).is_err(), "{bad}");
        }
        assert_eq!(Reader::new(b"\"\xff\"").err(), Some(Bad("the body is not UTF-8 at byte 1".into())));
    }

    #[test]
    fn integers_are_whole_json_numbers_within_an_int64() {
        for (json, want) in [("0", 0), ("-0", 0), ("7", 7), ("-12", -12), (" 9223372036854775807 ", i64::MAX)] {
            assert_eq!(read_integer(json), Ok(want), "{json}");
        }
        assert_eq!(read_integer("-9223372036854775808"), Ok(i64::MIN));
        for bad in ["", "-", "01", "-01", "1.0", "1e3", "1E3", "+1", "9223372036854775808", "0x10", "1 2", "true"] {
            assert!(read_integer(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn objects_and_arrays_walk_their_members_and_refuse_bad_structure() {
        let walk = |json: &str| -> Read<Vec<(String, Vec<i64>)>> {
            let mut out = Vec::new();
            let mut r = Reader::new(json.as_bytes())?;
            r.object(|r, name| {
                let mut items = Vec::new();
                if !r.null() {
                    r.array(|r| r.integer().map(|n| items.push(n)))?;
                }
                out.push((name.to_owned(), items));
                Ok(())
            })?;
            r.end()?;
            Ok(out)
        };
        assert_eq!(walk("{}").unwrap(), []);
        assert_eq!(
            walk(r#" { "a" : [ 1 , 2 ] , "b":[], "c": null } "#).unwrap(),
            [("a".to_owned(), vec![1, 2]), ("b".to_owned(), vec![]), ("c".to_owned(), vec![])]
        );
        assert_eq!(walk(r#"{"a":[1],"a":[2]}"#), Err(Bad("byte 12: `a` is given twice".into())));
        for bad in [
            "",
            "[]",
            "{",
            r#"{"a"}"#,
            r#"{"a":}"#,
            r#"{"a":[1,]}"#,
            r#"{"a":[1 2]}"#,
            r#"{"a":[1],}"#,
            r#"{"a":[1] "b":[2]}"#,
            r#"{a:[1]}"#,
            r#"{"a":[1]} x"#,
            r#"{"a":nul}"#,
            r#"{"a":[1]"#,
        ] {
            assert!(walk(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn written_strings_read_back_and_escape_what_they_must() {
        let mut out = String::new();
        string(&mut out, "a\"b\\c\nd\re\tf\u{1}\u{1f}\u{e9}\u{1f600}/");
        assert_eq!(out, "\"a\\\"b\\\\c\\nd\\re\\tf\\u0001\\u001f\u{e9}\u{1f600}/\"");
        assert_eq!(read_string(&out).unwrap(), "a\"b\\c\nd\re\tf\u{1}\u{1f}\u{e9}\u{1f600}/");
    }

    /// Every float32 written is a JSON number that reads back as the same
    /// bits, through a float64 as a JSON client reads it.
    #[test]
    fn written_floats_read_back_bit_for_bit() {
        let mut seed = 0x9E37_79B9u32;
        let mut values = vec![0.0f32, -0.0, 1.0, -1.0, 0.1, f32::MIN_POSITIVE, f32::MAX, f32::MIN, 1e-45, 16777217.0];
        for _ in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            values.push(f32::from_bits(seed));
        }
        for v in values.into_iter().filter(|v| v.is_finite()) {
            let mut out = String::new();
            assert!(float(&mut out, v));
            let number = out.strip_prefix('-').unwrap_or(&out);
            assert!(
                number.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                    && number.as_bytes()[0].is_ascii_digit()
                    && number.as_bytes()[number.len() - 1].is_ascii_digit()
                    && (number.len() == 1 || !number.starts_with('0') || number.starts_with("0.")),
                "{out} is not a JSON number"
            );
            let back = out.parse::<f64>().unwrap() as f32;
            assert_eq!(back.to_bits(), v.to_bits(), "{out}");
        }
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut out = String::new();
            assert!(!float(&mut out, v));
            assert!(out.is_empty());
        }
    }

    /// RFC 4648, section 10.
    #[test]
    fn base64_matches_the_rfc_vectors() {
        for (bytes, want) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            let mut out = String::new();
            base64(&mut out, bytes.as_bytes());
            assert_eq!(out, want);
        }
        let mut out = String::new();
        base64(&mut out, &[0xfb, 0xff, 0xfe, 0x00, 0x3e, 0x3f]);
        assert_eq!(out, "+//+AD4/");
    }
}
