//! Low-level IRI, blank-node, prefixed-name, and literal scanning for [`super::TurtleParser`].

use super::super::iri::resolve_iri;
use super::super::{SchemeError, SchemeFormat};
use super::{Term, TurtleParser};

impl<'a> TurtleParser<'a> {
    pub(super) fn parse_iriref(&mut self) -> Result<String, SchemeError> {
        self.expect_char('<')?;
        let mut raw = String::new();
        while let Some(c) = self.peek() {
            self.pos += c.len_utf8();
            if c == '>' {
                return Ok(resolve_iri(self.base.as_deref(), &raw));
            }
            if c == '\\' {
                raw.push(self.parse_unicode_escape()?);
            } else {
                raw.push(c);
            }
        }
        self.err("unclosed IRI '<...>'")
    }

    pub(super) fn parse_blank_label(&mut self) -> Result<Term, SchemeError> {
        self.pos += 2;
        let end = self
            .rest()
            .char_indices()
            .find(|&(_, c)| c.is_whitespace() || matches!(c, ';' | ',' | '[' | ']' | '(' | ')' | '#'))
            .map_or(self.rest().len(), |(i, _)| i);
        let mut label = &self.rest()[..end];
        while label.ends_with('.') {
            label = &label[..label.len() - 1];
        }
        if label.is_empty() {
            return self.err("empty blank node label '_:'");
        }
        self.pos += label.len();
        Ok(Term::Blank(format!("_:{label}")))
    }

    pub(super) fn parse_number_literal(&mut self) -> Result<Term, SchemeError> {
        let end = self
            .rest()
            .char_indices()
            .find(|&(_, c)| c.is_whitespace() || matches!(c, ';' | ',' | ']' | ')' | '#'))
            .map_or(self.rest().len(), |(i, _)| i);
        let mut token = &self.rest()[..end];
        if token.ends_with('.') {
            token = &token[..token.len() - 1];
        }
        if !valid_number(token) {
            return self.err("invalid Turtle numeric literal");
        }
        self.pos += token.len();
        Ok(Term::Literal { text: token.to_owned(), lang: None })
    }

    pub(super) fn parse_pname_or_boolean(&mut self) -> Result<Term, SchemeError> {
        for kw in ["true", "false"] {
            if self.rest().starts_with(kw)
                && self
                    .rest()
                    .get(kw.len()..)
                    .and_then(|s| s.chars().next())
                    .is_none_or(|c| c.is_whitespace() || matches!(c, '.' | ';' | ',' | ']' | ')' | '#'))
            {
                self.pos += kw.len();
                return Ok(Term::Literal { text: kw.to_owned(), lang: None });
            }
        }
        let start = self.pos;
        let mut local_raw = String::new();
        let mut prefix_part: Option<String> = None;
        while let Some(c) = self.peek() {
            if c.is_whitespace() || matches!(c, ';' | ',' | '[' | ']' | '(' | ')' | '<' | '>' | '"' | '\'' | '#') {
                break;
            }
            if c == ':' && prefix_part.is_none() {
                prefix_part = Some(self.src[start..self.pos].to_owned());
                self.pos += 1;
                continue;
            }
            if c == '\\' && prefix_part.is_some() {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return self.err("dangling escape in prefixed name");
                };
                self.pos += esc.len_utf8();
                local_raw.push(esc);
                continue;
            }
            self.pos += c.len_utf8();
            if prefix_part.is_some() {
                local_raw.push(c);
            }
        }
        while local_raw.ends_with('.') && !self.src[..self.pos].ends_with("\\.") {
            local_raw.pop();
            self.pos -= 1;
        }
        let Some(pfx) = prefix_part else {
            let preview: String = self.src[start..self.pos].chars().take(24).collect();
            return self.err(format!("unexpected token near '{preview}'"));
        };
        let Some(ns) = self.prefixes.get(&pfx) else {
            return self.err(format!("undefined prefix '{pfx}:'"));
        };
        Ok(Term::Iri(format!("{ns}{local_raw}")))
    }

    pub(super) fn parse_string_literal(&mut self) -> Result<Term, SchemeError> {
        let triple = if self.rest().starts_with("\"\"\"") {
            Some("\"\"\"")
        } else if self.rest().starts_with("'''") {
            Some("'''")
        } else {
            None
        };
        let mut text = String::new();
        if let Some(delim) = triple {
            let q_byte = delim.as_bytes()[0];
            let q_char = q_byte as char;
            self.pos += 3;
            loop {
                if self.pos >= self.src.len() {
                    return self.err("unclosed triple-quoted literal");
                }
                if self.rest().starts_with(delim) {
                    let mut trailing = 0usize;
                    while trailing < 2 && self.rest().as_bytes().get(3) == Some(&q_byte) {
                        self.pos += 1;
                        text.push(q_char);
                        trailing += 1;
                    }
                    self.pos += 3;
                    break;
                }
                let c = self.peek().unwrap();
                self.pos += c.len_utf8();
                text.push(if c == '\\' { self.parse_string_escape()? } else { c });
            }
        } else {
            let q = self.peek().unwrap();
            self.pos += 1;
            loop {
                let Some(c) = self.peek() else {
                    return self.err("unclosed string literal");
                };
                self.pos += c.len_utf8();
                if c == q {
                    break;
                }
                if matches!(c, '\n' | '\r') {
                    return self.err("unescaped newline in single-line literal");
                }
                text.push(if c == '\\' { self.parse_string_escape()? } else { c });
            }
        }

        let mut lang = None;
        if self.peek() == Some('@') {
            self.pos += 1;
            let end = self
                .rest()
                .char_indices()
                .find(|&(_, c)| !(c.is_ascii_alphanumeric() || c == '-'))
                .map_or(self.rest().len(), |(i, _)| i);
            let tag = &self.rest()[..end];
            let mut parts = tag.split('-');
            if !parts
                .next()
                .is_some_and(|primary| !primary.is_empty() && primary.bytes().all(|b| b.is_ascii_alphabetic()))
                || !parts.all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric()))
            {
                return self.err("invalid Turtle language tag after '@'");
            }
            self.pos += end;
            lang = Some(tag.to_owned());
        } else if self.rest().starts_with("^^") {
            self.pos += 2;
            self.parse_named_iri("expected datatype IRI after '^^'")?;
        }
        Ok(Term::Literal { text, lang })
    }

    fn parse_string_escape(&mut self) -> Result<char, SchemeError> {
        let Some(c) = self.peek() else {
            return self.err("unterminated escape sequence");
        };
        if matches!(c, 'u' | 'U') {
            return self.parse_unicode_escape();
        }
        self.pos += c.len_utf8();
        match c {
            't' => Ok('\t'),
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            'b' => Ok('\u{0008}'),
            'f' => Ok('\u{000C}'),
            '"' => Ok('"'),
            '\'' => Ok('\''),
            '\\' => Ok('\\'),
            other => self.err(format!("invalid string escape '\\{other}'")),
        }
    }

    fn parse_unicode_escape(&mut self) -> Result<char, SchemeError> {
        let Some(kind) = self.peek() else {
            return self.err("unterminated unicode escape");
        };
        let digits = match kind {
            'u' => 4,
            'U' => 8,
            _ => return self.err(format!("expected \\uXXXX or \\UXXXXXXXX, found '\\{kind}'")),
        };
        self.pos += 1;
        let hex: String = self.rest().chars().take(digits).collect();
        if hex.chars().count() < digits {
            return self.err("truncated unicode escape");
        }
        let code = (hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32))
            .flatten()
            .ok_or_else(|| SchemeError::ParseError {
                format: SchemeFormat::Turtle,
                line: self.line(),
                detail: format!("invalid unicode scalar '\\{kind}{hex}'"),
            })?;
        self.pos += hex.len();
        Ok(code)
    }
}

// Turtle INTEGER, DECIMAL and DOUBLE productions validate the spelling,
// not the range of the host's numeric types. Keep the lexical form.
fn valid_number(token: &str) -> bool {
    fn unsigned(s: &str) -> &str {
        s.strip_prefix(['+', '-']).unwrap_or(s)
    }
    fn digits(s: &str) -> bool {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
    }
    let unsigned_token = unsigned(token);
    let (mantissa, has_exp) = match unsigned_token.split_once(['e', 'E']) {
        Some((m, e)) if digits(unsigned(e)) => (m, true),
        Some(_) => return false,
        None => (unsigned_token, false),
    };
    match mantissa.split_once('.') {
        Some((whole, frac)) => {
            (whole.is_empty() || digits(whole)) && (digits(frac) || (has_exp && frac.is_empty() && digits(whole)))
        }
        None => digits(mantissa),
    }
}
