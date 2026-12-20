//! Pure-Rust W3C Turtle reader for SKOS concept schemes and OWL class ontologies.

mod lex;

use std::collections::HashMap;

use turbo_glossary::decode_utf8;

use super::build::{OWL_CLASS, RDF_TYPE, RDFS_CLASS, SKOS_CONCEPT, SchemeBuilder};
use super::{ConceptScheme, SchemeError, SchemeFormat, SchemeReadOptions};

#[derive(Clone, Debug)]
pub(super) enum Term {
    Iri(String),
    Blank(String),
    Literal { text: String, lang: Option<String> },
}

pub(super) struct TurtleParser<'a> {
    pub(super) src: &'a str,
    pub(super) pos: usize,
    pub(super) base: Option<String>,
    pub(super) prefixes: HashMap<String, String>,
    builder: SchemeBuilder,
    depth: usize,
}

pub(super) fn read_turtle(bytes: &[u8], options: &SchemeReadOptions) -> Result<ConceptScheme, SchemeError> {
    let (text, _) = decode_utf8(bytes).map_err(|e| SchemeError::ParseError {
        format: SchemeFormat::Turtle,
        line: 1,
        detail: e.to_string(),
    })?;
    let mut parser = TurtleParser {
        src: text,
        pos: 0,
        base: options.base_iri.clone(),
        prefixes: HashMap::new(),
        builder: SchemeBuilder::default(),
        depth: 0,
    };
    parser.parse_document()?;
    parser.builder.finish(options)
}

impl<'a> TurtleParser<'a> {
    pub(super) fn line(&self) -> usize {
        self.src.as_bytes()[..self.pos.min(self.src.len())].iter().filter(|&&b| b == b'\n').count() + 1
    }

    pub(super) fn err<T>(&self, detail: impl Into<String>) -> Result<T, SchemeError> {
        Err(SchemeError::ParseError { format: SchemeFormat::Turtle, line: self.line(), detail: detail.into() })
    }

    pub(super) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    pub(super) fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    pub(super) fn skip_ws_and_comments(&mut self) {
        loop {
            let trimmed = self.rest().trim_start_matches(|c: char| c.is_whitespace());
            self.pos = self.src.len() - trimmed.len();
            if self.rest().starts_with('#') {
                if let Some(nl) = self.rest().find('\n') {
                    self.pos += nl + 1;
                } else {
                    self.pos = self.src.len();
                }
            } else {
                break;
            }
        }
    }

    fn parse_document(&mut self) -> Result<(), SchemeError> {
        loop {
            self.skip_ws_and_comments();
            if self.pos >= self.src.len() {
                return Ok(());
            }
            if self.rest().starts_with("@prefix") && self.boundary_at(7) {
                self.pos += 7;
                self.parse_prefix_directive(true)?;
            } else if self.rest().starts_with("@base") && self.boundary_at(5) {
                self.pos += 5;
                self.parse_base_directive(true)?;
            } else if self.starts_kw_ci("PREFIX") {
                self.pos += 6;
                self.parse_prefix_directive(false)?;
            } else if self.starts_kw_ci("BASE") {
                self.pos += 4;
                self.parse_base_directive(false)?;
            } else {
                self.parse_triples_statement()?;
            }
        }
    }

    fn boundary_at(&self, len: usize) -> bool {
        self.rest()
            .get(len..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| c.is_whitespace() || matches!(c, '<' | '#'))
    }

    fn starts_kw_ci(&self, kw: &str) -> bool {
        self.rest().get(..kw.len()).is_some_and(|s| s.eq_ignore_ascii_case(kw)) && self.boundary_at(kw.len())
    }

    pub(super) fn expect_char(&mut self, expected: char) -> Result<(), SchemeError> {
        self.skip_ws_and_comments();
        if self.peek() == Some(expected) {
            self.pos += expected.len_utf8();
            Ok(())
        } else {
            self.err(format!("expected '{expected}'"))
        }
    }

    fn parse_prefix_directive(&mut self, require_dot: bool) -> Result<(), SchemeError> {
        self.skip_ws_and_comments();
        let Some(colon) = self.rest().find(':') else {
            return self.err("expected prefix name ending with ':'");
        };
        let pfx = self.rest()[..colon].trim();
        if pfx.contains(char::is_whitespace) {
            return self.err("malformed prefix label");
        }
        let prefix_key = pfx.to_owned();
        self.pos += colon + 1;
        self.skip_ws_and_comments();
        let iri = self.parse_iriref()?;
        self.prefixes.insert(prefix_key, iri);
        if require_dot {
            self.expect_char('.')?;
        }
        Ok(())
    }

    fn parse_base_directive(&mut self, require_dot: bool) -> Result<(), SchemeError> {
        self.skip_ws_and_comments();
        let iri = self.parse_iriref()?;
        self.base = Some(iri);
        if require_dot {
            self.expect_char('.')?;
        }
        Ok(())
    }

    fn parse_triples_statement(&mut self) -> Result<(), SchemeError> {
        self.skip_ws_and_comments();
        let blank_property_list = self.peek() == Some('[');
        let subj = match self.parse_term()? {
            Term::Iri(iri) => iri,
            Term::Blank(b) => b,
            Term::Literal { .. } => return self.err("literal cannot be a triple subject"),
        };
        self.skip_ws_and_comments();
        if !blank_property_list || self.peek() != Some('.') {
            self.parse_predicate_object_list(&subj, !blank_property_list)?;
        }
        self.expect_char('.')
    }

    fn parse_blank_property_list(&mut self) -> Result<String, SchemeError> {
        self.expect_char('[')?;
        let bnode = self.builder.fresh_blank();
        self.skip_ws_and_comments();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(bnode);
        }
        self.parse_predicate_object_list(&bnode, true)?;
        self.expect_char(']')?;
        Ok(bnode)
    }

    fn parse_predicate_object_list(&mut self, subject: &str, declare_types: bool) -> Result<(), SchemeError> {
        let mut saw_skos = false;
        let mut saw_owl = false;
        let mut first = true;
        loop {
            self.skip_ws_and_comments();
            if !first && matches!(self.peek(), Some('.' | ']') | None) {
                break;
            }
            first = false;
            let predicate = self.parse_verb()?;
            loop {
                let obj = self.parse_term()?;
                self.record_triple(subject, &predicate, obj, &mut saw_skos, &mut saw_owl);
                self.skip_ws_and_comments();
                if self.peek() == Some(',') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            self.skip_ws_and_comments();
            if self.peek() == Some(';') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if declare_types && (saw_skos || saw_owl) && (!subject.starts_with("_:") || saw_skos) {
            self.builder.declare_concept(subject, saw_skos, saw_owl)?;
        }
        Ok(())
    }

    fn record_triple(&mut self, subject: &str, predicate: &str, object: Term, saw_skos: &mut bool, saw_owl: &mut bool) {
        match object {
            Term::Iri(obj_iri) => {
                if predicate == RDF_TYPE {
                    match obj_iri.as_str() {
                        SKOS_CONCEPT => *saw_skos = true,
                        OWL_CLASS | RDFS_CLASS => *saw_owl = true,
                        _ => self.builder.add_iri_triple(subject, predicate, &obj_iri),
                    }
                } else {
                    self.builder.add_iri_triple(subject, predicate, &obj_iri);
                }
            }
            Term::Blank(_) => {}
            Term::Literal { text, lang } => {
                self.builder.add_literal_triple(subject, predicate, &text, lang.as_deref());
            }
        }
    }

    fn parse_verb(&mut self) -> Result<String, SchemeError> {
        self.skip_ws_and_comments();
        if self.rest().starts_with('a')
            && self
                .rest()
                .get(1..)
                .and_then(|s| s.chars().next())
                .is_some_and(|c| c.is_whitespace() || matches!(c, '<' | '[' | '(' | '"' | '\''))
        {
            self.pos += 1;
            return Ok(RDF_TYPE.to_owned());
        }
        self.parse_named_iri("predicate must be an IRI or 'a'")
    }

    // A verb or a datatype suffix accepts an IRI, never an arbitrary nested term.
    fn parse_named_iri(&mut self, message: &str) -> Result<String, SchemeError> {
        self.skip_ws_and_comments();
        if self.peek() == Some('<') {
            self.parse_iriref()
        } else if let Term::Iri(iri) = self.parse_pname_or_boolean()? {
            Ok(iri)
        } else {
            self.err(message)
        }
    }

    fn parse_term(&mut self) -> Result<Term, SchemeError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some('<') => Ok(Term::Iri(self.parse_iriref()?)),
            Some(open @ ('[' | '(')) => {
                if self.depth == super::MAX_NESTING {
                    return self.err("Turtle nesting exceeds maximum depth");
                }
                self.depth += 1;
                let term = if open == '[' {
                    self.parse_blank_property_list().map(Term::Blank)
                } else {
                    self.parse_collection()
                };
                self.depth -= 1;
                term
            }
            Some('"' | '\'') => self.parse_string_literal(),
            Some('_') if self.rest().starts_with("_:") => self.parse_blank_label(),
            Some(c) if c.is_ascii_digit() || matches!(c, '+' | '-' | '.') => self.parse_number_literal(),
            Some(_) => self.parse_pname_or_boolean(),
            None => self.err("unexpected end of Turtle input"),
        }
    }

    fn parse_collection(&mut self) -> Result<Term, SchemeError> {
        self.expect_char('(')?;
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(')') {
                self.pos += 1;
                return Ok(Term::Blank(self.builder.fresh_blank()));
            }
            if self.pos >= self.src.len() {
                return self.err("unclosed RDF collection '('");
            }
            let _ = self.parse_term()?;
        }
    }
}
