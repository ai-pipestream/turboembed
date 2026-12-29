//! Dependency-free RFC 8259 JSON-LD concept IRI and occurrence round-trip parser
//! ([`parse_jsonld_concepts`]) for [`Concepts`] (`turbo:concepts`).

use turbo_analysis::{Document, Layer as _, ViewId};
use turbo_analysis_layers::{ConceptCandidatePath, ConceptInputSource, ConceptOccurrence, Concepts};

use super::{ExportOffsetMode, FormatExportError};

const MAX_JSON_DEPTH: usize = 32;

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool,
    Number(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn as_object(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Array(items) => Some(items),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Number(v) => Some(*v),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        let v = self.as_f64()?;
        if !v.is_finite() || v < 0.0 || v > f64::from(u32::MAX) || v.fract() != 0.0 {
            return None;
        }
        Some(v as u32)
    }
}

fn obj_get<'a>(entries: &'a [(String, JsonVal)], key: &str) -> Option<&'a JsonVal> {
    entries.iter().rev().find_map(|(k, v)| (k == key).then_some(v))
}

struct JsonReader<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonReader<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    fn err(&self, msg: impl Into<String>) -> FormatExportError {
        FormatExportError::InvalidData(format!("JSON-LD parse error at byte {}: {}", self.pos, msg.into()))
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> Result<JsonVal, FormatExportError> {
        let v = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.src.len() {
            return Err(self.err("trailing bytes after top-level JSON value"));
        }
        Ok(v)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonVal, FormatExportError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err("maximum JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.consume_literal(b"true", JsonVal::Bool),
            Some(b'f') => self.consume_literal(b"false", JsonVal::Bool),
            Some(b'n') => self.consume_literal(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number().map(JsonVal::Number),
            Some(c) => Err(self.err(format!("unexpected byte 0x{c:02x}"))),
            None => Err(self.err("unexpected end of JSON input")),
        }
    }

    fn consume_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, FormatExportError> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err("invalid JSON literal"))
        }
    }

    fn parse_number(&mut self) -> Result<f64, FormatExportError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(self.err("expected digit after decimal point"));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(self.err("expected digit in exponent"));
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| self.err(e.to_string()))?;
        s.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| self.err(format!("invalid JSON number '{s}'")))
    }

    fn parse_hex4(&mut self) -> Result<u16, FormatExportError> {
        if self.pos + 4 > self.src.len() {
            return Err(self.err("truncated \\uXXXX escape"));
        }
        let hex = std::str::from_utf8(&self.src[self.pos..self.pos + 4]).map_err(|e| self.err(e.to_string()))?;
        let val = u16::from_str_radix(hex, 16).map_err(|_| self.err(format!("invalid \\u{hex} escape")))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, FormatExportError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self.peek().ok_or_else(|| self.err("truncated string escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hi = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&hi) {
                            if self.pos + 2 > self.src.len() || &self.src[self.pos..self.pos + 2] != b"\\u" {
                                return Err(self.err("unpaired high UTF-16 surrogate in JSON string"));
                            }
                            self.pos += 2;
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(self.err("invalid low UTF-16 surrogate in JSON string"));
                            }
                            let cp = 0x10000 + (((u32::from(hi) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                            char::from_u32(cp).ok_or_else(|| self.err("invalid surrogate scalar"))?
                        } else {
                            char::from_u32(u32::from(hi)).ok_or_else(|| self.err("unpaired low UTF-16 surrogate"))?
                        };
                        out.push(ch);
                    }
                    other => return Err(self.err(format!("unsupported string escape '\\{}'", other as char))),
                }
                continue;
            }
            if b < 0x20 {
                return Err(self.err("unescaped ASCII control character in JSON string"));
            }
            // The whole run up to the next byte with a meaning of its own.
            let rest = &self.src[self.pos..];
            let run = rest.iter().position(|&b| matches!(b, b'"' | b'\\' | ..0x20)).unwrap_or(rest.len());
            out.push_str(std::str::from_utf8(&rest[..run]).map_err(|e| self.err(e.to_string()))?);
            self.pos += run;
        }
        Err(self.err("unterminated JSON string"))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, FormatExportError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, FormatExportError> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected string key in JSON object"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Object(entries));
                }
                _ => return Err(self.err("expected ',' or '}' in JSON object")),
            }
        }
    }
}

/// Extracts and validates the [`Concepts`] (`turbo:concepts`) layer from a
/// JSON-LD document produced by [`super::JsonLdFormatter`], reading each
/// concept IRI from `"@id"` and converting `"offsetMode"` spans back into
/// [`ViewId::SOURCE`] UTF-8 byte [`Span`](turbo_analysis::Span)s on `doc`.
pub fn parse_jsonld_concepts(doc: &Document, jsonld: &[u8]) -> Result<Concepts, FormatExportError> {
    let root = JsonReader::new(jsonld).parse_root()?;
    let root_obj =
        root.as_object().ok_or_else(|| FormatExportError::InvalidData("JSON-LD root must be a JSON object".into()))?;
    let mode_name = obj_get(root_obj, "offsetMode")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| FormatExportError::InvalidData("JSON-LD root is missing string 'offsetMode'".into()))?;
    let offsets = ExportOffsetMode::from_name(mode_name)
        .ok_or_else(|| FormatExportError::InvalidData(format!("unsupported JSON-LD offsetMode '{mode_name}'")))?;

    let layers_obj = obj_get(root_obj, "layers")
        .and_then(JsonVal::as_object)
        .ok_or_else(|| FormatExportError::InvalidData("JSON-LD root is missing object 'layers'".into()))?;
    let Some(concepts_val) = obj_get(layers_obj, "turbo:concepts") else {
        return Ok(Concepts::new(ViewId::SOURCE));
    };
    let items = concepts_val
        .as_array()
        .ok_or_else(|| FormatExportError::InvalidData("JSON-LD 'turbo:concepts' must be an array".into()))?;

    let mut layer = Concepts::with_capacity(ViewId::SOURCE, items.len());
    for (idx, item) in items.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| FormatExportError::InvalidData(format!("turbo:concepts[{idx}] must be a JSON object")))?;
        let req_str = |field: &str| -> Result<&str, FormatExportError> {
            obj_get(obj, field).and_then(JsonVal::as_str).ok_or_else(|| {
                FormatExportError::InvalidData(format!("turbo:concepts[{idx}] is missing string '{field}'"))
            })
        };
        let concept_iri = req_str("@id")?;
        let scheme_id = req_str("schemeId")?;
        let pref_label = req_str("prefLabel")?;
        let provider_id = req_str("providerId")?;
        let path_str = req_str("candidatePath")?;
        let candidate_path = ConceptCandidatePath::from_name(path_str).ok_or_else(|| {
            FormatExportError::InvalidData(format!("turbo:concepts[{idx}] invalid candidatePath '{path_str}'"))
        })?;
        let source_str = req_str("inputSource")?;
        let input_source = ConceptInputSource::from_name(source_str).ok_or_else(|| {
            FormatExportError::InvalidData(format!("turbo:concepts[{idx}] invalid inputSource '{source_str}'"))
        })?;
        let score = obj_get(obj, "score").and_then(JsonVal::as_f64).ok_or_else(|| {
            FormatExportError::InvalidData(format!("turbo:concepts[{idx}] is missing finite number 'score'"))
        })?;
        let start = obj_get(obj, "start")
            .and_then(JsonVal::as_u32)
            .ok_or_else(|| FormatExportError::InvalidData(format!("turbo:concepts[{idx}] is missing u32 'start'")))?;
        let end = obj_get(obj, "end")
            .and_then(JsonVal::as_u32)
            .ok_or_else(|| FormatExportError::InvalidData(format!("turbo:concepts[{idx}] is missing u32 'end'")))?;
        let envelope = offsets.parse_source_span(doc, start, end)?;

        let mut fragments = Vec::new();
        if let Some(frags_val) = obj_get(obj, "fragments") {
            let frags_arr = frags_val.as_array().ok_or_else(|| {
                FormatExportError::InvalidData(format!("turbo:concepts[{idx}] 'fragments' must be an array"))
            })?;
            for (f_i, f_val) in frags_arr.iter().enumerate() {
                let f_obj = f_val.as_object().ok_or_else(|| {
                    FormatExportError::InvalidData(format!("turbo:concepts[{idx}].fragments[{f_i}] must be an object"))
                })?;
                let fs = obj_get(f_obj, "start").and_then(JsonVal::as_u32).ok_or_else(|| {
                    FormatExportError::InvalidData(format!("turbo:concepts[{idx}].fragments[{f_i}] missing 'start'"))
                })?;
                let fe = obj_get(f_obj, "end").and_then(JsonVal::as_u32).ok_or_else(|| {
                    FormatExportError::InvalidData(format!("turbo:concepts[{idx}].fragments[{f_i}] missing 'end'"))
                })?;
                fragments.push(offsets.parse_source_span(doc, fs, fe)?);
            }
        }

        let row = ConceptOccurrence {
            span: envelope,
            scheme_id,
            concept_iri,
            pref_label,
            score,
            provider_id,
            candidate_path,
            input_source,
        };
        if fragments.len() <= 1 {
            let sp = fragments.first().copied().unwrap_or(envelope);
            layer.push(ConceptOccurrence { span: sp, ..row });
        } else {
            layer
                .try_push_fragments(&fragments, row)
                .map_err(|e| FormatExportError::InvalidData(format!("turbo:concepts[{idx}] invalid fragments: {e}")))?;
        }
    }
    layer.check().map_err(FormatExportError::InvalidData)?;
    Ok(layer)
}
