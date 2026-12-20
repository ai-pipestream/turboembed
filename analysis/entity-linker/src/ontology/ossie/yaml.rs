//! Minimal indentation-aware YAML 1.2 tree parser for Apache Ossie ontology documents.

use super::super::{SchemeError, SchemeFormat};

#[derive(Clone, Debug)]
pub(super) enum YamlVal {
    Scalar(String),
    Seq(Vec<(usize, YamlVal)>),
    Map(Vec<(String, usize, YamlVal)>),
}

#[derive(Clone, Debug)]
pub(super) struct Line<'a> {
    pub(super) num: usize,
    pub(super) indent: usize,
    pub(super) content: &'a str,
}

pub(super) fn yaml_err<T>(line: usize, detail: impl Into<String>) -> Result<T, SchemeError> {
    Err(SchemeError::ParseError { format: SchemeFormat::OssieYaml, line, detail: detail.into() })
}

pub(super) fn lex_lines(src: &str) -> Result<Vec<Line<'_>>, SchemeError> {
    let mut out = Vec::new();
    for (i, raw) in src.lines().enumerate() {
        let num = i + 1;
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        let indent = line.bytes().take_while(|&b| b == b' ').count();
        if line.as_bytes().get(indent) == Some(&b'\t') {
            return yaml_err(num, "tabs are not permitted for YAML indentation");
        }
        let rest = &line[indent..];
        if rest.is_empty() || rest.starts_with('#') {
            continue;
        }
        if indent == 0 && (rest == "---" || rest == "...") {
            continue;
        }
        out.push(Line { num, indent, content: rest });
    }
    Ok(out)
}

pub(super) fn parse_node(
    lines: &[Line<'_>],
    idx: &mut usize,
    min_indent: usize,
    depth: usize,
) -> Result<YamlVal, SchemeError> {
    let cur = &lines[*idx];
    check_depth(cur.num, depth)?;
    if cur.content == "-" || cur.content.starts_with("- ") {
        parse_seq(lines, idx, cur.indent, depth)
    } else if split_key_value(cur.content).is_some() {
        parse_map(lines, idx, cur.indent, depth)
    } else if cur.indent >= min_indent {
        let val = parse_inline_value(cur.num, cur.content)?;
        *idx += 1;
        Ok(val)
    } else {
        yaml_err(cur.num, "unexpected indentation in YAML")
    }
}

fn parse_seq(lines: &[Line<'_>], idx: &mut usize, seq_indent: usize, depth: usize) -> Result<YamlVal, SchemeError> {
    let mut items = Vec::new();
    while *idx < lines.len() && lines[*idx].indent == seq_indent {
        let line = &lines[*idx];
        if !(line.content == "-" || line.content.starts_with("- ")) {
            break;
        }
        let num = line.num;
        let after_dash = line.content.strip_prefix('-').unwrap_or("").trim_start_matches(' ');
        if after_dash.is_empty() {
            *idx += 1;
            if *idx < lines.len() && lines[*idx].indent > seq_indent {
                let child_indent = lines[*idx].indent;
                items.push((num, parse_node(lines, idx, child_indent, depth + 1)?));
            } else {
                items.push((num, YamlVal::Scalar(String::new())));
            }
        } else if let Some((k, v_rest)) = split_key_value(after_dash) {
            check_depth(num, depth + 1)?;
            let item_map_indent = seq_indent + 2;
            let key = map_key(num, k)?;
            *idx += 1;
            let first_val = parse_value_after_colon(lines, idx, num, seq_indent + 1, v_rest, depth + 1)?;
            let mut entries = vec![(key, num, first_val)];
            if *idx < lines.len() && lines[*idx].indent >= item_map_indent {
                let sub_indent = lines[*idx].indent;
                if let YamlVal::Map(more) = parse_map(lines, idx, sub_indent, depth + 1)? {
                    entries.extend(more);
                }
            }
            items.push((num, YamlVal::Map(entries)));
        } else {
            let val = parse_inline_value(num, after_dash)?;
            *idx += 1;
            items.push((num, val));
        }
    }
    Ok(YamlVal::Seq(items))
}

fn parse_map(lines: &[Line<'_>], idx: &mut usize, map_indent: usize, depth: usize) -> Result<YamlVal, SchemeError> {
    let mut entries = Vec::new();
    while *idx < lines.len() && lines[*idx].indent == map_indent {
        let line = &lines[*idx];
        if line.content == "-" || line.content.starts_with("- ") {
            break;
        }
        let Some((raw_key, v_rest)) = split_key_value(line.content) else {
            return yaml_err(line.num, format!("expected 'key: value', found '{}'", line.content));
        };
        let num = line.num;
        let key = map_key(num, raw_key)?;
        *idx += 1;
        let val = parse_value_after_colon(lines, idx, num, map_indent, v_rest, depth)?;
        entries.push((key, num, val));
    }
    Ok(YamlVal::Map(entries))
}

fn parse_value_after_colon(
    lines: &[Line<'_>],
    idx: &mut usize,
    line_num: usize,
    parent_indent: usize,
    v_rest: &str,
    depth: usize,
) -> Result<YamlVal, SchemeError> {
    let trimmed = strip_inline_comment(v_rest).trim();
    if matches!(trimmed, "|" | "|-" | "|+" | ">" | ">-" | ">+") {
        let fold = trimmed.starts_with('>');
        let mut parts = Vec::new();
        let mut block_indent: Option<usize> = None;
        while *idx < lines.len() && lines[*idx].indent > parent_indent {
            let b_line = &lines[*idx];
            let base = *block_indent.get_or_insert(b_line.indent);
            let extra = b_line.indent.saturating_sub(base);
            parts.push(format!("{}{}", " ".repeat(extra), b_line.content));
            *idx += 1;
        }
        let joined = if fold { parts.join(" ") } else { parts.join("\n") };
        return Ok(YamlVal::Scalar(joined));
    }
    if trimmed.is_empty() {
        if *idx < lines.len() && lines[*idx].indent > parent_indent {
            let child_indent = lines[*idx].indent;
            return parse_node(lines, idx, child_indent, depth + 1);
        }
        return Ok(YamlVal::Scalar(String::new()));
    }
    parse_inline_value(line_num, v_rest)
}

fn check_depth(line: usize, depth: usize) -> Result<(), SchemeError> {
    if depth > super::super::MAX_NESTING {
        return yaml_err(line, "YAML nesting exceeds maximum depth");
    }
    Ok(())
}

fn map_key(line: usize, raw: &str) -> Result<String, SchemeError> {
    if raw.trim() == "<<" {
        return yaml_err(line, "unsupported YAML merge key");
    }
    unquote_scalar(line, raw)
}

fn split_key_value(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match in_quote {
            Some(q) if b == b'\\' && q == b'"' => i += 1,
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b':' && (i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t') => {
                let key = s[..i].trim();
                if !key.is_empty() {
                    return Some((key, s[i + 1..].trim_start()));
                }
            }
            None => {}
        }
        i += 1;
    }
    None
}

fn strip_inline_comment(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match in_quote {
            Some(q) if b == b'\\' && q == b'"' => i += 1,
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) => return s[..i].trim_end(),
            None => {}
        }
        i += 1;
    }
    s.trim_end()
}

fn parse_inline_value(line: usize, raw: &str) -> Result<YamlVal, SchemeError> {
    let s = strip_inline_comment(raw).trim();
    if s.starts_with('[') {
        let Some(inner) = s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) else {
            return yaml_err(line, "unclosed flow sequence '[...]'");
        };
        let mut items = Vec::new();
        for piece in split_flow_items(inner) {
            let p = piece.trim();
            if !p.is_empty() {
                items.push((line, YamlVal::Scalar(unquote_scalar(line, p)?)));
            }
        }
        return Ok(YamlVal::Seq(items));
    }
    if s == "{}" {
        return Ok(YamlVal::Map(Vec::new()));
    }
    Ok(YamlVal::Scalar(unquote_scalar(line, s)?))
}

fn split_flow_items(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut in_quote: Option<u8> = None;
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match in_quote {
            Some(q) if b == b'\\' && q == b'"' => i += 1,
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b',' => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            None => {}
        }
        i += 1;
    }
    out.push(&s[start..]);
    out
}

fn unquote_scalar(line: usize, s: &str) -> Result<String, SchemeError> {
    let t = s.trim();
    if let Some(inner) = t.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('u') => {
                        let hex: String = chars.by_ref().take(4).collect();
                        let ch = (hex.len() == 4 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                            .then(|| u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32))
                            .flatten()
                            .ok_or_else(|| SchemeError::ParseError {
                                format: SchemeFormat::OssieYaml,
                                line,
                                detail: format!("invalid unicode escape '\\u{hex}'"),
                            })?;
                        out.push(ch);
                    }
                    Some(other) => return yaml_err(line, format!("unsupported YAML escape '\\{other}'")),
                    None => return yaml_err(line, "unterminated YAML string escape"),
                }
            } else {
                out.push(c);
            }
        }
        return Ok(out);
    }
    if let Some(inner) = t.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Ok(inner.replace("''", "'"));
    }
    if t.starts_with(['&', '*']) {
        return yaml_err(line, "unsupported YAML anchor or alias");
    }
    if t.starts_with(['{', '[']) {
        return yaml_err(line, "unsupported YAML flow collection in scalar position");
    }
    Ok(t.to_owned())
}
