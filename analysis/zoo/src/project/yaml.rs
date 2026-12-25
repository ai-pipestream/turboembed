//! Strict zero-dependency YAML parser and canonical writer for
//! `turbo-zoo.yaml`.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::error::ZooError;
use crate::fetch::write_atomic;
use crate::index::{ArtifactId, ArtifactRef};

/// Default project manifest file name.
pub const PROJECT_FILE: &str = "turbo-zoo.yaml";

/// The only `zoo_project_version` this build reads and writes.
pub const PROJECT_VERSION: u32 = 1;

/// Desired artifact references declared in `turbo-zoo.yaml`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Project {
    artifacts: Vec<ArtifactRef>,
}

impl Project {
    /// Empty project manifest with no requested artifacts.
    pub fn new() -> Self {
        Project { artifacts: Vec::new() }
    }

    /// Builds a validated [`Project`] from `artifacts`, rejecting duplicate
    /// [`ArtifactId`] entries.
    pub fn from_refs(artifacts: Vec<ArtifactRef>) -> Result<Self, ZooError> {
        let mut ids = BTreeSet::new();
        for r in &artifacts {
            if !ids.insert(r.id.clone()) {
                return Err(ZooError::Project(format!("duplicate artifact id {}", r.id)));
            }
        }
        Ok(Project { artifacts })
    }

    /// Requested artifact references in manifest order.
    pub fn artifacts(&self) -> &[ArtifactRef] {
        &self.artifacts
    }

    /// Looks up the requested [`ArtifactRef`] for `id`, if listed.
    pub fn get(&self, id: &ArtifactId) -> Option<&ArtifactRef> {
        self.artifacts.iter().find(|r| &r.id == id)
    }

    /// Inserts `reference`, or updates the selector of the existing entry
    /// with the same [`ArtifactId`] in place. Returns `true` when newly added.
    pub fn set(&mut self, reference: ArtifactRef) -> bool {
        if let Some(existing) = self.artifacts.iter_mut().find(|r| r.id == reference.id) {
            *existing = reference;
            false
        } else {
            self.artifacts.push(reference);
            true
        }
    }

    /// Parses and validates a `turbo-zoo.yaml` byte slice.
    pub fn parse(bytes: &[u8]) -> Result<Self, ZooError> {
        let text = std::str::from_utf8(bytes).map_err(|e| ZooError::Project(format!("invalid UTF-8: {e}")))?;
        if text.starts_with('\u{feff}') {
            return Err(ZooError::Project("UTF-8 BOM is not allowed".into()));
        }
        parse_yaml(text)
    }

    /// Reads and parses `path`, returning a clear message if `path` is absent.
    pub fn load(path: &Path) -> Result<Self, ZooError> {
        match fs::read(path) {
            Ok(bytes) => Self::parse(&bytes).map_err(|e| match e {
                ZooError::Project(m) => ZooError::Project(format!("{}: {m}", path.display())),
                other => other,
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Err(ZooError::Project(format!("{}: not found; run `turbo-zoo init` first", path.display())))
            }
            Err(e) => Err(ZooError::Io { path: path.to_path_buf(), message: e.to_string() }),
        }
    }

    /// Writes canonical `turbo-zoo.yaml` to `path` atomically.
    pub fn save(&self, path: &Path) -> Result<(), ZooError> {
        write_atomic(path, self.to_canonical_yaml().as_bytes())
    }

    /// Renders canonical deterministic `turbo-zoo.yaml` ending with `\n`.
    pub fn to_canonical_yaml(&self) -> String {
        let mut out = format!("zoo_project_version: {PROJECT_VERSION}\n");
        if self.artifacts.is_empty() {
            out.push_str("artifacts: []\n");
            return out;
        }
        out.push_str("artifacts:\n");
        for r in &self.artifacts {
            let rendered = r.to_string();
            out.push_str("  - ");
            out.push_str(&format_scalar(&rendered));
            out.push('\n');
        }
        out
    }
}

fn format_scalar(s: &str) -> String {
    let needs_quotes = s.contains(": ")
        || s.ends_with(':')
        || s.contains(" #")
        || s.starts_with([
            '-', '?', ':', '[', ']', '{', '}', ',', '&', '*', '#', '!', '|', '>', '\'', '"', '%', '@', '`',
        ])
        || s.contains(['\'', '"', '[', ']', '{', '}']);
    if !needs_quotes {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        if matches!(ch, '\\' | '"') {
            out.push('\\');
        }
        out.push(ch);
    }
    out.push('"');
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ListState {
    Outside,
    InlineEmpty,
    Block { indent: Option<usize> },
}

fn parse_yaml(text: &str) -> Result<Project, ZooError> {
    let mut version: Option<u32> = None;
    let mut saw_artifacts = false;
    let mut list_state = ListState::Outside;
    let mut artifacts = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for (idx, raw_line) in text.split('\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        check_line_chars(line_no, line)?;
        let stripped = strip_comment(line_no, line)?;
        let trimmed_end = stripped.trim_end_matches(' ');
        if trimmed_end.is_empty() {
            continue;
        }
        let indent = trimmed_end.len() - trimmed_end.trim_start_matches(' ').len();
        let content = &trimmed_end[indent..];

        if content.starts_with('-') && list_state == ListState::InlineEmpty {
            return Err(line_err(line_no, "cannot add `- <ref>` items after `artifacts: []`"));
        }
        if content.starts_with('-') && matches!(list_state, ListState::Block { .. }) {
            let ListState::Block { indent: ref mut expected } = list_state else { unreachable!() };
            match *expected {
                None => *expected = Some(indent),
                Some(want) if want != indent => {
                    return Err(line_err(
                        line_no,
                        format!("inconsistent list indentation ({indent} spaces, expected {want})"),
                    ));
                }
                Some(_) => {}
            }
            let item = parse_list_item(line_no, content)?;
            if !seen_ids.insert(item.id.clone()) {
                return Err(line_err(line_no, format!("duplicate artifact id {}", item.id)));
            }
            artifacts.push(item);
            continue;
        }

        if indent != 0 {
            return Err(line_err(line_no, "unexpected indentation"));
        }
        list_state = ListState::Outside;

        let Some((key, rest)) = content.split_once(':') else {
            return Err(line_err(line_no, "expected `key: value`"));
        };
        let key = key.trim_end_matches(' ');
        if !rest.is_empty() && !rest.starts_with(' ') {
            return Err(line_err(line_no, "missing space after `:`"));
        }
        let val = rest.trim_matches(' ');
        match key {
            "zoo_project_version" => {
                if version.is_some() {
                    return Err(line_err(line_no, "duplicate `zoo_project_version`"));
                }
                if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(line_err(line_no, format!("zoo_project_version {val:?} is not a positive integer")));
                }
                let parsed: u32 =
                    val.parse().map_err(|_| line_err(line_no, format!("zoo_project_version {val:?} overflows u32")))?;
                if parsed != PROJECT_VERSION {
                    return Err(line_err(
                        line_no,
                        format!("zoo_project_version {parsed} is not supported (expected {PROJECT_VERSION})"),
                    ));
                }
                version = Some(parsed);
            }
            "artifacts" => {
                if saw_artifacts {
                    return Err(line_err(line_no, "duplicate `artifacts`"));
                }
                saw_artifacts = true;
                if val.is_empty() {
                    list_state = ListState::Block { indent: None };
                } else if val == "[]" {
                    list_state = ListState::InlineEmpty;
                } else {
                    return Err(line_err(line_no, "`artifacts` must be `[]` or a block list of `- <ref>` items"));
                }
            }
            other => return Err(line_err(line_no, format!("unknown field {other:?}"))),
        }
    }

    if version.is_none() {
        return Err(ZooError::Project("missing `zoo_project_version`".into()));
    }
    if !saw_artifacts {
        return Err(ZooError::Project("missing `artifacts`".into()));
    }
    let _ = list_state == ListState::InlineEmpty;
    Ok(Project { artifacts })
}

fn check_line_chars(line_no: usize, line: &str) -> Result<(), ZooError> {
    for ch in line.chars() {
        if ch == '\t' {
            return Err(line_err(line_no, "tabs are not allowed in YAML; use spaces"));
        }
        if ch.is_control() {
            return Err(line_err(line_no, format!("control character U+{:04X} is not allowed", ch as u32)));
        }
    }
    Ok(())
}

/// Strips a YAML `#` comment outside single or double quotes. Per YAML 1.2,
/// `#` starts a comment only at column 0 or immediately after whitespace.
fn strip_comment(line_no: usize, line: &str) -> Result<&str, ZooError> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(b'\'') => {
                if b == b'\'' {
                    if bytes.get(i + 1) == Some(&b'\'') {
                        i += 2;
                        continue;
                    }
                    quote = None;
                }
            }
            Some(b'"') => {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    quote = None;
                }
            }
            None => {
                if b == b'\'' || b == b'"' {
                    quote = Some(b);
                } else if b == b'#' && (i == 0 || bytes[i - 1] == b' ') {
                    return Ok(&line[..i]);
                }
            }
            Some(_) => unreachable!(),
        }
        i += 1;
    }
    if let Some(q) = quote {
        return Err(line_err(line_no, format!("unterminated {} quote", char::from(q))));
    }
    Ok(line)
}

fn parse_list_item(line_no: usize, content: &str) -> Result<ArtifactRef, ZooError> {
    let Some(after_dash) = content.strip_prefix('-') else {
        return Err(line_err(line_no, "expected `- <ref>`"));
    };
    if after_dash.is_empty() || !after_dash.starts_with(' ') {
        return Err(line_err(line_no, "expected space and artifact reference after `-`"));
    }
    let item = after_dash.trim_matches(' ');
    if item.is_empty() {
        return Err(line_err(line_no, "empty list item in `artifacts`"));
    }
    let raw_scalar = if !item.starts_with(['\'', '"'])
        && let Some((k, v)) = item.split_once(':')
        && (v.is_empty() || v.starts_with(' '))
    {
        let key = k.trim_end_matches(' ');
        if key != "ref" {
            return Err(line_err(
                line_no,
                format!("unknown artifact item field {key:?} (expected `- <ref>` or `- ref: <ref>`)"),
            ));
        }
        let val = v.trim_matches(' ');
        if val.is_empty() {
            return Err(line_err(line_no, "missing artifact reference after `ref:`"));
        }
        parse_scalar(line_no, val)?
    } else {
        parse_scalar(line_no, item)?
    };

    raw_scalar.parse::<ArtifactRef>().map_err(|e| line_err(line_no, format!("invalid artifact reference: {e}")))
}

fn parse_scalar(line_no: usize, raw: &str) -> Result<String, ZooError> {
    if let Some(inner) = raw.strip_prefix('\'') {
        let Some(body) = inner.strip_suffix('\'') else {
            return Err(line_err(line_no, "unterminated single-quoted string"));
        };
        let mut out = String::with_capacity(body.len());
        let mut chars = body.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                } else {
                    return Err(line_err(line_no, "unexpected characters after closing single quote"));
                }
            } else {
                out.push(ch);
            }
        }
        return Ok(out);
    }
    if let Some(inner) = raw.strip_prefix('"') {
        let Some(body) = inner.strip_suffix('"') else {
            return Err(line_err(line_no, "unterminated double-quoted string"));
        };
        let mut out = String::with_capacity(body.len());
        let mut chars = body.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some(escaped @ ('\\' | '"' | '/')) => out.push(escaped),
                    Some(other) => return Err(line_err(line_no, format!("unsupported escape `\\{other}`"))),
                    None => return Err(line_err(line_no, "unterminated escape in double-quoted string")),
                }
            } else if ch == '"' {
                return Err(line_err(line_no, "unexpected characters after closing double quote"));
            } else {
                out.push(ch);
            }
        }
        return Ok(out);
    }
    if raw.starts_with(['[', '{']) || raw.contains(['\'', '"']) || raw.contains(": ") || raw.ends_with(':') {
        return Err(line_err(line_no, format!("malformed scalar {raw:?}")));
    }
    Ok(raw.to_owned())
}

fn line_err(line_no: usize, message: impl Into<String>) -> ZooError {
    ZooError::Project(format!("line {line_no}: {}", message.into()))
}
