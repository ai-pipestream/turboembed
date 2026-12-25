//! YAML frontmatter scanner and writer for Hugging Face model cards (`README.md`).

use std::fmt::Write as _;

use super::hf_card::HfEvalRow;
use super::markdown::ParsedCard;
use super::text::{MetricFinding, has_incomplete_data_caveat, is_metric_number};
use crate::index::{Artifact, Component, Kind};
use crate::licence::Licence;

/// Returns the byte offset in `markdown` immediately after any leading UTF-8
/// BOM and closed `--- ... ---` YAML frontmatter block, or `0` when absent.
/// A BOM is no part of the body's first line, with or without frontmatter.
pub(super) fn body_offset(markdown: &str) -> usize {
    let bom_len = markdown.len() - markdown.strip_prefix('\u{feff}').unwrap_or(markdown).len();
    frontmatter_bounds(markdown).map_or(bom_len, |(_, _, body_start)| body_start)
}

/// Whether `markdown` opens with a closed `--- ... ---` YAML frontmatter
/// block, after any UTF-8 BOM.
pub(super) fn opens_with_frontmatter(markdown: &str) -> bool {
    frontmatter_bounds(markdown).is_some()
}

fn frontmatter_bounds(markdown: &str) -> Option<(usize, usize, usize)> {
    let trimmed = markdown.strip_prefix('\u{feff}').unwrap_or(markdown);
    let bom_len = markdown.len() - trimmed.len();
    let after_open = trimmed.strip_prefix("---\n").or_else(|| trimmed.strip_prefix("---\r\n"))?;
    let open_len = trimmed.len() - after_open.len();
    let mut pos = 0usize;
    for line in after_open.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        if bare == "---" || bare == "..." {
            let yaml_start = bom_len + open_len;
            return Some((yaml_start, yaml_start + pos, yaml_start + pos + line.len()));
        }
        pos += line.len();
    }
    None
}

/// Extracts leading `--- ... ---` YAML frontmatter when present, populating
/// `card.frontmatter_datasets`, `card.frontmatter_metrics` and the caveat the
/// frontmatter notes, and returns the Markdown body.
pub(super) fn parse_frontmatter<'a>(markdown: &'a str, card: &mut ParsedCard) -> &'a str {
    let Some((yaml_start, yaml_end, body_start)) = frontmatter_bounds(markdown) else {
        return &markdown[body_offset(markdown)..];
    };
    let yaml = &markdown[yaml_start..yaml_end];
    scan_frontmatter_yaml(yaml, card);
    // A score quotes a scalar as read, so a caveat counts as read too.
    card.has_incomplete_data_caveat =
        has_incomplete_data_caveat(yaml) || has_incomplete_data_caveat(&without_yaml_escapes(yaml));
    &markdown[body_start..]
}

/// Reads the `datasets:` and `model-index:` keys of a card's frontmatter.
/// This is no YAML parser: it knows the block layout the Hugging Face hub
/// and [`write_frontmatter`] write.
fn scan_frontmatter_yaml(yaml: &str, card: &mut ParsedCard) {
    let mut in_datasets = false;
    let mut model_index: Option<ModelIndex> = None;
    for raw_line in yaml.lines() {
        let line = without_yaml_comment(raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // A list under a top level key may start at the margin too.
        if !line.starts_with([' ', '-']) {
            card.frontmatter_metrics.extend(model_index.take().into_iter().flat_map(ModelIndex::finish));
            let datasets = trimmed.strip_prefix("datasets:").map(str::trim);
            in_datasets = datasets == Some("");
            model_index = trimmed.starts_with("model-index:").then(ModelIndex::default);
            if let Some(inline) = datasets.filter(|d| !d.is_empty()) {
                let names = inline.trim_matches(['[', ']']).split(',');
                card.frontmatter_datasets.extend(names.map(unquote_yaml).filter(|n| !n.is_empty()));
            }
        }
        if let Some(index) = &mut model_index {
            index.read(trimmed);
        } else if in_datasets && let Some(item) = trimmed.strip_prefix('-') {
            card.frontmatter_datasets.extend(Some(unquote_yaml(item)).filter(|n| !n.is_empty()));
        }
    }
    card.frontmatter_metrics.extend(model_index.into_iter().flat_map(ModelIndex::finish));
}

/// The block of a `model-index` result the scanner is in.
#[derive(Default, PartialEq)]
enum IndexBlock {
    #[default]
    Other,
    Dataset,
    Metrics,
}

/// The metrics of a `model-index`, read line by line.
#[derive(Default)]
struct ModelIndex {
    block: IndexBlock,
    dataset: Option<String>,
    split: Option<String>,
    metric: Option<String>,
    value: Option<String>,
    found: Vec<MetricFinding>,
}

impl ModelIndex {
    fn read(&mut self, trimmed: &str) {
        let entry = trimmed.strip_prefix('-').map(str::trim_start).unwrap_or(trimmed);
        if entry.starts_with("dataset:") {
            self.flush();
            (self.dataset, self.split) = (None, None);
            self.block = IndexBlock::Dataset;
            return;
        }
        if entry.starts_with("metrics:") {
            self.block = IndexBlock::Metrics;
            return;
        }
        if entry.starts_with("task:") || entry == "results:" {
            self.block = IndexBlock::Other;
            return;
        }
        if trimmed.starts_with('-') && self.block == IndexBlock::Metrics {
            self.flush();
        }
        let Some((key, value)) = entry.split_once(':') else { return };
        let (key, value) = (key.trim(), unquote_yaml(value));
        if value.is_empty() {
            return;
        }
        match (&self.block, key) {
            (IndexBlock::Dataset, "name" | "type") => _ = self.dataset.get_or_insert(value),
            (IndexBlock::Dataset, "split") => self.split = Some(value),
            (IndexBlock::Metrics, "name" | "type") => _ = self.metric.get_or_insert(value),
            (IndexBlock::Metrics, "value") if is_metric_number(&value) => self.value = Some(value),
            _ => {}
        }
    }

    /// Records the metric read so far, when it has a dataset and a value.
    fn flush(&mut self) {
        let (metric, value) = (self.metric.take(), self.value.take());
        if let (Some(eval_name), Some(metric), Some(value)) = (self.dataset.clone(), metric, value) {
            let split = self.split.clone();
            self.found.push(MetricFinding { head: None, eval_name, split, metric, value, baseline: None });
        }
    }

    fn finish(mut self) -> Vec<MetricFinding> {
        self.flush();
        self.found
    }
}

/// `line` without its trailing comment. A `#` starts one at the start of
/// the line or after white space, outside a quoted scalar (YAML 1.2, 6.6).
fn without_yaml_comment(line: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut before = ' ';
    let mut escaped = false;
    for (at, c) in line.char_indices() {
        match quote {
            Some('"') if escaped => escaped = false,
            Some('"') if c == '\\' => escaped = true,
            Some(open) if c == open => quote = None,
            Some(_) => {}
            None if c == '#' && before.is_whitespace() => return line[..at].trim_end(),
            None if matches!(c, '"' | '\'') && (before.is_whitespace() || matches!(before, '[' | ',')) => {
                quote = Some(c);
            }
            None => {}
        }
        before = c;
    }
    line.trim_end()
}

/// The text of a YAML scalar on one line, without its quotes and escapes.
fn unquote_yaml(s: &str) -> String {
    let s = s.trim();
    let inner = |q: char| s.strip_prefix(q).and_then(|rest| rest.strip_suffix(q));
    if let Some(quoted) = inner('"') {
        without_yaml_escapes(quoted)
    } else if let Some(quoted) = inner('\'') {
        quoted.replace("''", "'")
    } else {
        s.to_owned()
    }
}

/// `text`, from a double quoted YAML scalar, with its escapes read (YAML
/// 1.2, 5.7). An escaped line break joins the lines; any other escape for
/// white space or a control character is a blank, as a card shows it.
fn without_yaml_escapes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((plain, escape)) = rest.split_once('\\') {
        out.push_str(plain);
        let Some(c) = escape.chars().next() else {
            out.push('\\');
            return out;
        };
        rest = &escape[c.len_utf8()..];
        let digits = match c {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            _ => 0,
        };
        let hex = rest.get(..digits).filter(|hex| digits > 0 && hex.bytes().all(|b| b.is_ascii_hexdigit()));
        if let Some(read) = hex.and_then(|hex| u32::from_str_radix(hex, 16).ok()).and_then(char::from_u32) {
            out.push(if read.is_control() { ' ' } else { read });
            rest = &rest[digits..];
        } else if matches!(c, '\r' | '\n') {
            rest = rest.trim_start();
        } else {
            let blank = matches!(c, '0' | 'a' | 'b' | 't' | 'n' | 'v' | 'f' | 'r' | 'e' | 'N' | '_' | 'L' | 'P');
            out.push(if blank { ' ' } else { c });
        }
    }
    out.push_str(rest);
    out
}

pub(super) fn write_frontmatter(out: &mut String, artifact: &Artifact, eval_rows: &[HfEvalRow]) {
    let _ = writeln!(out, "---");
    let (hf_lic, custom_name) = hf_license_tag(artifact.license);
    let _ = writeln!(out, "license: {hf_lic}");
    if let Some(name) = custom_name {
        let _ = writeln!(out, "license_name: {name}\nlicense_link: {}", artifact.license_terms);
    }
    if let Some(lang) = &artifact.language {
        let tag = if lang.as_str() == "mul" { "multilingual" } else { lang.as_str() };
        let _ = writeln!(out, "language:\n  - {tag}");
    }
    if artifact.kind != Kind::Dataset {
        let _ = writeln!(out, "library_name: turboembed");
    }
    if let Some(pipeline) = artifact.component.and_then(hf_pipeline_tag) {
        let _ = writeln!(out, "pipeline_tag: {pipeline}");
    }
    if !eval_rows.is_empty() {
        let task_type = artifact.component.and_then(hf_pipeline_tag).unwrap_or("text-classification");
        let _ = writeln!(out, "model-index:\n  - name: {}\n    results:", artifact.id);
        for row in eval_rows {
            let (ds, sp, mt) = (escape_yaml(&row.dataset), escape_yaml(&row.split), escape_yaml(&row.metric));
            let _ = writeln!(
                out,
                "      - task:\n          type: {task_type}\n        dataset:\n          name: \"{ds}\"\n          \
                 type: \"{ds}\"\n          split: \"{sp}\"\n        metrics:\n          - type: \"{mt}\"\n            \
                 value: {}",
                row.value
            );
        }
    }
    let _ = writeln!(out, "---\n");
}

fn hf_license_tag(lic: Licence) -> (&'static str, Option<&'static str>) {
    match lic {
        Licence::Apache2 => ("apache-2.0", None),
        Licence::Mit => ("mit", None),
        Licence::Bsd2 => ("bsd-2-clause", None),
        Licence::Bsd3 => ("bsd-3-clause", None),
        Licence::Cc0 => ("cc0-1.0", None),
        Licence::CcBy25 => ("cc-by-2.5", None),
        Licence::CcBy30 => ("cc-by-3.0", None),
        Licence::CcBy40 => ("cc-by-4.0", None),
        Licence::OdcBy10 => ("odc-by", None),
        Licence::Pddl10 => ("pddl", None),
        Licence::Lgpl21Only | Licence::Lgpl21OrLater => ("lgpl-2.1", None),
        Licence::Lgpl30Only | Licence::Lgpl30OrLater => ("lgpl-3.0", None),
        Licence::CcBySa30 => ("cc-by-sa-3.0", None),
        Licence::CcBySa40 => ("cc-by-sa-4.0", None),
        Licence::Odbl10 => ("odbl", None),
        Licence::Gpl20Only | Licence::Gpl20OrLater => ("gpl-2.0", None),
        Licence::Gpl30Only | Licence::Gpl30OrLater => ("gpl-3.0", None),
        Licence::CcByNc40 => ("cc-by-nc-4.0", None),
        Licence::CcByNcSa30 => ("cc-by-nc-sa-3.0", None),
        Licence::CcByNcSa40 => ("cc-by-nc-sa-4.0", None),
        other => ("other", Some(other.spdx())),
    }
}

const fn hf_pipeline_tag(component: Component) -> Option<&'static str> {
    match component {
        Component::DenseEncoder | Component::SparseEncoder | Component::LateInteractionEncoder => {
            Some("feature-extraction")
        }
        Component::Reranker
        | Component::LanguageDetector
        | Component::DocumentCategorizer
        | Component::AspectSentiment => Some("text-classification"),
        Component::ZeroShotCategorizer => Some("zero-shot-classification"),
        Component::ExtractiveQa => Some("question-answering"),
        Component::Pos
        | Component::Lemmatizer
        | Component::NameFinder
        | Component::Chunker
        | Component::EntityExtractor
        | Component::SchemaExtractor
        | Component::PiiDetector
        | Component::DependencyParser
        | Component::Parser
        | Component::CoreferenceResolver
        | Component::RelationExtractor
        | Component::SentenceDetector
        | Component::Tokenizer => Some("token-classification"),
    }
}

/// `s` as the inside of a double quoted YAML scalar on one line.
fn escape_yaml(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").split(char::is_control).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_comment_starts_at_a_hash_outside_quotes() {
        for (line, want) in [
            ("# note", ""),
            ("name: a # b", "name: a"),
            ("name: \"WNUT #17\" # b", "name: \"WNUT #17\""),
            (r#"name: "a \" # b" # c"#, r#"name: "a \" # b""#),
            ("name: 'a # b'", "name: 'a # b'"),
            ("name: C# corpus", "name: C# corpus"),
            ("name: don't # b", "name: don't"),
        ] {
            assert_eq!(without_yaml_comment(line), want, "{line}");
        }
    }

    #[test]
    fn a_quoted_scalar_reads_back_as_written() {
        for name in ["WNUT #17", r#"the "gold" set"#, r"back\slash", "it's"] {
            assert_eq!(unquote_yaml(&format!(" \"{}\"", escape_yaml(name))), name);
        }
        assert_eq!(unquote_yaml(&format!("\"{}\"", escape_yaml("two\nlines"))), "two lines");
        assert_eq!(unquote_yaml("'it''s'"), "it's");
    }

    #[test]
    fn yaml_escapes_are_read() {
        for (text, want) in [
            (r"source\x20is", "source is"),
            (r"\u0073ource \U00000069s", "source is"),
            (r"source\ is\tun\_known", "source is un known"),
            ("un\\\n    confirmed", "unconfirmed"),
            (r#"C:\\x20 \"a\" \/"#, r#"C:\x20 "a" /"#),
            (r"\xZZ \ud83d \x+1", "xZZ ud83d x+1"),
            (r"tail\", r"tail\"),
        ] {
            assert_eq!(without_yaml_escapes(text), want, "{text}");
        }
    }
}
