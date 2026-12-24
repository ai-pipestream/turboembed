//! YAML frontmatter scanner and writer for Hugging Face model cards (`README.md`).

use std::fmt::Write as _;

use super::hf_card::HfEvalRow;
use super::markdown::ParsedCard;
use super::text::{MetricFinding, is_metric_number};
use crate::index::{Artifact, Component, Kind};
use crate::licence::Licence;

/// Returns the byte offset in `markdown` immediately after any leading UTF-8
/// BOM and closed `--- ... ---` YAML frontmatter block, or `0` when absent.
pub(super) fn body_offset(markdown: &str) -> usize {
    frontmatter_bounds(markdown).map_or(0, |(_, _, body_start)| body_start)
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
/// `card.frontmatter_datasets` and `card.metrics`, and returns the Markdown body.
pub(super) fn parse_frontmatter<'a>(markdown: &'a str, card: &mut ParsedCard) -> &'a str {
    let Some((yaml_start, yaml_end, body_start)) = frontmatter_bounds(markdown) else {
        return markdown;
    };
    scan_frontmatter_yaml(&markdown[yaml_start..yaml_end], card);
    &markdown[body_start..]
}

fn scan_frontmatter_yaml(yaml: &str, card: &mut ParsedCard) {
    let mut in_datasets = false;
    let mut in_model_index = false;
    let mut current_dataset: Option<String> = None;
    let mut current_split: Option<String> = None;
    let mut current_metric_type: Option<String> = None;
    let mut current_metric_val: Option<String> = None;
    let mut in_dataset_block = false;
    let mut in_metrics_block = false;

    for raw_line in yaml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim_end();
        if line.trim().is_empty() {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim();

        if indent == 0 {
            flush_metric(
                &current_dataset,
                &current_split,
                &mut current_metric_type,
                &mut current_metric_val,
                &mut card.metrics,
            );
            in_datasets = false;
            in_model_index = false;
            in_dataset_block = false;
            in_metrics_block = false;
            if let Some(rest) = trimmed.strip_prefix("datasets:") {
                let inline = rest.trim();
                if inline.is_empty() {
                    in_datasets = true;
                } else {
                    for item in inline.trim_matches(['[', ']']).split(',') {
                        let clean = unquote_yaml(item.trim());
                        if !clean.is_empty() {
                            card.frontmatter_datasets.push(clean.to_owned());
                        }
                    }
                }
            } else if trimmed.starts_with("model-index:") {
                in_model_index = true;
            }
            continue;
        }

        if in_datasets && let Some(item) = trimmed.strip_prefix('-') {
            let clean = unquote_yaml(item.trim());
            if !clean.is_empty() {
                card.frontmatter_datasets.push(clean.to_owned());
            }
            continue;
        }

        if !in_model_index {
            continue;
        }
        let entry = trimmed.strip_prefix('-').map(str::trim_start).unwrap_or(trimmed);
        if entry.starts_with("dataset:") {
            flush_metric(
                &current_dataset,
                &current_split,
                &mut current_metric_type,
                &mut current_metric_val,
                &mut card.metrics,
            );
            current_dataset = None;
            current_split = None;
            in_dataset_block = true;
            in_metrics_block = false;
            continue;
        }
        if entry.starts_with("metrics:") {
            in_dataset_block = false;
            in_metrics_block = true;
            continue;
        }
        if entry.starts_with("task:") || entry == "results:" {
            in_dataset_block = false;
            in_metrics_block = false;
            continue;
        }
        if trimmed.starts_with('-') && in_metrics_block {
            flush_metric(
                &current_dataset,
                &current_split,
                &mut current_metric_type,
                &mut current_metric_val,
                &mut card.metrics,
            );
        }
        if let Some((k, v)) = entry.split_once(':') {
            let key = k.trim();
            let val = unquote_yaml(v.trim());
            if in_dataset_block {
                if matches!(key, "name" | "type") && !val.is_empty() && current_dataset.is_none() {
                    current_dataset = Some(val.to_owned());
                } else if key == "split" && !val.is_empty() {
                    current_split = Some(val.to_owned());
                }
            } else if in_metrics_block {
                if matches!(key, "type" | "name") && !val.is_empty() && current_metric_type.is_none() {
                    current_metric_type = Some(val.to_owned());
                } else if key == "value" && is_metric_number(val) {
                    current_metric_val = Some(val.to_owned());
                }
            }
        }
    }
    flush_metric(
        &current_dataset,
        &current_split,
        &mut current_metric_type,
        &mut current_metric_val,
        &mut card.metrics,
    );
}

fn flush_metric(
    ds: &Option<String>,
    split: &Option<String>,
    m_type: &mut Option<String>,
    m_val: &mut Option<String>,
    out: &mut Vec<MetricFinding>,
) {
    if let (Some(eval_name), Some(metric), Some(value)) = (ds.as_ref(), m_type.take(), m_val.take()) {
        out.push(MetricFinding {
            head: None,
            eval_name: eval_name.clone(),
            split: split.clone(),
            metric,
            value,
            baseline: None,
        });
    } else {
        *m_type = None;
        *m_val = None;
    }
}

fn unquote_yaml(s: &str) -> &str {
    let trimmed = s.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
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

fn escape_yaml(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
