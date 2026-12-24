//! YAML frontmatter scanner for Hugging Face model cards (`README.md`).

use super::markdown::ParsedCard;
use super::text::{MetricFinding, is_metric_number};

/// Extracts leading `--- ... ---` YAML frontmatter when present, populating
/// `card.frontmatter_datasets` and `card.metrics`, and returns the Markdown body.
pub(super) fn parse_frontmatter<'a>(markdown: &'a str, card: &mut ParsedCard) -> &'a str {
    let trimmed = markdown.strip_prefix('\u{feff}').unwrap_or(markdown);
    let Some(after_open) = trimmed.strip_prefix("---\n").or_else(|| trimmed.strip_prefix("---\r\n")) else {
        return markdown;
    };
    let mut end_offset = None;
    let mut pos = 0usize;
    for line in after_open.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        if bare == "---" || bare == "..." {
            end_offset = Some((pos, pos + line.len()));
            break;
        }
        pos += line.len();
    }
    let Some((yaml_end, body_start)) = end_offset else {
        return markdown;
    };
    scan_frontmatter_yaml(&after_open[..yaml_end], card);
    &after_open[body_start..]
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
