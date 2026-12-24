//! Structural parser for Hugging Face model card Markdown (`README.md`).

use super::frontmatter::parse_frontmatter;
use super::strip::{strip_html_comments_inline, strip_rendered_score_section};
use super::text::{
    MetricFinding, clean_number_token, contains_pinned_digest, find_hardware_device, find_hardware_measurement,
    find_named_eval, has_iso_date, is_metric_number, is_metric_token, normalize_words, parse_atx_heading,
    scan_prose_metric, update_fence,
};

pub(super) const MANIFEST_REF_PREFIX: &str = "- Pinned manifest parity reference:";
pub(super) const MANIFEST_PROV_PREFIX: &str = "- Manifest head provenance receipt:";
pub(super) const VERIFIED_GATE_PREFIX: &str = "- Verified evaluation gate receipt:";
pub(super) const MANIFEST_BACKENDS_PREFIX: &str = "- Declared manifest hardware backends:";

/// Evidence extracted from a model card's YAML frontmatter and Markdown body
/// after removing any rendered score summary section.
#[derive(Debug, Default)]
pub(super) struct ParsedCard {
    pub metrics: Vec<MetricFinding>,
    pub has_unpaired_metric: bool,
    pub frontmatter_datasets: Vec<String>,
    pub has_training_data_section: bool,
    pub has_incomplete_data_caveat: bool,
    pub receipt_links: Vec<String>,
    pub receipt_has_digest: bool,
    pub has_manifest_reference: bool,
    pub has_manifest_head_provenance: bool,
    pub has_verified_gate_receipt: bool,
    pub manifest_backends: Vec<String>,
    pub hardware_measured: Option<String>,
    pub hardware_declared: Option<String>,
    pub revision_note: Option<String>,
}

impl ParsedCard {
    pub fn parse(raw_markdown: &str, known_datasets: &[&str]) -> Self {
        let cleaned = strip_rendered_score_section(raw_markdown);
        let mut card = ParsedCard::default();
        let body = parse_frontmatter(&cleaned, &mut card);
        let frontmatter_metrics = std::mem::take(&mut card.metrics);
        let fm_owned = card.frontmatter_datasets.clone();
        let mut all_datasets: Vec<&str> = known_datasets.to_vec();
        all_datasets.extend(fm_owned.iter().map(String::as_str));
        parse_markdown_body(body, &all_datasets, &mut card);
        card.metrics.extend(frontmatter_metrics);
        card
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SectionKind {
    Other,
    Files,
    Evaluation,
    TrainingData,
    Receipts,
    Hardware,
    RevisionNotes,
}

fn classify_heading(title: &str) -> SectionKind {
    let clean = strip_html_comments_inline(title);
    let norm = normalize_words(&clean);
    if matches!(
        norm.as_str(),
        "files"
            | "artifact files"
            | "bundle files"
            | "indexed files"
            | "manifest files"
            | "file manifest"
            | "file digests"
            | "checksums"
    ) {
        SectionKind::Files
    } else if matches!(
        norm.as_str(),
        "revision notes" | "revisions" | "revision history" | "changelog" | "release notes" | "version history"
    ) {
        SectionKind::RevisionNotes
    } else if norm.contains("hardware")
        || norm.contains("device")
        || norm.contains("throughput")
        || norm.contains("latency")
    {
        SectionKind::Hardware
    } else if norm.contains("receipt") || norm.contains("gate record") || norm == "reproducibility" {
        SectionKind::Receipts
    } else if matches!(norm.as_str(), "training data" | "training corpus" | "training datasets") {
        SectionKind::TrainingData
    } else if norm.contains("evaluation") || norm.contains("metric") || norm.contains("benchmark") || norm == "results"
    {
        SectionKind::Evaluation
    } else {
        SectionKind::Other
    }
}

fn parse_markdown_body(body: &str, known_datasets: &[&str], card: &mut ParsedCard) {
    let mut fence: Option<(u8, usize)> = None;
    let mut section = SectionKind::Other;
    let mut section_eval_hint: Option<String> = None;
    let mut table_lines: Vec<&str> = Vec::new();

    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        update_fence(&mut fence, raw_line);
        if fence.is_some() {
            flush_table(&mut table_lines, section, section_eval_hint.as_deref(), known_datasets, card);
            continue;
        }
        if let Some((_, title)) = parse_atx_heading(raw_line) {
            flush_table(&mut table_lines, section, section_eval_hint.as_deref(), known_datasets, card);
            section = classify_heading(title);
            section_eval_hint =
                if section == SectionKind::Files { None } else { find_named_eval(title, known_datasets) };
            continue;
        }
        if section == SectionKind::Files {
            continue;
        }
        if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() > 2 {
            table_lines.push(trimmed);
            continue;
        }
        flush_table(&mut table_lines, section, section_eval_hint.as_deref(), known_datasets, card);
        if !trimmed.is_empty() {
            inspect_content_line(trimmed, section, &mut section_eval_hint, known_datasets, card);
        }
    }
    flush_table(&mut table_lines, section, section_eval_hint.as_deref(), known_datasets, card);
}

fn flush_table(
    lines: &mut Vec<&str>,
    section: SectionKind,
    hint: Option<&str>,
    known_datasets: &[&str],
    card: &mut ParsedCard,
) {
    if section != SectionKind::Files && lines.len() >= 3 {
        inspect_pipe_table(lines, section, hint, known_datasets, card);
    }
    lines.clear();
}

fn is_rendered_overview_bullet(line: &str) -> bool {
    [
        "- **Zoo ID**:",
        "- **Version**:",
        "- **Kind / Format**:",
        "- **Component**:",
        "- **Licence Class**:",
        "- **Artifact licence**:",
        "- **Computed class**:",
    ]
    .iter()
    .any(|prefix| line.starts_with(prefix))
}

fn inspect_content_line(
    line: &str,
    section: SectionKind,
    section_eval_hint: &mut Option<String>,
    known_datasets: &[&str],
    card: &mut ParsedCard,
) {
    if is_rendered_overview_bullet(line)
        || line.starts_with("- Compiled target artifact:")
        || line.starts_with("- Declared device tier:")
    {
        return;
    }
    if line.starts_with(MANIFEST_REF_PREFIX) {
        card.has_manifest_reference = true;
        return;
    }
    if line.starts_with(MANIFEST_PROV_PREFIX) && contains_pinned_digest(line) {
        card.has_manifest_head_provenance = true;
        return;
    }
    if line.starts_with(VERIFIED_GATE_PREFIX) && contains_pinned_digest(line) {
        card.has_verified_gate_receipt = true;
        return;
    }
    if let Some(rest) = line.strip_prefix(MANIFEST_BACKENDS_PREFIX) {
        for item in rest.trim().trim_matches('`').split(',') {
            let clean = item.trim().trim_matches('`');
            if !clean.is_empty() && !card.manifest_backends.iter().any(|e| e == clean) {
                card.manifest_backends.push(clean.to_owned());
            }
        }
        return;
    }

    let lower = line.to_ascii_lowercase();
    if lower.contains("does not enumerate")
        || lower.contains("source is unconfirmed")
        || lower.contains("states no source")
    {
        card.has_incomplete_data_caveat = true;
    }
    if section_eval_hint.is_none() {
        *section_eval_hint = find_named_eval(line, known_datasets);
    }
    let (found_metric, unpaired) = scan_prose_metric(line, known_datasets);
    if let Some(m) = found_metric {
        card.metrics.push(m);
    } else if unpaired {
        if let Some(eval_name) = section_eval_hint.clone() {
            let ds = [eval_name.as_str()];
            if let Some(mut m) = scan_prose_metric(&format!("{eval_name}: {line}"), &ds).0 {
                m.eval_name = eval_name;
                card.metrics.push(m);
            }
        } else {
            card.has_unpaired_metric = true;
        }
    }

    scan_receipt_references(line, card);
    scan_hardware_line(line, card);

    if section == SectionKind::TrainingData && is_substantive_line(line) && has_licence_mention(line) {
        card.has_training_data_section = true;
    }
    if section == SectionKind::RevisionNotes && card.revision_note.is_none() && is_valid_revision_note(line) {
        card.revision_note = Some(clean_bullet(line).to_owned());
    }
}

fn inspect_pipe_table(
    lines: &[&str],
    section: SectionKind,
    section_hint: Option<&str>,
    known_datasets: &[&str],
    card: &mut ParsedCard,
) {
    if !is_separator_row(lines[1]) {
        return;
    }
    let headers = split_pipe_row(lines[0]);
    let head_col = headers.iter().position(|h| normalize_words(h) == "head");
    let eval_col = headers.iter().position(|h| {
        matches!(
            normalize_words(h).as_str(),
            "dataset" | "corpus" | "benchmark" | "eval" | "evaluation" | "split" | "treebank" | "task"
        )
    });
    let split_col = headers.iter().position(|h| normalize_words(h) == "split").filter(|&i| Some(i) != eval_col);
    let metric_name_col = headers.iter().position(|h| normalize_words(h) == "metric");
    let value_col = headers
        .iter()
        .position(|h| matches!(normalize_words(h).as_str(), "score" | "value" | "test" | "test score" | "result"));
    let baseline_col = headers.iter().position(|h| normalize_words(h) == "baseline");
    let direct_metric_cols: Vec<(usize, String)> = headers
        .iter()
        .enumerate()
        .filter_map(|(idx, h)| {
            let token = h.split_whitespace().next().unwrap_or("");
            is_metric_token(token).then(|| (idx, token.to_owned()))
        })
        .collect();

    for &row_raw in &lines[2..] {
        scan_receipt_references(row_raw, card);
        scan_hardware_line(row_raw, card);
        let cells = split_pipe_row(row_raw);
        if cells.is_empty() {
            continue;
        }
        if section == SectionKind::RevisionNotes && card.revision_note.is_none() {
            let joined = cells.join(": ");
            if is_valid_revision_note(&joined) {
                card.revision_note = Some(joined);
            }
        }
        if section == SectionKind::TrainingData
            && cells.iter().any(|c| !is_placeholder_cell(c))
            && cells.iter().any(|c| has_licence_mention(c))
        {
            card.has_training_data_section = true;
        }
        let row_head = head_col.and_then(|i| cells.get(i).copied()).filter(|c| !is_placeholder_cell(c));
        let row_split = split_col.and_then(|i| cells.get(i).copied()).filter(|c| !is_placeholder_cell(c));
        let row_baseline =
            baseline_col.and_then(|i| cells.get(i).copied()).map(clean_number_token).filter(|v| is_metric_number(v));
        let row_eval = eval_col
            .and_then(|i| cells.get(i).copied())
            .filter(|c| !is_placeholder_cell(c))
            .map(str::to_owned)
            .or_else(|| find_named_eval(row_raw, known_datasets))
            .or_else(|| section_hint.map(str::to_owned));
        let ctx =
            RowMetricContext { head: row_head, eval: row_eval.as_deref(), split: row_split, baseline: row_baseline };

        for &(col_idx, ref metric_name) in &direct_metric_cols {
            if let Some(&val_raw) = cells.get(col_idx) {
                record_table_metric(card, &ctx, metric_name, clean_number_token(val_raw));
            }
        }
        if let (Some(m_col), Some(v_col)) = (metric_name_col, value_col)
            && let (Some(&m_cell), Some(&v_cell)) = (cells.get(m_col), cells.get(v_col))
        {
            let m_tok = m_cell.trim_matches('`').trim();
            if is_metric_token(m_tok) {
                record_table_metric(card, &ctx, m_tok, clean_number_token(v_cell));
            }
        }
    }
}

struct RowMetricContext<'a> {
    head: Option<&'a str>,
    eval: Option<&'a str>,
    split: Option<&'a str>,
    baseline: Option<&'a str>,
}

fn record_table_metric(card: &mut ParsedCard, ctx: &RowMetricContext<'_>, metric: &str, value: &str) {
    if !is_metric_number(value) {
        return;
    }
    match ctx.eval {
        Some(eval_name) => card.metrics.push(MetricFinding {
            head: ctx.head.map(str::to_owned),
            eval_name: eval_name.to_owned(),
            split: ctx.split.map(str::to_owned),
            metric: metric.to_owned(),
            value: value.to_owned(),
            baseline: ctx.baseline.map(str::to_owned),
        }),
        None => card.has_unpaired_metric = true,
    }
}

fn split_pipe_row(line: &str) -> Vec<&str> {
    let inner = line.trim().strip_prefix('|').unwrap_or(line).strip_suffix('|').unwrap_or(line);
    inner.split('|').map(str::trim).collect()
}

fn is_separator_row(line: &str) -> bool {
    let cells = split_pipe_row(line);
    !cells.is_empty()
        && cells.iter().all(|c| {
            let s = c.trim_matches(':');
            s.len() >= 3 && s.bytes().all(|b| b == b'-')
        })
}

fn is_placeholder_cell(cell: &str) -> bool {
    let norm = normalize_words(cell);
    norm.is_empty() || matches!(norm.as_str(), "none" | "n a" | "na" | "tbd" | "todo" | "unknown" | "missing")
}

fn scan_receipt_references(line: &str, card: &mut ParsedCard) {
    let lower = line.to_ascii_lowercase();
    if lower.contains("no evaluation receipt") || lower.contains("no receipt") || lower.contains("not linked") {
        return;
    }
    for token in extract_paths_and_urls(line) {
        if is_eval_receipt_target(token) {
            if !card.receipt_links.iter().any(|existing| existing == token) {
                card.receipt_links.push(token.to_owned());
            }
            if contains_pinned_digest(line) || contains_pinned_digest(token) {
                card.receipt_has_digest = true;
            }
        }
    }
}

fn is_eval_receipt_target(token: &str) -> bool {
    let clean = token.split(['?', '#']).next().unwrap_or(token).trim_matches(['`', '"', '\'', '(', ')', ',', ';']);
    let lower = clean.to_ascii_lowercase();
    if lower.ends_with("receipt.json")
        || lower.ends_with("gate.json")
        || lower.ends_with("card.json")
        || lower.ends_with("summary.json")
        || lower.ends_with("reference/reference.safetensors")
        || lower.ends_with("reference.safetensors")
    {
        return true;
    }
    (lower.contains("records/") && lower.ends_with(".json") && !lower.contains("benchmarks/records/"))
        || (lower.starts_with("https://")
            && lower.ends_with(".json")
            && (lower.contains("/records/")
                || lower.contains("receipt")
                || lower.contains("gate")
                || lower.contains("eval")))
}

fn scan_hardware_line(line: &str, card: &mut ParsedCard) {
    let lower = line.to_ascii_lowercase();
    if lower.contains("no hardware") || lower.contains("not recorded") || lower.contains("unmeasured") {
        return;
    }
    for token in extract_paths_and_urls(line) {
        let t_lower = token.to_ascii_lowercase();
        if (t_lower.contains("benchmarks/records/") || t_lower.contains("benchmarks/ranges/"))
            && t_lower.ends_with(".json")
        {
            card.hardware_measured = Some(format!("hardware benchmark record {token}"));
            return;
        }
    }
    let Some(device) = find_hardware_device(&lower) else {
        return;
    };
    if let Some(unit) = find_hardware_measurement(&lower) {
        if card.hardware_measured.is_none() {
            card.hardware_measured = Some(format!("{device} ({unit})"));
        }
    } else if card.hardware_declared.is_none() && (lower.contains(".hef") || lower.contains("openvino")) {
        card.hardware_declared = Some(format!("{device} compiled target"));
    }
}

fn extract_paths_and_urls(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for piece in line.split('`').skip(1).step_by(2) {
        if !piece.trim().is_empty() {
            out.push(piece.trim());
        }
    }
    let mut rest = line;
    while let Some(at) = rest.find("](") {
        let after = &rest[at + 2..];
        let Some(end) = after.find([')', ' ', '\t']) else {
            break;
        };
        let target = after[..end].trim_matches(['<', '>']);
        if !target.is_empty() {
            out.push(target);
        }
        rest = &after[end..];
    }
    for word in line.split_whitespace() {
        let clean = word.trim_matches(['(', ')', '[', ']', '<', '>', '"', '\'', ',', ';']);
        if clean.starts_with("https://") || clean.ends_with(".json") || clean.ends_with(".safetensors") {
            out.push(clean);
        }
    }
    out
}

fn has_licence_mention(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    [
        "apache",
        "mit",
        "bsd",
        "cc-by",
        "cc by",
        "cc0",
        "odc-by",
        "odbl",
        "lgpl",
        "gpl",
        "pddl",
        "publicdomain",
        "restrictedpublic",
    ]
    .iter()
    .any(|k| lower.contains(k))
}

fn clean_bullet(line: &str) -> &str {
    line.trim().trim_start_matches(['-', '*', '+']).trim()
}

fn is_substantive_line(line: &str) -> bool {
    let clean = clean_bullet(line);
    clean.len() >= 12 && !is_placeholder_cell(clean)
}

fn is_valid_revision_note(line: &str) -> bool {
    let clean = clean_bullet(line);
    if clean.len() < 12 || is_placeholder_cell(clean) {
        return false;
    }
    let lower = clean.to_ascii_lowercase();
    if lower.starts_with("no revision") || lower.starts_with("not revised") || lower.starts_with("none ") {
        return false;
    }
    has_iso_date(clean)
        || contains_pinned_digest(clean)
        || ["v1", "v2", "v0", "version ", "revision ", "release "].iter().any(|k| lower.contains(k))
}
