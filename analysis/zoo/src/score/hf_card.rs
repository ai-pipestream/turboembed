//! Canonical Hugging Face model card (`README.md`) renderer and idempotent
//! `## Card Quality Score` section updater.

use std::fmt::Write as _;

use super::bundle::{ManifestEvidence, RecipeEvidence};
use super::frontmatter::{body_offset, write_frontmatter};
use super::rendered::{EvidenceLine, INDEX_MARKER_END, INDEX_MARKER_START, index_text};
use super::strip::strip_rendered_score_section;
use super::structure::{LineKind, lines};
use super::text::{MetricFinding, parse_assembled_attribution_metrics, scan_prose_metric};
use super::{CardEvidence, CardQualityScore, SCORE_MARKER_END, SCORE_MARKER_START};
use crate::index::Artifact;
use crate::licence::{Licence, LocalOnlyReason, Policy};

/// One evaluation table row for a rendered Hugging Face model card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfEvalRow {
    pub head: Option<String>,
    pub dataset: String,
    pub split: String,
    pub metric: String,
    pub value: String,
    pub baseline: Option<String>,
}

/// One pinned evaluation receipt link or digest record for a Hugging Face card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfReceiptLink {
    pub label: String,
    pub path_or_url: String,
    pub sha256: Option<String>,
    pub commit: Option<String>,
}

/// One measured hardware execution row for a Hugging Face card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfHardwareRow {
    pub device: String,
    pub backend: String,
    pub precision: String,
    pub measurement: String,
    pub record: Option<String>,
}

/// One revision history entry for a Hugging Face card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRevisionNote {
    pub version_or_date: String,
    pub commit: Option<String>,
    pub note: String,
}

/// Additional verified records to render onto a Hugging Face model card.
#[derive(Debug, Clone, Default)]
pub struct HfCardOptions<'a> {
    pub evidence: CardEvidence<'a>,
    pub eval_rows: &'a [HfEvalRow],
    pub receipt_links: &'a [HfReceiptLink],
    pub hardware_rows: &'a [HfHardwareRow],
    pub revision_notes: &'a [HfRevisionNote],
}

/// Renders the standalone `## Card Quality Score` Markdown block for `score`.
pub fn render_score_section(score: &CardQualityScore) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{SCORE_MARKER_START}\n## Card Quality Score\n\n**{}/{}** (computed from index and card metadata; never \
         typed by hand)\n\n| Part | Score | Weight | Details |\n|---|---:|---:|---|",
        score.total, score.max
    );
    for p in &score.parts {
        let _ = writeln!(
            out,
            "| {} | {} / {} | {} | {} |",
            p.part.label(),
            p.earned,
            p.weight,
            p.weight,
            escape_score_detail(&p.detail)
        );
    }
    let _ = writeln!(out, "{SCORE_MARKER_END}");
    out
}

/// Computes `artifact`'s [`CardQualityScore`] against `existing_markdown`
/// (ignoring any prior score section) and returns the score alongside the
/// updated Markdown with `## Card Quality Score` inserted or replaced.
pub fn upsert_score_section(artifact: &Artifact, existing_markdown: &str) -> (CardQualityScore, String) {
    upsert_score_section_with(artifact, existing_markdown, &CardEvidence::default())
}

/// Computes `artifact`'s [`CardQualityScore`] against `existing_markdown` and
/// companion `evidence` (`manifest.json`, `card.json`, `gate.json`), ignoring
/// any prior score section, and inserts or replaces `## Card Quality Score`.
pub fn upsert_score_section_with(
    artifact: &Artifact,
    existing_markdown: &str,
    evidence: &CardEvidence<'_>,
) -> (CardQualityScore, String) {
    let stripped = strip_rendered_score_section(existing_markdown);
    let combined = CardEvidence { card_markdown: Some(&stripped), from_cache: false, ..*evidence };
    let score = artifact.card_quality_score_with(&combined);
    let block = render_score_section(&score);
    let merged = splice_score_block(&stripped, &block);
    (score, merged)
}

/// Renders a complete Hugging Face model card (`README.md`) for `artifact` and
/// `options`, computing [`CardQualityScore`] from the substantive card and
/// `options.evidence` before inserting `## Card Quality Score`.
pub fn render_hugging_face_card(artifact: &Artifact, options: &HfCardOptions<'_>) -> (CardQualityScore, String) {
    let manifest = options.evidence.manifest_json.map(ManifestEvidence::parse).unwrap_or_default();
    let recipe = RecipeEvidence::parse(options.evidence.card_json, options.evidence.gate_json);
    let recorded = recorded_eval_rows(options, &manifest, &recipe);
    let from_index = if recorded.is_empty() { index_eval_rows(artifact) } else { Vec::new() };

    let mut draft = String::new();
    write_frontmatter(&mut draft, artifact, if recorded.is_empty() { &from_index } else { &recorded });
    write_overview(&mut draft, artifact);
    if !recorded.is_empty() {
        let _ = writeln!(draft, "## Evaluation\n");
        write_evaluation_table(&mut draft, &recorded);
        let _ = writeln!(draft);
    } else if !from_index.is_empty() {
        let _ = writeln!(draft, "## Evaluation\n");
        write_index_block(&mut draft, |out| write_evaluation_table(out, &from_index));
    }
    write_licence_and_data_section(&mut draft, artifact);
    write_receipts_section(&mut draft, artifact, options, &manifest, &recipe);
    write_hardware_section(&mut draft, artifact, options, &manifest);
    write_revisions_section(&mut draft, artifact, options);
    write_files_section(&mut draft, artifact);

    let eval_evidence = CardEvidence { card_markdown: Some(&draft), from_cache: false, ..options.evidence };
    let score = artifact.card_quality_score_with(&eval_evidence);
    let block = render_score_section(&score);
    let full = splice_score_block(&draft, &block);
    (score, full)
}

/// Writes what `write` writes between the index markers, under the last
/// heading written; a heading of its own would end the block. The index entry
/// is scored itself, so a later scoring of the card skips the block.
fn write_index_block(out: &mut String, write: impl FnOnce(&mut String)) {
    let _ = writeln!(out, "{INDEX_MARKER_START}");
    write(out);
    let _ = writeln!(out, "{INDEX_MARKER_END}\n");
}

fn metric_to_eval_row(m: MetricFinding, default_split: &str) -> HfEvalRow {
    HfEvalRow {
        head: m.head,
        dataset: m.eval_name,
        split: m.split.unwrap_or_else(|| default_split.to_owned()),
        metric: m.metric,
        value: m.value,
        baseline: m.baseline,
    }
}

/// The metrics the caller or the bundle's own files recorded.
fn recorded_eval_rows(
    options: &HfCardOptions<'_>,
    manifest: &ManifestEvidence,
    recipe: &RecipeEvidence,
) -> Vec<HfEvalRow> {
    if !options.eval_rows.is_empty() {
        return options.eval_rows.to_vec();
    }
    if !manifest.metrics.is_empty() {
        return manifest.metrics.iter().cloned().map(|m| metric_to_eval_row(m, "test")).collect();
    }
    recipe.metric.iter().cloned().map(|m| metric_to_eval_row(m, "held-out")).collect()
}

/// The metrics the index entry's own text names.
fn index_eval_rows(artifact: &Artifact) -> Vec<HfEvalRow> {
    let known: Vec<&str> = artifact.trained_on.iter().map(|t| t.name.as_str()).collect();
    for text in [artifact.attribution.as_deref(), artifact.description.as_deref()].into_iter().flatten() {
        let parsed = parse_assembled_attribution_metrics(text);
        if !parsed.is_empty() {
            return parsed.into_iter().map(|m| metric_to_eval_row(m, "test")).collect();
        }
        if let Some(m) = scan_prose_metric(text, &known).0 {
            return vec![metric_to_eval_row(m, "held-out")];
        }
    }
    Vec::new()
}

fn write_overview(out: &mut String, a: &Artifact) {
    let _ = writeln!(out, "# {}\n", index_text(&a.effective_title()));
    write_index_block(out, |out| {
        let _ = writeln!(
            out,
            "{}\n\n- **Zoo ID**: `{}`\n- **Version**: `{}`\n- **Kind / Format**: `{}` / `{}`",
            index_paragraph(&a.summary_description()),
            a.id,
            a.display_version(),
            a.kind,
            a.format
        );
        if let Some(comp) = a.component {
            let _ = writeln!(out, "- **Component**: `{comp}` ({})", comp.label());
        }
        let _ = writeln!(out, "- **Licence Class**: `{}`", a.class);
    });
}

/// Index text as a paragraph of its own: a leading mark that would open a
/// heading, a table, a quote or a code fence is escaped.
fn index_paragraph(s: &str) -> String {
    let text = index_text(s);
    let opens_block = text.starts_with(['#', '|', '>']) || text.starts_with("```") || text.starts_with("~~~");
    if opens_block { format!("\\{text}") } else { text }
}

fn write_evaluation_table(out: &mut String, rows: &[HfEvalRow]) {
    let _ = writeln!(out, "| Head | Dataset | Split | Metric | Score | Baseline |\n|---|---|---|---|---:|---:|");
    for r in rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} |",
            escape_pipe(r.head.as_deref().unwrap_or("-")),
            escape_pipe(&r.dataset),
            escape_pipe(&r.split),
            escape_pipe(&r.metric),
            r.value,
            r.baseline.as_deref().unwrap_or("-")
        );
    }
}

fn write_licence_and_data_section(out: &mut String, artifact: &Artifact) {
    let _ = writeln!(out, "## Licence and Training Data\n");
    write_index_block(out, |out| write_licence_and_data(out, artifact));
}

fn write_licence_and_data(out: &mut String, artifact: &Artifact) {
    let _ = writeln!(
        out,
        "- **Artifact licence**: `{}` ({})\n- **Computed class**: `{}`",
        artifact.license, artifact.license_terms, artifact.class
    );
    if !artifact.trained_on.is_empty() {
        let _ = writeln!(out, "\n| Source / Dataset | Licence | Terms |\n|---|---|---|");
        for t in &artifact.trained_on {
            let _ = writeln!(out, "| {} | `{}` | {} |", escape_pipe(&t.name), t.license, t.license_terms);
        }
    }
    if let Some(attr) = &artifact.attribution {
        let _ = writeln!(out, "\n**Attribution**: {}", index_text(attr));
    }
    let reqs = artifact.licences_to_accept(Policy::default());
    if !reqs.is_empty() {
        let _ = writeln!(out);
        for r in reqs {
            let _ = writeln!(out, "- **Accept before fetch**: `turbo-zoo accept {}` ({})", r.licence, r.text);
        }
    }
    let mut reasons: Vec<LocalOnlyReason> = Vec::new();
    for reason in artifact.licences().filter_map(Licence::local_only) {
        if !reasons.contains(&reason) {
            let _ = writeln!(out, "- **Local-only policy**: {} {}", reason.terms(), reason.policy());
            reasons.push(reason);
        }
    }
}

fn write_receipts_section(
    out: &mut String,
    artifact: &Artifact,
    options: &HfCardOptions<'_>,
    manifest: &ManifestEvidence,
    recipe: &RecipeEvidence,
) {
    let pinned = artifact.files.iter().find(|f| f.path.as_str() == "reference/reference.safetensors");
    let mut evidence = Vec::new();
    if let Some(path) = manifest.reference_file.clone().filter(|_| pinned.is_none()) {
        evidence.push(EvidenceLine::ManifestReference { path, sha256: manifest.reference_sha256.clone() });
    }
    if options.receipt_links.is_empty() {
        evidence.extend(manifest.provenance_receipts.iter().map(|p| EvidenceLine::ManifestProvenance {
            corpus_sha256: p.corpus_sha256.clone(),
            commit: p.commit.clone(),
        }));
        evidence.extend(
            recipe.gate.iter().map(|g| EvidenceLine::GateReceipt {
                file: g.file.clone(),
                reference_sha256: g.reference_sha256.clone(),
            }),
        );
    }
    if pinned.is_none() && evidence.is_empty() && options.receipt_links.is_empty() {
        return;
    }
    let _ = writeln!(out, "## Evaluation Receipts\n");
    if let Some(f) = pinned {
        write_index_block(out, |out| {
            let _ = writeln!(out, "- Pinned parity reference `{}` (sha256 `{}`)", f.path, f.sha256);
        });
    }
    for link in options.receipt_links {
        let mut line = format!("- {}: `{}`", link.label, link.path_or_url);
        if let Some(sha) = &link.sha256 {
            let _ = write!(line, " (sha256 `{sha}`)");
        }
        if let Some(commit) = &link.commit {
            let _ = write!(line, " at commit `{commit}`");
        }
        let _ = writeln!(out, "{line}");
    }
    for line in evidence {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out);
}

fn write_hardware_section(
    out: &mut String,
    artifact: &Artifact,
    options: &HfCardOptions<'_>,
    manifest: &ManifestEvidence,
) {
    let compiled: Vec<&str> = artifact
        .files
        .iter()
        .map(|f| f.path.as_str())
        .filter(|p| p.ends_with(".hef") || p.starts_with("openvino/") || p.ends_with(".xml"))
        .collect();
    let in_index = !compiled.is_empty() || artifact.device_tier.is_some();
    if options.hardware_rows.is_empty() && !in_index && manifest.backends.is_empty() {
        return;
    }
    let _ = writeln!(out, "## Hardware Records\n");
    if !options.hardware_rows.is_empty() {
        let _ = writeln!(out, "| Device | Backend | Precision | Measurement | Record |\n|---|---|---|---|---|");
        for row in options.hardware_rows {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {} | {} |",
                escape_pipe(&row.device),
                escape_pipe(&row.backend),
                escape_pipe(&row.precision),
                escape_pipe(&row.measurement),
                escape_pipe(row.record.as_deref().unwrap_or("-"))
            );
        }
        let _ = writeln!(out);
    }
    if !manifest.backends.is_empty() {
        let _ = writeln!(out, "{}\n", EvidenceLine::ManifestBackends(manifest.backends.clone()));
    }
    if in_index {
        write_index_block(out, |out| {
            for path in compiled {
                let _ = writeln!(out, "- Compiled target artifact: `{path}`");
            }
            if let Some(tier) = artifact.device_tier {
                let _ = writeln!(out, "- Declared device tier: `{tier}`");
            }
        });
    }
}

fn write_revisions_section(out: &mut String, artifact: &Artifact, options: &HfCardOptions<'_>) {
    if artifact.revisions.is_empty() && options.revision_notes.is_empty() {
        return;
    }
    let _ = writeln!(out, "## Revision Notes\n");
    if !artifact.revisions.is_empty() {
        write_index_block(out, |out| {
            for rev in &artifact.revisions {
                let _ = writeln!(out, "- **{}** (`{}`): {}", rev.date, artifact.version, index_text(&rev.reason));
            }
        });
    }
    for note in options.revision_notes {
        match &note.commit {
            Some(c) => _ = writeln!(out, "- **{}** (commit `{c}`): {}", note.version_or_date, note.note),
            None => _ = writeln!(out, "- **{}**: {}", note.version_or_date, note.note),
        }
    }
    let _ = writeln!(out);
}

fn write_files_section(out: &mut String, artifact: &Artifact) {
    let _ = writeln!(
        out,
        "## Files\n\nInstall and verify with `turbo-zoo fetch {}`.\n\n| Path | Size (bytes) | SHA-256 |\n|---|---:|---|",
        artifact.reference()
    );
    for f in &artifact.files {
        let _ = writeln!(out, "| `{}` | {} | `{}` |", escape_pipe(f.path.as_str()), f.size, f.sha256);
    }
}

/// Puts `score_block` before the first section after the card's title. A
/// card with no such section gets it at the end, but not inside a code
/// fence that never closes.
fn splice_score_block(stripped: &str, score_block: &str) -> String {
    let mut pos = body_offset(stripped);
    let mut insert_at = None;
    let mut open_fence_at = None;
    let mut saw_title = false;
    for line in lines(&stripped[pos..]) {
        match line.kind {
            LineKind::Fenced { open: true } => _ = open_fence_at.get_or_insert(pos),
            LineKind::Fenced { open: false } => open_fence_at = None,
            LineKind::Heading { level: 1, .. } if !saw_title => saw_title = true,
            LineKind::Heading { level: 1 | 2, .. } => {
                insert_at = Some(pos);
                break;
            }
            _ => {}
        }
        pos += line.raw.len();
    }

    let at = insert_at.or(open_fence_at).unwrap_or(stripped.len());
    let head = stripped[..at].trim_end_matches(['\r', '\n']);
    let tail = stripped[at..].trim_start_matches(['\r', '\n']);
    let mut out = String::with_capacity(stripped.len() + score_block.len() + 4);
    out.push_str(head);
    // A byte order mark alone is no text to set the block apart from.
    if !head.trim_start_matches('\u{feff}').is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(score_block.trim_end_matches('\n'));
    out.push('\n');
    if !tail.is_empty() {
        out.push('\n');
        out.push_str(tail);
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

fn escape_pipe(s: &str) -> String {
    s.replace('|', "\\|").replace("\r\n", " ").replace(['\r', '\n'], " ")
}

/// Escapes `<` and `>` alongside pipes and line breaks so user or card text
/// rendered into `## Card Quality Score` can never forge HTML comment markers.
fn escape_score_detail(s: &str) -> String {
    escape_pipe(&s.replace('<', "&lt;").replace('>', "&gt;"))
}
