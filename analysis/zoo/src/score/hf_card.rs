//! Canonical Hugging Face model card (`README.md`) renderer and idempotent
//! `## Card Quality Score` section updater.

use std::fmt::Write as _;

use super::bundle::{ManifestEvidence, RecipeEvidence};
use super::frontmatter::{body_offset, write_frontmatter};
use super::index_block::{
    evaluation, hardware_targets, index_eval_rows, index_text, licence_and_data, overview, pinned_reference, revisions,
    write_index_block,
};
use super::rendered::EvidenceLine;
use super::strip::{body_without_score_sections, is_score_heading};
use super::structure::{LineKind, lines};
use super::text::MetricFinding;
use super::{CardEvidence, CardQualityScore, SCORE_MARKER_END, SCORE_MARKER_START};
use crate::index::Artifact;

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
    let combined = CardEvidence { card_markdown: Some(existing_markdown), from_cache: false, ..*evidence };
    let score = artifact.card_quality_score_with(&combined);
    let (front, body) = existing_markdown.split_at(body_offset(existing_markdown));
    let merged = splice_score_block(front, &body_without_score_sections(front, body), &render_score_section(&score));
    (score, merged)
}

/// Renders a complete Hugging Face model card (`README.md`) for `artifact` and
/// `options`, computing [`CardQualityScore`] from the substantive card and
/// `options.evidence` before inserting `## Card Quality Score`.
pub fn render_hugging_face_card(artifact: &Artifact, options: &HfCardOptions<'_>) -> (CardQualityScore, String) {
    let draft = draft_card(artifact, options);
    let eval_evidence = CardEvidence { card_markdown: Some(&draft), from_cache: false, ..options.evidence };
    let score = artifact.card_quality_score_with(&eval_evidence);
    let (front, body) = draft.split_at(body_offset(&draft));
    let full = splice_score_block(front, body, &render_score_section(&score));
    (score, full)
}

/// The card [`render_hugging_face_card`] writes for `artifact` and `options`,
/// without its score section.
pub(super) fn draft_card(artifact: &Artifact, options: &HfCardOptions<'_>) -> String {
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
        write_index_block(&mut draft, &evaluation(&from_index));
    }
    let _ = writeln!(draft, "## Licence and Training Data\n");
    write_index_block(&mut draft, &licence_and_data(artifact));
    write_receipts_section(&mut draft, artifact, options, &manifest, &recipe);
    write_hardware_section(&mut draft, artifact, options, &manifest);
    write_revisions_section(&mut draft, artifact, options);
    write_files_section(&mut draft, artifact);
    draft
}

pub(super) fn metric_to_eval_row(m: MetricFinding, default_split: &str) -> HfEvalRow {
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

/// Writes the card's title and overview. A title that would name a score
/// section gets the entry's id behind it, so that writing the card again
/// takes neither out.
fn write_overview(out: &mut String, a: &Artifact) {
    let title = format!("# {}", index_text(&a.effective_title()));
    if is_score_heading(&title) {
        let _ = writeln!(out, "{} (`{}`)\n", title.trim_end_matches(['#', ' ']), a.id);
    } else {
        let _ = writeln!(out, "{title}\n");
    }
    write_index_block(out, &overview(a));
}

/// The header of the evaluation table a rendered card holds.
pub(super) const EVALUATION_HEADER: &str = "| Head | Dataset | Split | Metric | Score | Baseline |";

pub(super) fn write_evaluation_table(out: &mut String, rows: &[HfEvalRow]) {
    let _ = writeln!(out, "{EVALUATION_HEADER}\n|---|---|---|---|---:|---:|");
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

fn write_receipts_section(
    out: &mut String,
    artifact: &Artifact,
    options: &HfCardOptions<'_>,
    manifest: &ManifestEvidence,
    recipe: &RecipeEvidence,
) {
    let pinned = pinned_reference(artifact);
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
    if let Some(line) = &pinned {
        write_index_block(out, line);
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
    let targets = hardware_targets(artifact);
    if options.hardware_rows.is_empty() && targets.is_none() && manifest.backends.is_empty() {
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
    if let Some(targets) = &targets {
        write_index_block(out, targets);
    }
}

fn write_revisions_section(out: &mut String, artifact: &Artifact, options: &HfCardOptions<'_>) {
    if artifact.revisions.is_empty() && options.revision_notes.is_empty() {
        return;
    }
    let _ = writeln!(out, "## Revision Notes\n");
    if let Some(revisions) = revisions(artifact) {
        write_index_block(out, &revisions);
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

/// Puts `score_block` into the card whose frontmatter, as read before any
/// score section was taken out, is `front` and whose body is `body`, where
/// [`insertion_point`] says. The section under the block's heading is the
/// score's, so the block never stands in front of text that is read.
fn splice_score_block(front: &str, body: &str, score_block: &str) -> String {
    let at = insertion_point(body);
    let tail = body[at..].trim_start_matches(['\r', '\n']);
    let mut out = String::with_capacity(front.len() + body.len() + score_block.len() + 4);
    out.push_str(front);
    out.push_str(&body[..at]);
    out.truncate(out.trim_end_matches(['\r', '\n']).len());
    // A byte order mark alone is no text to set the block apart from.
    if !out.trim_start_matches('\u{feff}').is_empty() {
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

/// Where the score block goes in `body`: before the first section after the
/// card's title. A card with no such section gets it at the end, but not
/// inside a code fence that never closes. Either way a heading of the
/// block's level or above, that fence or nothing comes after it, which is
/// where a score section ends.
fn insertion_point(body: &str) -> usize {
    let mut pos = 0;
    let mut open_fence_at = None;
    let mut saw_title = false;
    for line in lines(body) {
        match line.kind {
            LineKind::Fenced { open: true } => _ = open_fence_at.get_or_insert(pos),
            LineKind::Fenced { open: false } => open_fence_at = None,
            LineKind::Heading { level: 1, .. } if !saw_title => saw_title = true,
            LineKind::Heading { level: 1 | 2, .. } => return pos,
            _ => {}
        }
        pos += line.raw.len();
    }
    open_fence_at.unwrap_or(body.len())
}

pub(super) fn escape_pipe(s: &str) -> String {
    s.replace('|', "\\|").replace("\r\n", " ").replace(['\r', '\n'], " ")
}

/// Escapes `<` and `>` alongside pipes and line breaks so user or card text
/// rendered into `## Card Quality Score` can never forge HTML comment markers.
fn escape_score_detail(s: &str) -> String {
    escape_pipe(&s.replace('<', "&lt;").replace('>', "&gt;"))
}
