//! Canonical Hugging Face model card (`README.md`) renderer and idempotent
//! `## Card Quality Score` section updater.

use std::fmt::Write as _;

use super::frontmatter::{body_offset, write_frontmatter};
use super::markdown::{MANIFEST_BACKENDS_PREFIX, MANIFEST_PROV_PREFIX, MANIFEST_REF_PREFIX, VERIFIED_GATE_PREFIX};
use super::rules::{ManifestEvidence, RecipeEvidence};
use super::strip::strip_rendered_score_section;
use super::text::{
    MetricFinding, parse_assembled_attribution_metrics, parse_atx_heading, scan_prose_metric, update_fence,
};
use super::{CardEvidence, CardQualityScore, SCORE_MARKER_END, SCORE_MARKER_START};
use crate::index::{Artifact, MANIFEST};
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
    let manifest_ev = options.evidence.manifest_json.and_then(ManifestEvidence::parse);
    let recipe_ev = RecipeEvidence::parse(options.evidence.card_json, options.evidence.gate_json);
    let eval_rows = collect_eval_rows(artifact, options, manifest_ev.as_ref(), &recipe_ev);

    let mut draft = String::new();
    write_frontmatter(&mut draft, artifact, &eval_rows);
    write_overview(&mut draft, artifact);
    if !eval_rows.is_empty() {
        write_evaluation_section(&mut draft, &eval_rows);
    }
    write_licence_and_data_section(&mut draft, artifact);
    write_receipts_section(&mut draft, artifact, options, manifest_ev.as_ref(), &recipe_ev);
    write_hardware_section(&mut draft, artifact, options, manifest_ev.as_ref());
    write_revisions_section(&mut draft, artifact, options);
    write_files_section(&mut draft, artifact);

    let eval_evidence = CardEvidence { card_markdown: Some(&draft), from_cache: false, ..options.evidence };
    let score = artifact.card_quality_score_with(&eval_evidence);
    let block = render_score_section(&score);
    let full = splice_score_block(&draft, &block);
    (score, full)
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

fn collect_eval_rows(
    artifact: &Artifact,
    options: &HfCardOptions<'_>,
    manifest_ev: Option<&ManifestEvidence>,
    recipe_ev: &RecipeEvidence,
) -> Vec<HfEvalRow> {
    if !options.eval_rows.is_empty() {
        return options.eval_rows.to_vec();
    }
    if let Some(m) = manifest_ev.filter(|m| !m.metrics.is_empty()) {
        return m.metrics.iter().cloned().map(|item| metric_to_eval_row(item, "test")).collect();
    }
    if let Some(m) = &recipe_ev.metric {
        return vec![metric_to_eval_row(m.clone(), "held-out")];
    }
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
    let _ = writeln!(
        out,
        "# {}\n\n{}\n\n- **Zoo ID**: `{}`\n- **Version**: `{}`\n- **Kind / Format**: `{}` / `{}`",
        a.effective_title(),
        a.summary_description(),
        a.id,
        a.display_version(),
        a.kind,
        a.format
    );
    if let Some(comp) = a.component {
        let _ = writeln!(out, "- **Component**: `{comp}` ({})", comp.label());
    }
    let _ = writeln!(out, "- **Licence Class**: `{}`\n", a.class);
}

fn write_evaluation_section(out: &mut String, rows: &[HfEvalRow]) {
    let _ = writeln!(
        out,
        "## Evaluation\n\n| Head | Dataset | Split | Metric | Score | Baseline |\n|---|---|---|---|---:|---:|"
    );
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
    let _ = writeln!(out);
}

fn write_licence_and_data_section(out: &mut String, artifact: &Artifact) {
    let _ = writeln!(
        out,
        "## Licence and Training Data\n\n- **Artifact licence**: `{}` ({})\n- **Computed class**: `{}`",
        artifact.license, artifact.license_terms, artifact.class
    );
    if !artifact.trained_on.is_empty() {
        let _ = writeln!(out, "\n| Source / Dataset | Licence | Terms |\n|---|---|---|");
        for t in &artifact.trained_on {
            let _ = writeln!(out, "| {} | `{}` | {} |", escape_pipe(&t.name), t.license, t.license_terms);
        }
    }
    if let Some(attr) = &artifact.attribution {
        let _ = writeln!(out, "\n**Attribution**: {attr}");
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
    let _ = writeln!(out);
}

fn write_receipts_section(
    out: &mut String,
    artifact: &Artifact,
    options: &HfCardOptions<'_>,
    manifest_ev: Option<&ManifestEvidence>,
    recipe_ev: &RecipeEvidence,
) {
    let pinned_ref = artifact.files.iter().find(|f| f.path.as_str() == "reference/reference.safetensors");
    let manifest_ref = if pinned_ref.is_none() { manifest_ev.and_then(|m| m.reference_file.as_deref()) } else { None };
    let manifest_prov = if options.receipt_links.is_empty() {
        manifest_ev.map(|m| m.provenance_receipts.as_slice()).unwrap_or(&[])
    } else {
        &[]
    };
    let gate_rec = if options.receipt_links.is_empty() { recipe_ev.gate_receipt.as_ref() } else { None };

    if pinned_ref.is_none()
        && manifest_ref.is_none()
        && options.receipt_links.is_empty()
        && manifest_prov.is_empty()
        && gate_rec.is_none()
    {
        return;
    }
    let _ = writeln!(out, "## Evaluation Receipts\n");
    if let Some(f) = pinned_ref {
        let _ = writeln!(out, "- Pinned parity reference `{}` (sha256 `{}`)", f.path, f.sha256);
    } else if let Some(ref_path) = manifest_ref {
        match manifest_ev.and_then(|m| m.reference_sha256.as_deref()) {
            Some(sha) => _ = writeln!(out, "{MANIFEST_REF_PREFIX} `{ref_path}` (sha256 `{sha}`)"),
            None => _ = writeln!(out, "{MANIFEST_REF_PREFIX} `{ref_path}`"),
        }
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
    for prov in manifest_prov {
        let _ = writeln!(
            out,
            "{MANIFEST_PROV_PREFIX} `{MANIFEST}` (corpus sha256 `{}`) at commit `{}`",
            prov.corpus_sha256, prov.commit
        );
    }
    if let Some((file, sha)) = gate_rec {
        let _ = writeln!(out, "{VERIFIED_GATE_PREFIX} `{file}` (sha256 `{sha}`)");
    }
    let _ = writeln!(out);
}

fn write_hardware_section(
    out: &mut String,
    artifact: &Artifact,
    options: &HfCardOptions<'_>,
    manifest_ev: Option<&ManifestEvidence>,
) {
    let compiled: Vec<&str> = artifact
        .files
        .iter()
        .map(|f| f.path.as_str())
        .filter(|p| p.ends_with(".hef") || p.starts_with("openvino/") || p.ends_with(".xml"))
        .collect();
    let backends = manifest_ev.map(|m| m.backends.as_slice()).unwrap_or(&[]);
    if options.hardware_rows.is_empty() && compiled.is_empty() && backends.is_empty() && artifact.device_tier.is_none()
    {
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
    }
    for path in compiled {
        let _ = writeln!(out, "- Compiled target artifact: `{path}`");
    }
    if !backends.is_empty() {
        let _ = writeln!(out, "{MANIFEST_BACKENDS_PREFIX} `{}`", backends.join(", "));
    }
    if let Some(tier) = artifact.device_tier {
        let _ = writeln!(out, "- Declared device tier: `{tier}`");
    }
    let _ = writeln!(out);
}

fn write_revisions_section(out: &mut String, artifact: &Artifact, options: &HfCardOptions<'_>) {
    if artifact.revisions.is_empty() && options.revision_notes.is_empty() {
        return;
    }
    let _ = writeln!(out, "## Revision Notes\n");
    for rev in &artifact.revisions {
        let _ = writeln!(out, "- **{}** (`{}`): {}", rev.date, artifact.version, rev.reason);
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

fn splice_score_block(stripped: &str, score_block: &str) -> String {
    let after_frontmatter = body_offset(stripped);
    let body = &stripped[after_frontmatter..];
    let mut fence: Option<(u8, usize)> = None;
    let mut unclosed_fence_at: Option<usize> = None;
    let mut pos = 0usize;
    let mut insert_at = None;
    let mut saw_h1 = false;

    for line in body.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        let was_fenced = fence.is_some();
        update_fence(&mut fence, bare);
        if !was_fenced && fence.is_some() {
            unclosed_fence_at = Some(after_frontmatter + pos);
        } else if was_fenced && fence.is_none() {
            unclosed_fence_at = None;
        }
        if !was_fenced
            && fence.is_none()
            && let Some((level, _)) = parse_atx_heading(bare)
        {
            if !saw_h1 && level == 1 {
                saw_h1 = true;
            } else if level <= 2 {
                insert_at = Some(after_frontmatter + pos);
                break;
            }
        }
        pos += line.len();
    }

    let at = insert_at.or(unclosed_fence_at).unwrap_or(stripped.len());
    let head = stripped[..at].trim_end_matches(['\r', '\n']);
    let tail = stripped[at..].trim_start_matches(['\r', '\n']);
    let mut out = String::with_capacity(stripped.len() + score_block.len() + 4);
    if !head.is_empty() {
        out.push_str(head);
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
