//! Canonical Hugging Face model card (`README.md`) renderer and idempotent
//! `## Card Quality Score` section updater.

use std::fmt::Write as _;

use super::text::{
    parse_assembled_attribution_metrics, parse_atx_heading, scan_prose_metric, strip_rendered_score_section,
    update_fence,
};
use super::{CardEvidence, CardQualityScore, SCORE_MARKER_END, SCORE_MARKER_START};
use crate::index::{Artifact, Component, Kind};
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
            escape_pipe(&p.detail)
        );
    }
    let _ = writeln!(out, "{SCORE_MARKER_END}");
    out
}

/// Computes `artifact`'s [`CardQualityScore`] against `existing_markdown`
/// (ignoring any prior score section) and returns the score alongside the
/// updated Markdown with `## Card Quality Score` inserted or replaced.
pub fn upsert_score_section(artifact: &Artifact, existing_markdown: &str) -> (CardQualityScore, String) {
    let stripped = strip_rendered_score_section(existing_markdown);
    let score = artifact.card_quality_score_with_card(&stripped);
    let block = render_score_section(&score);
    let merged = splice_score_block(&stripped, &block);
    (score, merged)
}

/// Renders a complete Hugging Face model card (`README.md`) for `artifact` and
/// `options`, computing [`CardQualityScore`] from the substantive card and
/// `options.evidence` before inserting `## Card Quality Score`.
pub fn render_hugging_face_card(artifact: &Artifact, options: &HfCardOptions<'_>) -> (CardQualityScore, String) {
    let eval_rows = collect_eval_rows(artifact, options);
    let mut draft = String::new();
    write_frontmatter(&mut draft, artifact, &eval_rows);
    write_overview(&mut draft, artifact);
    if !eval_rows.is_empty() {
        write_evaluation_section(&mut draft, &eval_rows);
    }
    write_licence_and_data_section(&mut draft, artifact);
    write_receipts_section(&mut draft, artifact, options);
    write_hardware_section(&mut draft, artifact, options);
    write_revisions_section(&mut draft, artifact, options);
    write_files_section(&mut draft, artifact);

    let score = artifact.card_quality_score_with_card(&draft);
    let block = render_score_section(&score);
    let full = splice_score_block(&draft, &block);
    (score, full)
}

fn collect_eval_rows(artifact: &Artifact, options: &HfCardOptions<'_>) -> Vec<HfEvalRow> {
    if !options.eval_rows.is_empty() {
        return options.eval_rows.to_vec();
    }
    if let Some(bytes) = options.evidence.manifest_json
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes)
        && let Some(prov) = v.get("head_provenance").and_then(|p| p.as_array())
    {
        let mut rows = Vec::new();
        for item in prov {
            let head = item.get("head").and_then(|s| s.as_str()).unwrap_or("").trim();
            let ds = item.get("corpus_name").and_then(|s| s.as_str()).unwrap_or("").trim();
            let metric = item.get("metric").and_then(|s| s.as_str()).unwrap_or("").trim();
            let test = item.get("test_score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
            let base = item.get("baseline_score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
            if !ds.is_empty()
                && !metric.is_empty()
                && let Some(score) = test
            {
                rows.push(HfEvalRow {
                    head: (!head.is_empty()).then(|| head.to_owned()),
                    dataset: ds.to_owned(),
                    split: "test".to_owned(),
                    metric: metric.to_owned(),
                    value: format!("{score:.4}"),
                    baseline: base.map(|b| format!("{b:.4}")),
                });
            }
        }
        if !rows.is_empty() {
            return rows;
        }
    }
    if let Some(attr) = &artifact.attribution {
        let parsed = parse_assembled_attribution_metrics(attr);
        if !parsed.is_empty() {
            return parsed
                .into_iter()
                .map(|m| HfEvalRow {
                    head: m.head,
                    dataset: m.eval_name,
                    split: m.split.unwrap_or_else(|| "test".to_owned()),
                    metric: m.metric,
                    value: m.value,
                    baseline: m.baseline,
                })
                .collect();
        }
        let known: Vec<&str> = artifact.trained_on.iter().map(|t| t.name.as_str()).collect();
        if let Some(m) = scan_prose_metric(attr, &known).0 {
            return vec![HfEvalRow {
                head: m.head,
                dataset: m.eval_name,
                split: m.split.unwrap_or_else(|| "held-out".to_owned()),
                metric: m.metric,
                value: m.value,
                baseline: m.baseline,
            }];
        }
    }
    Vec::new()
}

fn write_frontmatter(out: &mut String, artifact: &Artifact, eval_rows: &[HfEvalRow]) {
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
    let _ = writeln!(out, "---");
    let _ = writeln!(out);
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

fn write_receipts_section(out: &mut String, artifact: &Artifact, options: &HfCardOptions<'_>) {
    let pinned_ref = artifact.files.iter().find(|f| f.path.as_str() == "reference/reference.safetensors");
    if pinned_ref.is_none() && options.receipt_links.is_empty() {
        return;
    }
    let _ = writeln!(out, "## Evaluation Receipts\n");
    if let Some(f) = pinned_ref {
        let _ = writeln!(out, "- Pinned parity reference `{}` (sha256 `{}`)", f.path, f.sha256);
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
    let _ = writeln!(out);
}

fn write_hardware_section(out: &mut String, artifact: &Artifact, options: &HfCardOptions<'_>) {
    let compiled: Vec<&str> = artifact
        .files
        .iter()
        .map(|f| f.path.as_str())
        .filter(|p| p.ends_with(".hef") || p.starts_with("openvino/") || p.ends_with(".xml"))
        .collect();
    if options.hardware_rows.is_empty() && compiled.is_empty() && artifact.device_tier.is_none() {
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
    let mut fence: Option<(u8, usize)> = None;
    let mut after_frontmatter = 0usize;
    let trimmed = stripped.strip_prefix('\u{feff}').unwrap_or(stripped);
    let bom_len = stripped.len() - trimmed.len();
    if let Some(after_open) = trimmed.strip_prefix("---\n").or_else(|| trimmed.strip_prefix("---\r\n")) {
        let open_len = trimmed.len() - after_open.len();
        let mut pos = 0usize;
        for line in after_open.split_inclusive('\n') {
            let bare = line.trim_end_matches(['\r', '\n']);
            pos += line.len();
            if bare == "---" || bare == "..." {
                after_frontmatter = bom_len + open_len + pos;
                break;
            }
        }
    }

    let body = &stripped[after_frontmatter..];
    let mut pos = 0usize;
    let mut insert_at = None;
    let mut saw_h1 = false;
    for line in body.split_inclusive('\n') {
        let bare = line.trim_end_matches(['\r', '\n']);
        update_fence(&mut fence, bare);
        if fence.is_none()
            && let Some((level, _)) = parse_atx_heading(bare)
        {
            if !saw_h1 && level == 1 {
                saw_h1 = true;
            } else if !saw_h1 || level >= 2 {
                insert_at = Some(after_frontmatter + pos);
                break;
            }
        }
        pos += line.len();
    }

    let at = insert_at.unwrap_or(stripped.len());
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

fn escape_pipe(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn escape_yaml(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
