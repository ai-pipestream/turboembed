//! Text a rendered card copies from the index entry, written between the
//! index markers. The renderer writes every block with the functions here,
//! and a later scoring skips a block only when it holds exactly what they
//! write for the artifact, so a marker typed into a card hides nothing.

use std::fmt::Write as _;

use super::hf_card::{HfEvalRow, escape_pipe, metric_to_eval_row, write_evaluation_table};
use super::structure::Line;
use super::text::{parse_assembled_attribution_metrics, scan_prose_metric};
use crate::index::{Artifact, File};
use crate::licence::{Licence, LocalOnlyReason, Policy};

/// Start marker around card text copied from the index entry.
pub(super) const INDEX_MARKER_START: &str = "<!-- turbo-zoo:index:start -->";
/// End marker around card text copied from the index entry.
pub(super) const INDEX_MARKER_END: &str = "<!-- turbo-zoo:index:end -->";

/// The blocks a card rendered for an artifact copies from its index entry.
pub(super) struct IndexText {
    /// The text of each block the renderer writes between the index markers.
    blocks: Vec<String>,
}

impl IndexText {
    pub(super) fn of(artifact: &Artifact) -> Self {
        let rows = index_eval_rows(artifact);
        let blocks = [
            Some(overview(artifact)),
            (!rows.is_empty()).then(|| evaluation(&rows)),
            Some(licence_and_data(artifact)),
            pinned_reference(artifact),
            hardware_targets(artifact),
            revisions(artifact),
        ];
        IndexText { blocks: blocks.into_iter().flatten().collect() }
    }

    /// The line of the end marker that closes the index block opening at
    /// `start`, when the block holds one of the entry's own blocks line for
    /// line. A marker that is left open, or that wraps any other text, is a
    /// comment like any other and the text under it is read.
    pub(super) fn block_end(&self, lines: &[Line<'_>], start: usize) -> Option<usize> {
        if lines[start].text() != Some(INDEX_MARKER_START) {
            return None;
        }
        let end = (start + 1..lines.len())
            .find(|&i| matches!(lines[i].text(), Some(INDEX_MARKER_START | INDEX_MARKER_END)))?;
        let inner = &lines[start + 1..end];
        let holds = |block: &String| inner.iter().map(|l| l.raw.trim_end_matches(['\r', '\n'])).eq(block.lines());
        (lines[end].text() == Some(INDEX_MARKER_END) && self.blocks.iter().any(holds)).then_some(end)
    }
}

/// Writes `content` between the index markers, under the last heading
/// written; a heading of its own would end the block.
pub(super) fn write_index_block(out: &mut String, content: &str) {
    let _ = writeln!(out, "{INDEX_MARKER_START}\n{content}{INDEX_MARKER_END}\n");
}

/// Text of the index entry as one line of a card: its line breaks become
/// spaces, and it can hold no HTML comment, so it cannot end the block it
/// is written in.
pub(super) fn index_text(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").replace("<!--", "&lt;!--")
}

/// Index text as a paragraph of its own: a leading mark that would open a
/// heading, a table, a quote or a code fence is escaped.
fn index_paragraph(s: &str) -> String {
    let text = index_text(s);
    let opens_block = text.starts_with(['#', '|', '>']) || text.starts_with("```") || text.starts_with("~~~");
    if opens_block { format!("\\{text}") } else { text }
}

/// The overview under the card's title.
pub(super) fn overview(a: &Artifact) -> String {
    let mut out = format!(
        "{}\n\n- **Zoo ID**: `{}`\n- **Version**: `{}`\n- **Kind / Format**: `{}` / `{}`\n",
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
    out
}

/// The metrics the index entry's own text names.
pub(super) fn index_eval_rows(artifact: &Artifact) -> Vec<HfEvalRow> {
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

/// The evaluation table of the metrics in `rows`.
pub(super) fn evaluation(rows: &[HfEvalRow]) -> String {
    let mut out = String::new();
    write_evaluation_table(&mut out, rows);
    out
}

/// The artifact's licence, its training data and what fetching it needs.
pub(super) fn licence_and_data(artifact: &Artifact) -> String {
    let mut out = format!(
        "- **Artifact licence**: `{}` ({})\n- **Computed class**: `{}`\n",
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
    out
}

/// The parity reference the artifact pins, if it pins one.
pub(super) fn reference_file(artifact: &Artifact) -> Option<&File> {
    artifact.files.iter().find(|f| f.path.as_str() == "reference/reference.safetensors")
}

/// The line naming the pinned parity reference.
pub(super) fn pinned_reference(artifact: &Artifact) -> Option<String> {
    reference_file(artifact).map(|f| format!("- Pinned parity reference `{}` (sha256 `{}`)\n", f.path, f.sha256))
}

/// The compiled device targets the artifact's files hold and its declared
/// device tier, if it has either.
pub(super) fn hardware_targets(artifact: &Artifact) -> Option<String> {
    let compiled: Vec<&str> = artifact
        .files
        .iter()
        .map(|f| f.path.as_str())
        .filter(|p| p.ends_with(".hef") || p.starts_with("openvino/") || p.ends_with(".xml"))
        .collect();
    if compiled.is_empty() && artifact.device_tier.is_none() {
        return None;
    }
    let mut out = String::new();
    for path in compiled {
        let _ = writeln!(out, "- Compiled target artifact: `{path}`");
    }
    if let Some(tier) = artifact.device_tier {
        let _ = writeln!(out, "- Declared device tier: `{tier}`");
    }
    Some(out)
}

/// The artifact's dated revisions, if it has any.
pub(super) fn revisions(artifact: &Artifact) -> Option<String> {
    if artifact.revisions.is_empty() {
        return None;
    }
    let mut out = String::new();
    for rev in &artifact.revisions {
        let _ = writeln!(out, "- **{}** (`{}`): {}", rev.date, artifact.version, index_text(&rev.reason));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::Index;
    use crate::score::structure::lines;

    #[test]
    fn index_text_stays_on_one_line_and_holds_no_comment() {
        assert_eq!(
            index_text("a\n\nb <!-- turbo-zoo:index:end --> < 5 ms"),
            "a b &lt;!-- turbo-zoo:index:end --> < 5 ms"
        );
    }

    #[test]
    fn only_a_closed_block_holding_the_entry_text_is_the_entry_text() {
        let index = Index::builtin();
        let artifact = index.get("baai-bge-small-en-v1.5").unwrap();
        let text = IndexText::of(artifact);
        let own = licence_and_data(artifact);
        let crlf = own.replace('\n', "\r\n");
        let start = INDEX_MARKER_START;
        let end = INDEX_MARKER_END;
        for (card, closes_at) in [
            (format!("{start}\n{own}{end}\n"), Some(own.lines().count() + 1)),
            (format!("{start}\r\n{crlf}{end}\r\n"), Some(own.lines().count() + 1)),
            (format!("{start}\n{own}"), None),
            (format!("{start}\n{own}extra line\n{end}\n"), None),
            (format!("{start}\n{own}{start}\n{end}\n"), None),
            (format!("{start}\n- source is unconfirmed\n{end}\n"), None),
            (format!("```\n{start}\n{own}{end}\n```\n"), None),
        ] {
            let found = lines(&card);
            let at = found.iter().position(|l| l.raw.trim() == start).unwrap();
            assert_eq!(text.block_end(&found, at), closes_at, "{card}");
        }
    }
}
