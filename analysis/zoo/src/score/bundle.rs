//! Evidence read from a bundle's own verified files: `manifest.json`,
//! `card.json` and `gate.json`.

use serde_json::Value;

use super::rendered::{EvidenceLine, is_backend_name, is_commit, is_hex64, is_reference_path};
use super::text::MetricFinding;
use super::{RECIPE_CARD, RECIPE_GATE};

/// A head's training provenance that names its commit and corpus digest.
#[derive(Debug, Clone)]
pub(super) struct ProvenanceReceipt {
    pub commit: String,
    pub corpus_sha256: String,
}

/// What `manifest.json` documents.
#[derive(Debug, Default)]
pub(super) struct ManifestEvidence {
    pub metrics: Vec<MetricFinding>,
    pub provenance_receipts: Vec<ProvenanceReceipt>,
    pub reference_file: Option<String>,
    pub reference_sha256: Option<String>,
    pub backends: Vec<String>,
}

impl ManifestEvidence {
    /// Reads `bytes`; a file that is no JSON documents nothing.
    pub(super) fn parse(bytes: &[u8]) -> Self {
        let v: Value = serde_json::from_slice(bytes).unwrap_or_default();
        let mut out = ManifestEvidence::default();
        if let Some(path) = v.pointer("/reference/file").and_then(Value::as_str).filter(|p| is_reference_path(p)) {
            out.reference_file = Some(path.to_owned());
            out.reference_sha256 = items(&v, "files")
                .find(|file| text(file, "/path") == path)
                .map(|file| text(file, "/sha256"))
                .filter(|sha| is_hex64(sha))
                .map(str::to_owned);
        }
        items(&v, "head_provenance").for_each(|head| out.add_head(head));
        items(&v, "artifacts").for_each(|artifact| out.add_backends(artifact));
        out
    }

    /// Reads the lines a rendered card copied from the file, for a card
    /// that is scored without it. Its metrics are in the card's own table.
    pub(super) fn from_lines(lines: &[EvidenceLine]) -> Self {
        let mut out = ManifestEvidence::default();
        for line in lines.iter().cloned() {
            match line {
                EvidenceLine::ManifestReference { path, sha256 } => {
                    (out.reference_file, out.reference_sha256) = (Some(path), sha256);
                }
                EvidenceLine::ManifestProvenance { corpus_sha256, commit } => {
                    out.provenance_receipts.push(ProvenanceReceipt { commit, corpus_sha256 });
                }
                EvidenceLine::ManifestBackends(names) => out.backends = names,
                EvidenceLine::GateReceipt { .. } => {}
            }
        }
        out
    }

    fn add_head(&mut self, head: &Value) {
        let (metric, corpus_id) = (text(head, "/metric"), text(head, "/corpus_id"));
        let eval_name = Some(text(head, "/corpus_name")).filter(|n| !n.is_empty()).unwrap_or(corpus_id);
        if !metric.is_empty()
            && !eval_name.is_empty()
            && let Some(score) = number(head, "/test_score")
        {
            self.metrics.push(MetricFinding {
                head: Some(text(head, "/head")).filter(|h| !h.is_empty()).map(str::to_owned),
                eval_name: eval_name.to_owned(),
                split: Some("test".to_owned()),
                metric: metric.to_owned(),
                value: score,
                baseline: number(head, "/baseline_score"),
            });
        }
        let (commit, corpus_sha256) = (text(head, "/commit"), text(head, "/corpus_sha256"));
        if is_commit(commit) && is_hex64(corpus_sha256) && is_hex64(text(head, "/encoder_manifest_sha256")) {
            self.provenance_receipts
                .push(ProvenanceReceipt { commit: commit.to_owned(), corpus_sha256: corpus_sha256.to_owned() });
        }
    }

    fn add_backends(&mut self, artifact: &Value) {
        let implied = match text(artifact, "/format") {
            "FORMAT_HEF" => Some("hailo"),
            "FORMAT_OPENVINO_IR" => Some("npu"),
            _ => None,
        };
        for name in items(artifact, "backends").filter_map(Value::as_str).map(str::trim).chain(implied) {
            if is_backend_name(name) && !self.backends.iter().any(|b| b == name) {
                self.backends.push(name.to_owned());
            }
        }
    }
}

/// The gate a training recipe recorded: the file that names it and its
/// reference's digest.
#[derive(Debug, Clone)]
pub(super) struct GateReceipt {
    pub file: String,
    pub reference_sha256: String,
}

/// What a training recipe's `card.json` and `gate.json` document.
#[derive(Debug, Default)]
pub(super) struct RecipeEvidence {
    pub metric: Option<MetricFinding>,
    pub gate: Option<GateReceipt>,
}

impl RecipeEvidence {
    /// Reads both files. The gate record names its measure, so it wins over
    /// the card, which only repeats the scores.
    pub(super) fn parse(card_json: Option<&[u8]>, gate_json: Option<&[u8]>) -> Self {
        let read =
            |bytes: Option<&[u8]>| -> Value { bytes.and_then(|b| serde_json::from_slice(b).ok()).unwrap_or_default() };
        let (card, gate) = (Self::from_card(&read(card_json)), Self::from_gate(&read(gate_json)));
        RecipeEvidence { metric: gate.metric.or(card.metric), gate: gate.gate.or(card.gate) }
    }

    /// The gate a rendered card's lines name, if it is in one of `files`.
    pub(super) fn gate_from_lines(lines: &[EvidenceLine], files: &[&str]) -> Option<GateReceipt> {
        lines.iter().find_map(|line| match line {
            EvidenceLine::GateReceipt { file, reference_sha256 } if files.contains(&file.as_str()) => {
                Some(GateReceipt { file: file.clone(), reference_sha256: reference_sha256.clone() })
            }
            _ => None,
        })
    }

    /// `card.json` of a MASC recipe names its set in `corpus`; that of a
    /// Universal Dependencies recipe names its treebank in `trained_on`.
    fn from_card(card: &Value) -> Self {
        let (corpus, sha) = match card.get("treebank") {
            Some(treebank) => (text(card, "/trained_on/0/name"), text(treebank, "/test/sha256")),
            None => (text(card, "/corpus/name"), text(card, "/corpus/corpus_sha256")),
        };
        let reference_sha256 = text(card, "/gate/reference_sha256");
        RecipeEvidence {
            metric: gate_metric("gate_score", corpus, card, "/gate/candidate_score", "/gate/reference_score"),
            gate: (is_hex64(sha) && is_hex64(reference_sha256))
                .then(|| GateReceipt { file: RECIPE_CARD.to_owned(), reference_sha256: reference_sha256.to_owned() }),
        }
    }

    fn from_gate(gate: &Value) -> Self {
        let reference_sha256 = text(gate, "/reference/sha256");
        let metric = gate_metric(
            text(gate, "/measure"),
            text(gate, "/set/name"),
            gate,
            "/result/candidate/score",
            "/result/reference/score",
        );
        let scored = number(gate, "/result/candidate/score").is_some();
        RecipeEvidence {
            metric,
            gate: (is_hex64(reference_sha256) && scored)
                .then(|| GateReceipt { file: RECIPE_GATE.to_owned(), reference_sha256: reference_sha256.to_owned() }),
        }
    }
}

fn gate_metric(measure: &str, set: &str, v: &Value, candidate: &str, reference: &str) -> Option<MetricFinding> {
    if measure.is_empty() || set.is_empty() {
        return None;
    }
    Some(MetricFinding {
        head: None,
        eval_name: set.to_owned(),
        split: Some("held-out".to_owned()),
        metric: measure.to_owned(),
        value: number(v, candidate)?,
        baseline: number(v, reference),
    })
}

fn items<'a>(v: &'a Value, key: &str) -> impl Iterator<Item = &'a Value> {
    v.get(key).and_then(Value::as_array).into_iter().flatten()
}

/// The trimmed text at `pointer`, or the empty string.
fn text<'a>(v: &'a Value, pointer: &str) -> &'a str {
    v.pointer(pointer).and_then(Value::as_str).unwrap_or_default().trim()
}

/// The finite number at `pointer`, with four decimals.
fn number(v: &Value, pointer: &str) -> Option<String> {
    v.pointer(pointer).and_then(Value::as_f64).filter(|n| n.is_finite()).map(|n| format!("{n:.4}"))
}
