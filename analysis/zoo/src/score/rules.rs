//! Deterministic evaluation of all five card quality score parts.

use super::markdown::ParsedCard;
use super::text::{MetricFinding, scan_prose_metric};
use super::{
    CardEvidence, CardQualityScore, CardScorePart, EVAL_RECEIPTS_WEIGHT, HARDWARE_RECORDS_WEIGHT,
    LICENCE_AND_DATA_WEIGHT, METRICS_WEIGHT, REVISION_NOTES_WEIGHT, SCORE_MAX, ScorePartId,
};
use crate::index::{Artifact, Format, Kind, MANIFEST, TrainingData};
use crate::licence::{Licence, LicenceClass};

#[derive(Debug, Clone)]
pub(super) struct ProvenanceReceipt {
    pub commit: String,
    pub corpus_sha256: String,
}

#[derive(Default)]
pub(super) struct ManifestEvidence {
    pub metrics: Vec<MetricFinding>,
    pub provenance_receipts: Vec<ProvenanceReceipt>,
    pub reference_file: Option<String>,
    pub reference_sha256: Option<String>,
    pub backends: Vec<String>,
}

impl ManifestEvidence {
    pub(super) fn parse(bytes: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        let mut out = ManifestEvidence::default();
        if let Some(ref_path) =
            v.pointer("/reference/file").and_then(|f| f.as_str()).map(str::trim).filter(|s| !s.is_empty())
        {
            out.reference_file = Some(ref_path.to_owned());
            out.reference_sha256 = v.get("files").and_then(|f| f.as_array()).and_then(|files| {
                files.iter().find_map(|item| {
                    let p = item.get("path").and_then(|s| s.as_str())?;
                    let sha = item.get("sha256").and_then(|s| s.as_str())?;
                    (p == ref_path && is_hex64(sha)).then(|| sha.to_owned())
                })
            });
        }
        if let Some(prov) = v.get("head_provenance").and_then(|p| p.as_array()) {
            for item in prov {
                let head = item.get("head").and_then(|s| s.as_str()).unwrap_or("").trim();
                let metric = item.get("metric").and_then(|s| s.as_str()).unwrap_or("").trim();
                let corpus_name = item.get("corpus_name").and_then(|s| s.as_str()).unwrap_or("").trim();
                let corpus_id = item.get("corpus_id").and_then(|s| s.as_str()).unwrap_or("").trim();
                let commit = item.get("commit").and_then(|s| s.as_str()).unwrap_or("").trim();
                let corpus_sha = item.get("corpus_sha256").and_then(|s| s.as_str()).unwrap_or("").trim();
                let enc_sha = item.get("encoder_manifest_sha256").and_then(|s| s.as_str()).unwrap_or("").trim();
                let test_score = item.get("test_score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
                let base_score = item.get("baseline_score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
                let eval_name = if !corpus_name.is_empty() { corpus_name } else { corpus_id };
                if !metric.is_empty()
                    && !eval_name.is_empty()
                    && let Some(score) = test_score
                {
                    out.metrics.push(MetricFinding {
                        head: (!head.is_empty()).then(|| head.to_owned()),
                        eval_name: eval_name.to_owned(),
                        split: Some("test".to_owned()),
                        metric: metric.to_owned(),
                        value: format!("{score:.4}"),
                        baseline: base_score.map(|b| format!("{b:.4}")),
                    });
                }
                if !commit.is_empty() && is_hex64(corpus_sha) && is_hex64(enc_sha) {
                    out.provenance_receipts
                        .push(ProvenanceReceipt { commit: commit.to_owned(), corpus_sha256: corpus_sha.to_owned() });
                }
            }
        }
        if let Some(artifacts) = v.get("artifacts").and_then(|a| a.as_array()) {
            for art in artifacts {
                if let Some(list) = art.get("backends").and_then(|b| b.as_array()) {
                    for backend in list.iter().filter_map(|b| b.as_str()) {
                        let clean = backend.trim();
                        if !clean.is_empty() && !out.backends.iter().any(|e| e == clean) {
                            out.backends.push(clean.to_owned());
                        }
                    }
                }
                if let Some(fmt) = art.get("format").and_then(|f| f.as_str()) {
                    let implied = match fmt {
                        "FORMAT_HEF" => Some("hailo"),
                        "FORMAT_OPENVINO_IR" => Some("npu"),
                        _ => None,
                    };
                    if let Some(b) = implied
                        && !out.backends.iter().any(|e| e == b)
                    {
                        out.backends.push(b.to_owned());
                    }
                }
            }
        }
        Some(out)
    }
}

#[derive(Default)]
pub(super) struct RecipeEvidence {
    pub metric: Option<MetricFinding>,
    pub gate_receipt: Option<(&'static str, String)>,
}

impl RecipeEvidence {
    pub(super) fn parse(card_json: Option<&[u8]>, gate_json: Option<&[u8]>) -> Self {
        let mut out = RecipeEvidence::default();
        if let Some(bytes) = card_json
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes)
        {
            let corpus = v.pointer("/corpus/name").and_then(|s| s.as_str()).unwrap_or("").trim();
            let corpus_sha = v.pointer("/corpus/corpus_sha256").and_then(|s| s.as_str()).unwrap_or("");
            let ref_sha = v.pointer("/gate/reference_sha256").and_then(|s| s.as_str()).unwrap_or("");
            let cand = v.pointer("/gate/candidate_score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
            let base = v.pointer("/gate/reference_score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
            if !corpus.is_empty()
                && let Some(score) = cand
            {
                out.metric = Some(MetricFinding {
                    head: None,
                    eval_name: corpus.to_owned(),
                    split: Some("held-out".to_owned()),
                    metric: "gate_score".to_owned(),
                    value: format!("{score:.4}"),
                    baseline: base.map(|b| format!("{b:.4}")),
                });
            }
            if is_hex64(corpus_sha) && is_hex64(ref_sha) {
                out.gate_receipt = Some(("card.json", ref_sha.to_owned()));
            }
        }
        if let Some(bytes) = gate_json
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(bytes)
        {
            let ref_sha = v.pointer("/reference/sha256").and_then(|s| s.as_str()).unwrap_or("");
            let cand = v.pointer("/result/candidate/score").and_then(|n| n.as_f64()).filter(|n| n.is_finite());
            if is_hex64(ref_sha) && cand.is_some() {
                out.gate_receipt = Some(("gate.json", ref_sha.to_owned()));
            }
        }
        out
    }
}

pub(super) fn evaluate(artifact: &Artifact, evidence: &CardEvidence<'_>) -> CardQualityScore {
    let known_datasets: Vec<&str> = artifact.trained_on.iter().map(|t| t.name.as_str()).collect();
    let parsed_card = evidence.card_markdown.map(|md| ParsedCard::parse(md, &known_datasets));
    let manifest_ev = evidence.manifest_json.and_then(ManifestEvidence::parse);
    let recipe_ev = RecipeEvidence::parse(evidence.card_json, evidence.gate_json);

    let parts = [
        score_metrics(artifact, parsed_card.as_ref(), manifest_ev.as_ref(), &recipe_ev, &known_datasets),
        score_licence_and_data(artifact, parsed_card.as_ref()),
        score_eval_receipts(artifact, parsed_card.as_ref(), manifest_ev.as_ref(), &recipe_ev),
        score_hardware_records(artifact, parsed_card.as_ref(), manifest_ev.as_ref()),
        score_revision_notes(artifact, parsed_card.as_ref()),
    ];
    let total = parts.iter().map(|p| p.earned).sum();
    CardQualityScore { total, max: SCORE_MAX, source: evidence.source(), parts }
}

fn score_metrics(
    artifact: &Artifact,
    card: Option<&ParsedCard>,
    manifest: Option<&ManifestEvidence>,
    recipe: &RecipeEvidence,
    known_datasets: &[&str],
) -> CardScorePart {
    if let Some(m) = card.and_then(|c| c.metrics.first()) {
        return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
    }
    if let Some(m) = manifest.and_then(|m| m.metrics.first()) {
        return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
    }
    if let Some(m) = &recipe.metric {
        return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
    }
    let mut unpaired = card.is_some_and(|c| c.has_unpaired_metric);
    for text in [artifact.attribution.as_deref(), artifact.description.as_deref()].into_iter().flatten() {
        let (found, text_unpaired) = scan_prose_metric(text, known_datasets);
        if let Some(m) = found {
            return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
        }
        unpaired |= text_unpaired;
    }
    let why = if unpaired {
        "metric value present without a named evaluation dataset or split"
    } else {
        "no evaluation metrics against a named eval"
    };
    part(ScorePartId::Metrics, 0, why)
}

fn score_licence_and_data(artifact: &Artifact, card: Option<&ParsedCard>) -> CardScorePart {
    const OWN_LICENCE_PTS: u8 = 10;
    const FULL_DATA_PTS: u8 = 15;
    const PARTIAL_DATA_PTS: u8 = 8;

    let attr_text = artifact.attribution.as_deref().map(str::trim).unwrap_or("");
    let own_licence_ok = artifact.license.class() != LicenceClass::Refused
        && !artifact.license_terms.as_str().trim().is_empty()
        && (!artifact.requires_attribution() || !attr_text.is_empty());

    let own_pts = if own_licence_ok { OWN_LICENCE_PTS } else { 0 };
    let caveat = has_incomplete_data_caveat(attr_text) || card.is_some_and(|c| c.has_incomplete_data_caveat);

    let (data_pts, data_note) = match artifact.kind {
        Kind::Dataset => {
            if !attr_text.is_empty() || card.is_some_and(|c| c.has_training_data_section) {
                if caveat {
                    (PARTIAL_DATA_PTS, "corpus provenance carries an unconfirmed-source caveat".to_owned())
                } else {
                    (FULL_DATA_PTS, "dataset source provenance named".to_owned())
                }
            } else {
                (0, "no dataset source provenance recorded".to_owned())
            }
        }
        Kind::Lexicon if artifact.trained_on.is_empty() => {
            if !attr_text.is_empty() || card.is_some_and(|c| c.has_training_data_section) {
                if caveat {
                    (PARTIAL_DATA_PTS, "lexicon provenance carries an unconfirmed-source caveat".to_owned())
                } else {
                    (FULL_DATA_PTS, "hand-crafted lexicon provenance named".to_owned())
                }
            } else {
                (0, "no lexicon source provenance recorded".to_owned())
            }
        }
        Kind::Model | Kind::Head | Kind::Centroids | Kind::Lexicon => score_training_lineage(artifact, card, caveat),
    };

    let earned = (own_pts + data_pts).min(LICENCE_AND_DATA_WEIGHT);
    let lic_note = if own_licence_ok {
        format!("licence {}", artifact.license)
    } else {
        "missing or refused artifact licence/attribution".to_owned()
    };
    part(ScorePartId::LicenceAndData, earned, format!("{lic_note}; {data_note}"))
}

fn score_training_lineage(artifact: &Artifact, card: Option<&ParsedCard>, caveat: bool) -> (u8, String) {
    const FULL_DATA_PTS: u8 = 15;
    const PARTIAL_DATA_PTS: u8 = 8;

    let all_valid = !artifact.trained_on.is_empty()
        && artifact.trained_on.iter().all(|t| {
            !t.name.trim().is_empty()
                && t.license.class() != LicenceClass::Refused
                && !t.license_terms.as_str().trim().is_empty()
        });

    let concrete_datasets: Vec<&TrainingData> =
        artifact.trained_on.iter().filter(|t| is_concrete_training_dataset(artifact, t)).collect();

    let card_names_dataset = card.is_some_and(|c| c.has_training_data_section || !c.frontmatter_datasets.is_empty());

    if all_valid && (!concrete_datasets.is_empty() || card_names_dataset) {
        if caveat {
            let first =
                concrete_datasets.first().map(|t| t.name.as_str()).unwrap_or(artifact.trained_on[0].name.as_str());
            (PARTIAL_DATA_PTS, format!("trained on {first}, with incomplete upstream disclosure noted"))
        } else {
            let names: Vec<String> =
                concrete_datasets.iter().take(2).map(|t| format!("{} ({})", t.name, t.license)).collect();
            let summary = if names.is_empty() {
                "training dataset named on card".to_owned()
            } else {
                format!("trained on {}", names.join(", "))
            };
            (FULL_DATA_PTS, summary)
        }
    } else if all_valid {
        (
            PARTIAL_DATA_PTS,
            format!("base lineage {} named without an explicit training corpus", artifact.trained_on[0].name),
        )
    } else if card_names_dataset {
        let pts = if caveat { PARTIAL_DATA_PTS } else { FULL_DATA_PTS };
        (pts, "training dataset named on card".to_owned())
    } else if artifact.format == Format::Sentencepiece && artifact.component.is_none() {
        (0, "standalone tokenizer entry lists no training corpus".to_owned())
    } else {
        (0, "trained_on is empty and card names no training data".to_owned())
    }
}

/// Distinguishes a concrete training corpus from a base encoder checkpoint on
/// Hugging Face (`https://huggingface.co/<owner>/<model>`) or a self-referential
/// `LicenseRef-RestrictedPublic` link pointing back to the model's own card.
fn is_concrete_training_dataset(artifact: &Artifact, data: &TrainingData) -> bool {
    if data.license == Licence::RestrictedPublic && data.license_terms == artifact.license_terms {
        return false;
    }
    let url = data.license_terms.as_str();
    if let Some(rest) = url.strip_prefix("https://huggingface.co/") {
        let first_seg = rest.split('/').next().unwrap_or("");
        if first_seg != "datasets" {
            return false;
        }
    }
    true
}

fn has_incomplete_data_caveat(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("does not enumerate")
        || lower.contains("source is unconfirmed")
        || lower.contains("states no source")
}

fn score_eval_receipts(
    artifact: &Artifact,
    card: Option<&ParsedCard>,
    manifest: Option<&ManifestEvidence>,
    recipe: &RecipeEvidence,
) -> CardScorePart {
    const PINNED_REF_PTS: u8 = 10;
    const LINKED_RECEIPT_PTS: u8 = 10;

    let has_manifest_file = artifact.files.iter().any(|f| f.path.as_str() == MANIFEST);
    let has_recipe_file = artifact.files.iter().any(|f| matches!(f.path.as_str(), "gate.json" | "card.json"));
    let pinned_file = artifact.files.iter().find(|f| {
        matches!(f.path.as_str(), "reference/reference.safetensors" | "gate.json" | "receipt.json" | "card.json")
    });
    let manifest_has_ref = manifest.is_some_and(|m| m.reference_file.is_some())
        || (has_manifest_file && card.is_some_and(|c| c.has_manifest_reference));
    let manifest_has_prov = manifest.is_some_and(|m| !m.provenance_receipts.is_empty())
        || (has_manifest_file && card.is_some_and(|c| c.has_manifest_head_provenance));
    let recipe_has_gate =
        recipe.gate_receipt.is_some() || (has_recipe_file && card.is_some_and(|c| c.has_verified_gate_receipt));
    let has_pinned_ref = pinned_file.is_some() || manifest_has_ref;

    let card_links: &[String] = card.map_or(&[], |c| c.receipt_links.as_slice());
    let external_card_link = card_links.iter().find(|l| !l.ends_with("reference.safetensors"));
    let has_linked_receipt = manifest_has_prov
        || recipe_has_gate
        || external_card_link.is_some()
        || pinned_file.is_some_and(|f| matches!(f.path.as_str(), "gate.json" | "receipt.json"));

    let card_pinned_receipt = external_card_link.is_some() && card.is_some_and(|c| c.receipt_has_digest);

    if (has_pinned_ref && has_linked_receipt) || card_pinned_receipt || recipe_has_gate {
        let detail = if let Some(link) = external_card_link.filter(|_| card_pinned_receipt) {
            format!("evaluation receipt linked ({link}) with pinned digest")
        } else if manifest_has_prov {
            "reference/reference.safetensors and manifest head_provenance receipt pinned".to_owned()
        } else if recipe_has_gate {
            "verified gate.json evaluation receipt present".to_owned()
        } else if let Some(link) = external_card_link {
            format!("evaluation receipt linked ({link}) with pinned digest")
        } else {
            "pinned evaluation receipt file in artifact".to_owned()
        };
        part(ScorePartId::EvalReceipts, EVAL_RECEIPTS_WEIGHT, detail)
    } else if has_pinned_ref {
        let path = pinned_file.map_or("manifest reference", |f| f.path.as_str());
        part(ScorePartId::EvalReceipts, PINNED_REF_PTS, format!("{path} pinned; no evaluation receipt linked"))
    } else if let Some(link) = card_links.first() {
        part(
            ScorePartId::EvalReceipts,
            LINKED_RECEIPT_PTS,
            format!("evaluation receipt referenced ({link}) without pinned digest"),
        )
    } else {
        part(ScorePartId::EvalReceipts, 0, "no evaluation receipt or parity reference linked")
    }
}

fn score_hardware_records(
    artifact: &Artifact,
    card: Option<&ParsedCard>,
    manifest: Option<&ManifestEvidence>,
) -> CardScorePart {
    const DECLARED_TARGET_PTS: u8 = 10;

    if let Some(measured) = card.and_then(|c| c.hardware_measured.as_deref()) {
        return part(ScorePartId::HardwareRecords, HARDWARE_RECORDS_WEIGHT, format!("measured on {measured}"));
    }

    let compiled_file = artifact.files.iter().find(|f| {
        let p = f.path.as_str();
        p.ends_with(".hef") || p.starts_with("openvino/") || p.ends_with(".xml")
    });
    if let Some(f) = compiled_file {
        return part(
            ScorePartId::HardwareRecords,
            DECLARED_TARGET_PTS,
            format!("compiled accelerator artifact {} pinned; no measured device benchmark record", f.path),
        );
    }
    let has_manifest_file = artifact.files.iter().any(|f| f.path.as_str() == MANIFEST);
    let backends = manifest.map(|m| m.backends.as_slice()).filter(|b| !b.is_empty()).or_else(|| {
        has_manifest_file.then(|| card.map_or(&[][..], |c| c.manifest_backends.as_slice())).filter(|b| !b.is_empty())
    });
    if let Some(backends) = backends {
        return part(
            ScorePartId::HardwareRecords,
            DECLARED_TARGET_PTS,
            format!(
                "manifest declares hardware backends ({}); no measured device benchmark record",
                backends.join(", ")
            ),
        );
    }
    if let Some(tier) = artifact.device_tier {
        return part(
            ScorePartId::HardwareRecords,
            DECLARED_TARGET_PTS,
            format!("explicit {tier} declared; no measured device benchmark record"),
        );
    }
    if let Some(declared) = card.and_then(|c| c.hardware_declared.as_deref()) {
        return part(
            ScorePartId::HardwareRecords,
            DECLARED_TARGET_PTS,
            format!("{declared}; no measured device benchmark record"),
        );
    }
    part(ScorePartId::HardwareRecords, 0, "no hardware execution records or compiled device targets")
}

fn score_revision_notes(artifact: &Artifact, card: Option<&ParsedCard>) -> CardScorePart {
    let valid_index_revisions =
        !artifact.revisions.is_empty() && artifact.revisions.iter().all(|r| r.reason.trim().len() >= 3);
    if valid_index_revisions {
        let detail = match artifact.active_revision() {
            Some(rev) => format!("revision {}: {}", rev.date, rev.reason),
            None => format!("{} dated revision(s) recorded in index", artifact.revisions.len()),
        };
        return part(ScorePartId::RevisionNotes, REVISION_NOTES_WEIGHT, detail);
    }
    if let Some(note) = card.and_then(|c| c.revision_note.as_deref()) {
        return part(ScorePartId::RevisionNotes, REVISION_NOTES_WEIGHT, format!("card revision note: {note}"));
    }
    part(ScorePartId::RevisionNotes, 0, "no revisions or card revision notes recorded")
}

fn part(id: ScorePartId, earned: u8, detail: impl Into<String>) -> CardScorePart {
    CardScorePart { part: id, earned, weight: id.weight(), detail: detail.into() }
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}
