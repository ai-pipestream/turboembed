//! Deterministic evaluation of all five card quality score parts.

use super::bundle::{ManifestEvidence, RecipeEvidence};
use super::hf_card::{HfCardOptions, draft_card};
use super::index_block::IndexText;
use super::markdown::ParsedCard;
use super::text::{has_incomplete_data_caveat, scan_prose_metric};
use super::{
    CardEvidence, CardQualityScore, CardScorePart, EVAL_RECEIPTS_WEIGHT, HARDWARE_RECORDS_WEIGHT,
    LICENCE_AND_DATA_WEIGHT, METRICS_WEIGHT, RECIPE_CARD, RECIPE_GATE, REVISION_NOTES_WEIGHT, SCORE_MAX, ScorePartId,
};
use crate::index::{Artifact, Format, Kind, MANIFEST, TrainingData};
use crate::licence::{Licence, LicenceClass};

/// Points for named training data or source provenance.
const FULL_DATA_PTS: u8 = 15;
/// Points for provenance that is partial or carries a caveat.
const PARTIAL_DATA_PTS: u8 = 8;

pub(super) fn evaluate(artifact: &Artifact, evidence: &CardEvidence<'_>) -> CardQualityScore {
    let known_datasets: Vec<&str> = artifact.trained_on.iter().map(|t| t.name.as_str()).collect();
    let card = evidence
        .card_markdown
        .map(|md| ParsedCard::parse(md, &known_datasets, &IndexText::of(artifact)))
        .unwrap_or_default();
    let (manifest, recipe) = bundle_evidence(artifact, evidence, &card);
    // The card the entry and its verified files render to notes a caveat
    // whether or not a card was given, and a given card cannot unsay it. A
    // given card notes one in its own text, never in a score section.
    let rendered = draft_card(artifact, &HfCardOptions { evidence: *evidence, ..Default::default() });
    let caveat = has_incomplete_data_caveat(&rendered) || card.has_incomplete_data_caveat;

    let parts = [
        score_metrics(artifact, &card, &manifest, &recipe, &known_datasets),
        score_licence_and_data(artifact, &card, caveat),
        score_eval_receipts(artifact, &card, &manifest, &recipe),
        score_hardware_records(artifact, &card, &manifest),
        score_revision_notes(artifact, &card),
    ];
    let total = parts.iter().map(|p| p.earned).sum();
    CardQualityScore { total, max: SCORE_MAX, source: evidence.source(), parts }
}

/// What the bundle's own files document. A verified file speaks for itself.
/// Without one, the lines a rendered card copied from it do, as long as the
/// index lists the file.
fn bundle_evidence(
    artifact: &Artifact,
    evidence: &CardEvidence<'_>,
    card: &ParsedCard,
) -> (ManifestEvidence, RecipeEvidence) {
    let lists = |name: &str| artifact.files.iter().any(|f| f.path.as_str() == name);
    let manifest = match evidence.manifest_json {
        Some(bytes) => ManifestEvidence::parse(bytes),
        None if lists(MANIFEST) => ManifestEvidence::from_lines(&card.evidence_lines),
        None => ManifestEvidence::default(),
    };
    let unread: Vec<&str> = [(RECIPE_GATE, evidence.gate_json), (RECIPE_CARD, evidence.card_json)]
        .into_iter()
        .filter_map(|(name, bytes)| (bytes.is_none() && lists(name)).then_some(name))
        .collect();
    let mut recipe = RecipeEvidence::parse(evidence.card_json, evidence.gate_json);
    recipe.gate = recipe.gate.or_else(|| RecipeEvidence::gate_from_lines(&card.evidence_lines, &unread));
    (manifest, recipe)
}

fn score_metrics(
    artifact: &Artifact,
    card: &ParsedCard,
    manifest: &ManifestEvidence,
    recipe: &RecipeEvidence,
    known_datasets: &[&str],
) -> CardScorePart {
    let documented = manifest.metrics.first().or(recipe.metric.as_ref()).or(card.metrics.first());
    if let Some(m) = documented {
        return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
    }
    let mut unpaired = card.has_unpaired_metric;
    for text in [artifact.attribution.as_deref(), artifact.description.as_deref()].into_iter().flatten() {
        let (found, text_unpaired) = scan_prose_metric(text, known_datasets);
        if let Some(m) = found {
            return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
        }
        unpaired |= text_unpaired;
    }
    if let Some(m) = card.frontmatter_metrics.first() {
        return part(ScorePartId::Metrics, METRICS_WEIGHT, m.summary());
    }
    let why = if unpaired {
        "metric value present without a named evaluation dataset or split"
    } else {
        "no evaluation metrics against a named eval"
    };
    part(ScorePartId::Metrics, 0, why)
}

/// `caveat` tells whether the card the entry renders to, or the card given,
/// notes an incomplete data disclosure. A score that counts one says so in
/// words that are no caveat themselves.
fn score_licence_and_data(artifact: &Artifact, card: &ParsedCard, caveat: bool) -> CardScorePart {
    const OWN_LICENCE_PTS: u8 = 10;

    let attr_text = artifact.attribution.as_deref().map(str::trim).unwrap_or("");
    let own_licence_ok = artifact.license.class() != LicenceClass::Refused
        && !artifact.license_terms.as_str().trim().is_empty()
        && (!artifact.requires_attribution() || !attr_text.is_empty());

    let own_pts = if own_licence_ok { OWN_LICENCE_PTS } else { 0 };
    let named = !attr_text.is_empty() || card.has_training_data_section;
    let (data_pts, data_note) = match artifact.kind {
        Kind::Dataset if named => (data_pts(caveat), "dataset source provenance named".to_owned()),
        Kind::Dataset => (0, "no dataset source provenance recorded".to_owned()),
        Kind::Lexicon if artifact.trained_on.is_empty() && named => {
            (data_pts(caveat), "hand-crafted lexicon provenance named".to_owned())
        }
        Kind::Lexicon if artifact.trained_on.is_empty() => (0, "no lexicon source provenance recorded".to_owned()),
        Kind::Model | Kind::Head | Kind::Centroids | Kind::Lexicon => score_training_lineage(artifact, card, caveat),
    };

    let earned = (own_pts + data_pts).min(LICENCE_AND_DATA_WEIGHT);
    let lic_note = if own_licence_ok {
        format!("licence {}", artifact.license)
    } else {
        "missing or refused artifact licence/attribution".to_owned()
    };
    let caveat_note = if caveat { "; data disclosure noted as incomplete" } else { "" };
    part(ScorePartId::LicenceAndData, earned, format!("{lic_note}; {data_note}{caveat_note}"))
}

/// Points for provenance that is named, with or without a caveat.
const fn data_pts(caveat: bool) -> u8 {
    if caveat { PARTIAL_DATA_PTS } else { FULL_DATA_PTS }
}

fn score_training_lineage(artifact: &Artifact, card: &ParsedCard, caveat: bool) -> (u8, String) {
    let all_valid = !artifact.trained_on.is_empty()
        && artifact.trained_on.iter().all(|t| {
            !t.name.trim().is_empty()
                && t.license.class() != LicenceClass::Refused
                && !t.license_terms.as_str().trim().is_empty()
        });

    let concrete_datasets: Vec<&TrainingData> =
        artifact.trained_on.iter().filter(|t| is_concrete_training_dataset(artifact, t)).collect();

    let card_names_dataset = card.has_training_data_section || !card.frontmatter_datasets.is_empty();

    if all_valid && (!concrete_datasets.is_empty() || card_names_dataset) {
        let names: Vec<String> =
            concrete_datasets.iter().take(2).map(|t| format!("{} ({})", t.name, t.license)).collect();
        let summary = if names.is_empty() {
            "training dataset named on card".to_owned()
        } else {
            format!("trained on {}", names.join(", "))
        };
        (data_pts(caveat), summary)
    } else if all_valid {
        (
            PARTIAL_DATA_PTS,
            format!("base lineage {} named without an explicit training corpus", artifact.trained_on[0].name),
        )
    } else if card_names_dataset {
        (data_pts(caveat), "training dataset named on card".to_owned())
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

fn score_eval_receipts(
    artifact: &Artifact,
    card: &ParsedCard,
    manifest: &ManifestEvidence,
    recipe: &RecipeEvidence,
) -> CardScorePart {
    const PINNED_REF_PTS: u8 = 10;
    const LINKED_RECEIPT_PTS: u8 = 10;

    let pinned_file =
        artifact.files.iter().map(|f| f.path.as_str()).find(|path| {
            matches!(*path, "reference/reference.safetensors" | RECIPE_GATE | "receipt.json" | RECIPE_CARD)
        });
    let pinned = pinned_file.or(manifest.reference_file.as_deref());
    let receipts = || card.receipt_links.iter().filter(|l| !l.target.ends_with("reference.safetensors"));
    let card_link = receipts().next().map(|l| &l.target);
    let pinned_link = receipts().find(|l| l.pinned).map(|l| &l.target);

    // The receipt that names an evaluation, and whether it is pinned by a
    // digest of its own.
    let (receipt, receipt_pinned) = if let Some(link) = pinned_link {
        (Some(format!("evaluation receipt linked ({link}) with pinned digest")), true)
    } else if let Some(gate) = &recipe.gate {
        (Some(format!("verified {} evaluation receipt present", gate.file)), true)
    } else if !manifest.provenance_receipts.is_empty() {
        (Some(format!("{MANIFEST} head_provenance receipt present")), false)
    } else if let Some(link) = card_link {
        (Some(format!("evaluation receipt referenced ({link}) without pinned digest")), false)
    } else if let Some(file) = pinned_file.filter(|f| matches!(*f, RECIPE_GATE | "receipt.json")) {
        (Some(format!("evaluation receipt file {file} in artifact")), false)
    } else {
        (None, false)
    };

    match (pinned, receipt) {
        (_, Some(receipt)) if receipt_pinned => part(ScorePartId::EvalReceipts, EVAL_RECEIPTS_WEIGHT, receipt),
        (Some(path), Some(receipt)) => {
            part(ScorePartId::EvalReceipts, EVAL_RECEIPTS_WEIGHT, format!("{path} pinned; {receipt}"))
        }
        (Some(path), None) => {
            part(ScorePartId::EvalReceipts, PINNED_REF_PTS, format!("{path} pinned; no evaluation receipt linked"))
        }
        (None, Some(receipt)) => {
            part(ScorePartId::EvalReceipts, LINKED_RECEIPT_PTS, format!("{receipt}; no parity reference pinned"))
        }
        (None, None) => part(ScorePartId::EvalReceipts, 0, "no evaluation receipt or parity reference linked"),
    }
}

fn score_hardware_records(artifact: &Artifact, card: &ParsedCard, manifest: &ManifestEvidence) -> CardScorePart {
    const DECLARED_TARGET_PTS: u8 = 10;

    if let Some(measured) = card.hardware_measured.as_deref() {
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
    if !manifest.backends.is_empty() {
        return part(
            ScorePartId::HardwareRecords,
            DECLARED_TARGET_PTS,
            format!(
                "manifest declares hardware backends ({}); no measured device benchmark record",
                manifest.backends.join(", ")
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
    if let Some(declared) = card.hardware_declared.as_deref() {
        return part(
            ScorePartId::HardwareRecords,
            DECLARED_TARGET_PTS,
            format!("{declared}; no measured device benchmark record"),
        );
    }
    part(ScorePartId::HardwareRecords, 0, "no hardware execution records or compiled device targets")
}

fn score_revision_notes(artifact: &Artifact, card: &ParsedCard) -> CardScorePart {
    let valid_index_revisions =
        !artifact.revisions.is_empty() && artifact.revisions.iter().all(|r| r.reason.trim().len() >= 3);
    if valid_index_revisions {
        let detail = match artifact.active_revision() {
            Some(rev) => format!("revision {}: {}", rev.date, rev.reason),
            None => format!("{} dated revision(s) recorded in index", artifact.revisions.len()),
        };
        return part(ScorePartId::RevisionNotes, REVISION_NOTES_WEIGHT, detail);
    }
    if let Some(note) = card.revision_note.as_deref() {
        return part(ScorePartId::RevisionNotes, REVISION_NOTES_WEIGHT, format!("card revision note: {note}"));
    }
    part(ScorePartId::RevisionNotes, 0, "no revisions or card revision notes recorded")
}

fn part(id: ScorePartId, earned: u8, detail: impl Into<String>) -> CardScorePart {
    CardScorePart { part: id, earned, weight: id.weight(), detail: detail.into() }
}
