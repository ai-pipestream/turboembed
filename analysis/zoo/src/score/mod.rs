//! Deterministic quality scoring and Hugging Face card rendering for zoo entries.
//!
//! A card quality score measures what an [`Artifact`] and its accompanying
//! card or bundle metadata document across five weighted parts summing to
//! [`SCORE_MAX`] (`100`):
//!
//! 1. [`ScorePartId::Metrics`] (`25`): quantitative metrics against a named
//!    evaluation benchmark, dataset, or held-out split.
//! 2. [`ScorePartId::LicenceAndData`] (`25`): the artifact's own SPDX licence
//!    and terms (`10`) plus named training data or source provenance (`15`).
//! 3. [`ScorePartId::EvalReceipts`] (`20`): pinned reference or gate files
//!    (`10`) and linked or embedded evaluation receipts (`10`).
//! 4. [`ScorePartId::HardwareRecords`] (`20`): measured hardware execution or
//!    benchmark records (`20`), or declared/compiled hardware targets (`10`).
//! 5. [`ScorePartId::RevisionNotes`] (`10`): chronological index revisions
//!    with reasons or a card revision-notes section.
//!
//! Scores are always computed from [`Artifact`] metadata and optional
//! [`CardEvidence`], never stored in `zoo.json` or read back from a rendered
//! score block.

mod bundle;
mod frontmatter;
mod hf_card;
mod index_block;
mod markdown;
mod measure;
mod receipts;
mod rendered;
mod rules;
mod said;
mod status;
mod strip;
mod structure;
mod text;
mod visible;
mod words;

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::ZooError;
use crate::fetch::status::{Local, dirs_exist, local_file};
use crate::index::{Artifact, ArtifactId, Index, Kind, MANIFEST};
use crate::licence::LicenceClass;

pub use hf_card::{
    HfCardOptions, HfEvalRow, HfHardwareRow, HfReceiptLink, HfRevisionNote, render_hugging_face_card,
    render_score_section, upsert_score_section, upsert_score_section_with,
};
pub use strip::strip_rendered_score_section;
pub use text::MetricFinding;

/// Maximum possible card quality score across all five parts.
pub const SCORE_MAX: u8 = 100;
/// Weight of [`ScorePartId::Metrics`].
pub const METRICS_WEIGHT: u8 = 25;
/// Weight of [`ScorePartId::LicenceAndData`].
pub const LICENCE_AND_DATA_WEIGHT: u8 = 25;
/// Weight of [`ScorePartId::EvalReceipts`].
pub const EVAL_RECEIPTS_WEIGHT: u8 = 20;
/// Weight of [`ScorePartId::HardwareRecords`].
pub const HARDWARE_RECORDS_WEIGHT: u8 = 20;
/// Weight of [`ScorePartId::RevisionNotes`].
pub const REVISION_NOTES_WEIGHT: u8 = 10;

/// Start marker around the rendered score block on Hugging Face cards.
pub const SCORE_MARKER_START: &str = "<!-- turbo-zoo:card-quality-score:start -->";
/// End marker around the rendered score block on Hugging Face cards.
pub const SCORE_MARKER_END: &str = "<!-- turbo-zoo:card-quality-score:end -->";

const CARD_README: &str = "README.md";
const RECIPE_CARD: &str = "card.json";
const RECIPE_GATE: &str = "gate.json";

/// Identifier of each weighted dimension in [`CardQualityScore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScorePartId {
    /// Metrics against a named evaluation benchmark, corpus, or split.
    Metrics,
    /// Artifact licence and training-data or corpus provenance named.
    LicenceAndData,
    /// Pinned parity reference and linked evaluation receipts.
    EvalReceipts,
    /// Hardware execution records or compiled device targets present.
    HardwareRecords,
    /// Dated revision reasons or card revision notes present.
    RevisionNotes,
}

impl ScorePartId {
    /// All five score parts in canonical display and evaluation order.
    pub const ALL: [ScorePartId; 5] = [
        ScorePartId::Metrics,
        ScorePartId::LicenceAndData,
        ScorePartId::EvalReceipts,
        ScorePartId::HardwareRecords,
        ScorePartId::RevisionNotes,
    ];

    /// Machine-readable snake_case identifier.
    pub const fn name(self) -> &'static str {
        match self {
            ScorePartId::Metrics => "metrics",
            ScorePartId::LicenceAndData => "licence_and_data",
            ScorePartId::EvalReceipts => "eval_receipts",
            ScorePartId::HardwareRecords => "hardware_records",
            ScorePartId::RevisionNotes => "revision_notes",
        }
    }

    /// Human-readable description matching the documented scoring rule.
    pub const fn label(self) -> &'static str {
        match self {
            ScorePartId::Metrics => "metrics against a named eval",
            ScorePartId::LicenceAndData => "licence and training data named",
            ScorePartId::EvalReceipts => "eval receipts linked",
            ScorePartId::HardwareRecords => "hardware records present",
            ScorePartId::RevisionNotes => "revision notes",
        }
    }

    /// Maximum points available for this part.
    pub const fn weight(self) -> u8 {
        match self {
            ScorePartId::Metrics => METRICS_WEIGHT,
            ScorePartId::LicenceAndData => LICENCE_AND_DATA_WEIGHT,
            ScorePartId::EvalReceipts => EVAL_RECEIPTS_WEIGHT,
            ScorePartId::HardwareRecords => HARDWARE_RECORDS_WEIGHT,
            ScorePartId::RevisionNotes => REVISION_NOTES_WEIGHT,
        }
    }
}

impl fmt::Display for ScorePartId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Which inputs contributed to a computed [`CardQualityScore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScoreSource {
    /// Computed solely from the [`Artifact`] index entry.
    #[serde(rename = "index")]
    IndexOnly,
    /// Computed from the [`Artifact`] index entry plus verified cached files.
    #[serde(rename = "index+cache")]
    IndexAndCache,
    /// Computed from the [`Artifact`] index entry plus explicit card inputs.
    #[serde(rename = "index+card")]
    IndexAndCard,
}

impl ScoreSource {
    /// Canonical short name printed by CLI output and JSON reports.
    pub const fn as_str(self) -> &'static str {
        match self {
            ScoreSource::IndexOnly => "index",
            ScoreSource::IndexAndCache => "index+cache",
            ScoreSource::IndexAndCard => "index+card",
        }
    }
}

impl fmt::Display for ScoreSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Earned points, maximum weight, and explanation for one [`ScorePartId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardScorePart {
    pub part: ScorePartId,
    pub earned: u8,
    pub weight: u8,
    pub detail: String,
}

impl CardScorePart {
    /// Whether this part earned any points (`earned > 0`).
    pub const fn is_present(&self) -> bool {
        self.earned > 0
    }

    /// Whether this part earned its full weight (`earned == weight`).
    pub const fn is_full(&self) -> bool {
        self.earned == self.weight
    }
}

/// Computed card quality score (`0..=100`) and its five weighted parts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardQualityScore {
    pub total: u8,
    pub max: u8,
    pub source: ScoreSource,
    pub parts: [CardScorePart; 5],
}

impl CardQualityScore {
    /// Returns the part matching `id`.
    pub fn get(&self, id: ScorePartId) -> &CardScorePart {
        match id {
            ScorePartId::Metrics => &self.parts[0],
            ScorePartId::LicenceAndData => &self.parts[1],
            ScorePartId::EvalReceipts => &self.parts[2],
            ScorePartId::HardwareRecords => &self.parts[3],
            ScorePartId::RevisionNotes => &self.parts[4],
        }
    }

    /// Score for [`ScorePartId::Metrics`].
    pub fn metrics(&self) -> &CardScorePart {
        &self.parts[0]
    }

    /// Score for [`ScorePartId::LicenceAndData`].
    pub fn licence_and_data(&self) -> &CardScorePart {
        &self.parts[1]
    }

    /// Score for [`ScorePartId::EvalReceipts`].
    pub fn eval_receipts(&self) -> &CardScorePart {
        &self.parts[2]
    }

    /// Score for [`ScorePartId::HardwareRecords`].
    pub fn hardware_records(&self) -> &CardScorePart {
        &self.parts[3]
    }

    /// Score for [`ScorePartId::RevisionNotes`].
    pub fn revision_notes(&self) -> &CardScorePart {
        &self.parts[4]
    }
}

/// Optional borrowed card and bundle files inspected alongside an [`Artifact`].
#[derive(Debug, Clone, Copy, Default)]
pub struct CardEvidence<'a> {
    pub card_markdown: Option<&'a str>,
    pub manifest_json: Option<&'a [u8]>,
    pub card_json: Option<&'a [u8]>,
    pub gate_json: Option<&'a [u8]>,
    pub from_cache: bool,
}

impl<'a> CardEvidence<'a> {
    /// Evidence carrying a Markdown model card (`README.md`).
    pub const fn with_markdown(card_markdown: &'a str) -> Self {
        CardEvidence {
            card_markdown: Some(card_markdown),
            manifest_json: None,
            card_json: None,
            gate_json: None,
            from_cache: false,
        }
    }

    pub(crate) const fn source(&self) -> ScoreSource {
        if self.card_markdown.is_none()
            && self.manifest_json.is_none()
            && self.card_json.is_none()
            && self.gate_json.is_none()
        {
            ScoreSource::IndexOnly
        } else if self.from_cache {
            ScoreSource::IndexAndCache
        } else {
            ScoreSource::IndexAndCard
        }
    }
}

/// Owned card and bundle evidence loaded from a local zoo cache directory.
#[derive(Debug, Clone, Default)]
pub struct OwnedCardEvidence {
    pub card_markdown: Option<String>,
    pub manifest_json: Option<Vec<u8>>,
    pub card_json: Option<Vec<u8>>,
    pub gate_json: Option<Vec<u8>>,
    from_cache: bool,
}

impl OwnedCardEvidence {
    /// Borrows this evidence for scoring or card rendering.
    pub fn as_evidence(&self) -> CardEvidence<'_> {
        CardEvidence {
            card_markdown: self.card_markdown.as_deref(),
            manifest_json: self.manifest_json.as_deref(),
            card_json: self.card_json.as_deref(),
            gate_json: self.gate_json.as_deref(),
            from_cache: self.from_cache,
        }
    }

    /// Reads verified files (`README.md`, `manifest.json`, `card.json`,
    /// `gate.json`) for `artifact` from `cache_root` when already cached and
    /// digest-verified. Performs no network request and creates no directory.
    pub fn from_cache_dir(artifact: &Artifact, cache_root: &Path) -> Result<Option<Self>, ZooError> {
        let cache_name = artifact.cache_dir_name();
        let mut out = OwnedCardEvidence { from_cache: true, ..Default::default() };
        let mut any = false;
        for name in [CARD_README, MANIFEST, RECIPE_CARD, RECIPE_GATE] {
            let Some(file) = artifact.files.iter().find(|f| f.path.as_str() == name) else {
                continue;
            };
            if !dirs_exist(cache_root, cache_name.as_ref(), file.path.as_str())? {
                continue;
            }
            let path = cache_root.join(cache_name.as_ref()).join(file.path.as_str());
            if !matches!(local_file(artifact, file, &path)?, Local::Verified) {
                continue;
            }
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            match name {
                CARD_README => {
                    if let Ok(text) = String::from_utf8(bytes) {
                        out.card_markdown = Some(text);
                        any = true;
                    }
                }
                MANIFEST => {
                    out.manifest_json = Some(bytes);
                    any = true;
                }
                RECIPE_CARD => {
                    out.card_json = Some(bytes);
                    any = true;
                }
                RECIPE_GATE => {
                    out.gate_json = Some(bytes);
                    any = true;
                }
                _ => {}
            }
        }
        Ok(any.then_some(out))
    }
}

/// One catalog entry's computed quality score in a catalog-wide report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactScoreReport {
    pub id: ArtifactId,
    pub version: String,
    pub kind: Kind,
    pub class: LicenceClass,
    pub score: CardQualityScore,
}

/// Aggregate summary and per-entry breakdown across an [`Index`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogScoreReport {
    pub total_entries: usize,
    pub min_score: u8,
    pub max_score: u8,
    pub mean_score_tenths: u16,
    pub histogram: BTreeMap<u8, usize>,
    pub entries: Vec<ArtifactScoreReport>,
}

impl Artifact {
    /// Computes this artifact's card quality score from index metadata alone.
    pub fn card_quality_score(&self) -> CardQualityScore {
        rules::evaluate(self, &CardEvidence::default())
    }

    /// Computes this artifact's card quality score from index metadata and
    /// `card_markdown` (`README.md`), ignoring any rendered score block.
    pub fn card_quality_score_with_card(&self, card_markdown: &str) -> CardQualityScore {
        rules::evaluate(self, &CardEvidence::with_markdown(card_markdown))
    }

    /// Computes this artifact's card quality score from index metadata and
    /// `evidence`.
    pub fn card_quality_score_with(&self, evidence: &CardEvidence<'_>) -> CardQualityScore {
        rules::evaluate(self, evidence)
    }
}

impl Index {
    /// Computes the card quality score of every active entry in `self.latest()`,
    /// in index order, together with summary statistics and a score histogram.
    pub fn card_scores(&self) -> CatalogScoreReport {
        let mut histogram = BTreeMap::new();
        let mut entries = Vec::with_capacity(self.latest().len());
        let mut sum: u64 = 0;
        let mut min_score = u8::MAX;
        let mut max_score = 0u8;
        for a in self.latest() {
            let score = a.card_quality_score();
            min_score = min_score.min(score.total);
            max_score = max_score.max(score.total);
            sum += u64::from(score.total);
            *histogram.entry(score.total).or_insert(0) += 1;
            entries.push(ArtifactScoreReport {
                id: a.id.clone(),
                version: a.display_version().into_owned(),
                kind: a.kind,
                class: a.class,
                score,
            });
        }
        let count = entries.len();
        let (min_score, mean_score_tenths) = if count == 0 {
            (0, 0)
        } else {
            let tenths = ((sum * 10 + (count as u64 / 2)) / count as u64) as u16;
            (min_score, tenths)
        };
        CatalogScoreReport { total_entries: count, min_score, max_score, mean_score_tenths, histogram, entries }
    }
}
