//! PII filtering and consent/policy permission tracking for vocabulary capture.
//!
//! By default (`enabled = true`, `allowed_kinds` empty), any candidate span or
//! context sentence overlapping a `turbo:pii` mention (that was not suppressed
//! by an allow rule in `turbo:pii-candidates`) is excluded from both term
//! evidence and context sentences. Turning off filtering globally or for
//! individual PII kinds requires a non-empty `permission_ref` (consent or policy
//! reference), which is recorded alongside the PII kind on every resulting
//! evidence entry, label, definition, and proposed concept.

use std::collections::{BTreeMap, BTreeSet};

use turbo_analysis::{Document, Key, Span, ViewId};
use turbo_analysis_layers::{Pii, PiiCandidates, PiiDisposition};

use super::error::TrainerError;
use super::span_index::{MergedSpans, SpanCover};

/// Recorded PII kind and policy/consent permission reference attached to
/// evidence, labels, definitions, and concepts derived from an opted-in PII span.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PiiTag {
    /// Wire name of the PII kind (for example `"person"`, `"city"`, `"email"`).
    pub kind: String,
    /// Trimmed consent or policy identifier authorizing capture of this PII kind.
    pub permission_ref: String,
}

impl PiiTag {
    /// Creates a normalized [`PiiTag`].
    pub fn new(kind: impl Into<String>, permission_ref: impl Into<String>) -> Self {
        Self { kind: kind.into().trim().to_ascii_lowercase(), permission_ref: permission_ref.into().trim().to_owned() }
    }
}

/// Per-kind PII opt-out rule paired with its required consent/policy reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PiiKindPolicy {
    /// Built-in or custom PII kind wire name to allow into vocabulary capture.
    pub kind: String,
    /// Required consent or policy reference justifying capture of `kind`.
    pub permission_ref: String,
}

impl PiiKindPolicy {
    /// Creates a per-kind PII opt-out policy.
    pub fn new(kind: impl Into<String>, permission_ref: impl Into<String>) -> Self {
        Self { kind: kind.into(), permission_ref: permission_ref.into() }
    }
}

/// PII filtering settings governing vocabulary evidence capture and recorded on
/// every [`super::OntologyRevision`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PiiFilterConfig {
    /// When `true` (default), all `turbo:pii` spans are filtered except kinds
    /// explicitly listed in `allowed_kinds`. When `false`, all PII kinds are
    /// permitted under `global_permission_ref` (or a matching `allowed_kinds` entry).
    pub enabled: bool,
    /// Required consent or policy reference when `enabled` is set to `false`.
    pub global_permission_ref: Option<String>,
    /// Per-kind opt-outs (for example allowing `"city"` or `"person"` while
    /// keeping `"email"`, `"phone"`, and identifiers filtered).
    pub allowed_kinds: Vec<PiiKindPolicy>,
}

impl Default for PiiFilterConfig {
    fn default() -> Self {
        Self { enabled: true, global_permission_ref: None, allowed_kinds: Vec::new() }
    }
}

impl PiiFilterConfig {
    /// Validates PII filter rules, refusing blank kinds, duplicate per-kind
    /// entries, or missing permission references by exact field name.
    pub fn validate(&self) -> Result<(), TrainerError> {
        if !self.enabled {
            let ok = self.global_permission_ref.as_deref().map(str::trim).is_some_and(|s| !s.is_empty());
            if !ok {
                return Err(TrainerError::PiiPermissionRequired {
                    kind: "*".into(),
                    field: "pii_filter.global_permission_ref",
                });
            }
        } else if let Some(raw) = &self.global_permission_ref
            && raw.trim().is_empty()
        {
            return Err(TrainerError::InvalidConfig {
                field: "pii_filter.global_permission_ref",
                detail: "global_permission_ref must not be blank when set".into(),
            });
        }

        let mut seen = BTreeSet::new();
        for rule in &self.allowed_kinds {
            let kind = rule.kind.trim().to_ascii_lowercase();
            if kind.is_empty() {
                return Err(TrainerError::InvalidConfig {
                    field: "pii_filter.allowed_kinds.kind",
                    detail: "PII kind name must not be empty or blank".into(),
                });
            }
            if !seen.insert(kind.clone()) {
                return Err(TrainerError::InvalidConfig {
                    field: "pii_filter.allowed_kinds.kind",
                    detail: format!("duplicate PII kind policy for '{kind}'"),
                });
            }
            if rule.permission_ref.trim().is_empty() {
                return Err(TrainerError::PiiPermissionRequired {
                    kind,
                    field: "pii_filter.allowed_kinds.permission_ref",
                });
            }
        }
        Ok(())
    }

    /// Returns a normalized copy with trimmed lowercase kind names and trimmed permission references.
    pub fn normalized(&self) -> Result<Self, TrainerError> {
        self.validate()?;
        let mut allowed_kinds: Vec<PiiKindPolicy> = self
            .allowed_kinds
            .iter()
            .map(|r| PiiKindPolicy {
                kind: r.kind.trim().to_ascii_lowercase(),
                permission_ref: r.permission_ref.trim().to_owned(),
            })
            .collect();
        allowed_kinds.sort_by(|a, b| a.kind.cmp(&b.kind));
        Ok(Self {
            enabled: self.enabled,
            global_permission_ref: self.global_permission_ref.as_deref().map(str::trim).map(str::to_owned),
            allowed_kinds,
        })
    }

    /// Evaluates whether a PII mention of `kind_name` is blocked (`None`) or
    /// permitted with the returned [`PiiTag`].
    pub fn check_kind(&self, kind_name: &str) -> Option<PiiTag> {
        let norm_kind = kind_name.trim().to_ascii_lowercase();
        if let Some(policy) = self.allowed_kinds.iter().find(|p| p.kind.trim().eq_ignore_ascii_case(&norm_kind)) {
            return Some(PiiTag::new(norm_kind, &policy.permission_ref));
        }
        if !self.enabled
            && let Some(global) = self.global_permission_ref.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            return Some(PiiTag::new(norm_kind, global));
        }
        None
    }

    /// Evaluates whether every [`PiiTag`] in `tags` remains permitted under `self`,
    /// returning the sorted, deduplicated effective [`PiiTag`]s with `self`'s active
    /// `permission_ref`s, or `None` if any tag's kind is filtered out.
    pub fn resolve_tags(&self, tags: &[PiiTag]) -> Option<Vec<PiiTag>> {
        let mut resolved = BTreeSet::new();
        for tag in tags {
            resolved.insert(self.check_kind(&tag.kind)?);
        }
        Some(resolved.into_iter().collect())
    }
}

/// Decision produced when checking a candidate term or sentence span against a document's PII spans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpanPiiVerdict {
    /// Span overlaps at least one active, non-allowed PII mention whose kind is filtered out.
    Filtered,
    /// Span is allowed: carries zero [`PiiTag`]s when free of PII (or covered by a PII allow rule),
    /// or one [`PiiTag`] per opted-in PII kind overlapping the span.
    Permitted(Vec<PiiTag>),
}

/// Resolved PII spans for one document on `target_view`, honoring `PiiCandidates` allow rules first.
#[derive(Clone, Debug, Default)]
pub struct DocumentPiiGuard {
    /// Text covered by the mentions of each PII kind.
    active: Vec<(String, MergedSpans)>,
}

impl DocumentPiiGuard {
    /// Builds a [`DocumentPiiGuard`] from `doc`'s default `Pii` and `PiiCandidates` layers,
    /// projecting spans to `target_view` when needed.
    pub fn from_document(doc: &Document, target_view: ViewId) -> Result<Self, TrainerError> {
        let mut allowed: Vec<(Span, String)> = Vec::new();
        if let Some(cands) = doc.get_key(&Key::<PiiCandidates>::DEFAULT) {
            let cview = cands.spans.view();
            for cand in cands.candidates() {
                if matches!(cand.disposition, PiiDisposition::AllowedByRule { .. })
                    && let Some(mapped) = project_span(doc, cview, target_view, cand.span)?
                {
                    let kname = cands.kind_name(cand.kind).unwrap_or("custom").to_ascii_lowercase();
                    allowed.push((mapped, kname));
                }
            }
        }

        let mut mentions: Vec<(Span, String)> = Vec::new();
        if let Some(pii) = doc.get_key(&Key::<Pii>::DEFAULT) {
            let pview = pii.spans.view();
            for m in pii.mentions() {
                if let Some(mapped) = project_span(doc, pview, target_view, m.span)? {
                    let kname = pii.kind_name(m.kind).unwrap_or("custom").to_ascii_lowercase();
                    mentions.push((mapped, kname));
                }
            }
        }
        Ok(Self::from_raw_spans(&mentions, &allowed))
    }

    /// Builds a [`DocumentPiiGuard`] from raw `(span, kind_name)` PII mentions and
    /// allow-rule-suppressed `(span, kind_name)` spans.
    pub fn from_raw_spans(mentions: &[(Span, String)], allowed_by_rule: &[(Span, String)]) -> Self {
        let mut allow_spans: BTreeMap<&str, Vec<Span>> = BTreeMap::new();
        for (span, kind) in allowed_by_rule {
            allow_spans.entry(kind).or_default().push(*span);
        }
        let allowed: BTreeMap<&str, SpanCover> =
            allow_spans.into_iter().map(|(kind, spans)| (kind, SpanCover::new(spans))).collect();

        let mut active: BTreeMap<String, Vec<Span>> = BTreeMap::new();
        for (span, kind) in mentions {
            let kind = kind.trim().to_ascii_lowercase();
            if !span.is_empty() && !allowed.get(kind.as_str()).is_some_and(|cover| cover.contains(*span)) {
                active.entry(kind).or_default().push(*span);
            }
        }
        Self { active: active.into_iter().map(|(kind, spans)| (kind, MergedSpans::new(spans))).collect() }
    }

    /// Evaluates `span` against active PII mentions under `filter`.
    pub fn evaluate(&self, span: Span, filter: &PiiFilterConfig) -> SpanPiiVerdict {
        if span.is_empty() || self.active.is_empty() {
            return SpanPiiVerdict::Permitted(Vec::new());
        }
        let mut tags = BTreeSet::new();
        for (kind, mentions) in &self.active {
            if mentions.overlaps(span) {
                match filter.check_kind(kind) {
                    Some(tag) => {
                        tags.insert(tag);
                    }
                    None => return SpanPiiVerdict::Filtered,
                }
            }
        }
        SpanPiiVerdict::Permitted(tags.into_iter().collect())
    }
}

fn project_span(doc: &Document, from: ViewId, to: ViewId, sp: Span) -> Result<Option<Span>, TrainerError> {
    if sp.is_empty() {
        return Ok(None);
    }
    if from == to {
        return Ok(Some(sp));
    }
    let mapped = doc.map_span(from, to, sp).map_err(|e| TrainerError::Analysis { detail: e.to_string() })?;
    Ok((!mapped.is_empty()).then_some(mapped))
}

/// Merges `incoming` PII tags into `dst` while preserving deterministic sorted deduplication.
pub(crate) fn merge_pii_tags(dst: &mut Vec<PiiTag>, incoming: &[PiiTag]) {
    for tag in incoming {
        if !dst.contains(tag) {
            dst.push(tag.clone());
        }
    }
    dst.sort();
}
