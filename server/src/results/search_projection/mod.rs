//! Schema-driven Search Index Envelope Projection (`#2345`,
//! `proto/turbo_search_projection.proto`).
//!
//! Projects a `turbo_analysis::Document` (or imported binary `DocumentGraph`)
//! in a single pass into ready-to-index chunks, aligned `Sentences` spans,
//! position-length lexical token lattices (`#2340`), first-class NLP typed
//! columns, syntactic negation and modality entity polarity buckets,
//! near-duplicate sketches, and WAL replay provenance digests.
//!
//! Composes with `#1219` (`TypedDocumentResult`) and enforces `#1904`/`#1905`
//! PII disclosure and layer assessment status invariants without duplicating
//! `#1901`..`#1904` PII wire structures.

pub mod columns;
pub mod entities;
mod gate;
mod identity;
mod lexical;
pub mod measure;
mod quality_views;
pub mod validate;
mod validate_quality;

use std::any::TypeId;
use std::borrow::Cow;
use std::collections::HashMap;

use turbo_analysis::export::{DocumentGraph, export, import};
use turbo_analysis::{Document, Execution, Ix, Key, KeyId, Layer, Provenance, Span, View, ViewId};
use turbo_analysis_layers::{Boilerplate, Chunks, Sentences};
use turbo_group::Sketches;

use super::disclosure::{Disclosure, PiiOutputPolicy};
use super::document::codecs;
use super::model_to_proto;
use super::typed::identity::check_binding;
use super::wire_names;
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};
use crate::offsets::{OffsetMode, Offsetter};
use crate::proto::result::{
    ExecutionInfo, InputBinding, ModelProvenance, ProjectSearchDocumentRequest, SearchChunkRow,
    SearchDocumentProjection, SearchReplayProvenance, SearchSentenceRow, SearchSketchRow,
};
use crate::results::{MAX_GRAPH_BYTES, Wire, over};

pub use validate::{validate_search_projection, validate_search_projection_on_doc};

pub(crate) fn bad(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, 0, message)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ProvKey {
    annotator: String,
    version: String,
    config_hash: u64,
    model_id: String,
    model_rev: String,
    model_sha: String,
}

impl ProvKey {
    fn of(prov: &Provenance) -> ProvKey {
        let (model_id, model_rev, model_sha) = match &prov.model {
            Some(m) => (m.id.clone(), m.revision.clone(), m.sha256.clone()),
            None => (String::new(), String::new(), String::new()),
        };
        ProvKey {
            annotator: prov.annotator.to_owned(),
            version: prov.version.to_owned(),
            config_hash: prov.config,
            model_id,
            model_rev,
            model_sha,
        }
    }
}

pub(crate) struct SearchProjCx<'a> {
    pub(crate) doc: &'a Document,
    pub(crate) target_view: ViewId,
    pub(crate) target_text: &'a str,
    pub(crate) offsetter: Offsetter,
    pub(crate) models: Vec<ModelProvenance>,
    gate: gate::Gate,
    model_map: HashMap<ProvKey, String>,
}

impl<'a> SearchProjCx<'a> {
    fn new(
        doc: &'a Document,
        target_view: ViewId,
        target_text: &'a str,
        offsets: OffsetMode,
        disclosure: &Disclosure,
    ) -> Self {
        Self {
            doc,
            target_view,
            target_text,
            offsetter: Offsetter::new(target_text, offsets),
            models: Vec::new(),
            gate: gate::Gate::new(doc, disclosure),
            model_map: HashMap::new(),
        }
    }

    /// The layer under `key`, unless the disclosure holds its data back.
    pub(crate) fn kept_key<L: Layer>(&self, key: &Key<L>) -> Option<&'a L> {
        self.doc.get_key(key).filter(|_| self.gate.keeps(key.id()))
    }

    /// Whether the data of the layer `key` may leave.
    pub(crate) fn keeps(&self, key: KeyId) -> bool {
        self.gate.keeps(key)
    }

    /// The default instance of `L`, unless the disclosure holds it back.
    pub(crate) fn kept<L: Layer>(&self) -> Option<&'a L> {
        self.kept_key(&Key::<L>::DEFAULT)
    }

    /// The gate itself, for a column that labels what it reads (#2416).
    pub(crate) fn gate(&self) -> &gate::Gate {
        &self.gate
    }

    /// The `models` entry registered for `prov`; empty when none was.
    pub(crate) fn model_ref(&self, prov: &Provenance) -> String {
        self.model_map.get(&ProvKey::of(prov)).cloned().unwrap_or_default()
    }

    pub(crate) fn register_provenance(&mut self, prov: &Provenance) -> String {
        let key = ProvKey::of(prov);
        if let Some(existing) = self.model_map.get(&key) {
            return existing.clone();
        }
        let model_ref = format!("m{}", self.models.len());
        let execution = prov.execution.as_ref().map(|exec: &Execution| ExecutionInfo {
            backend: exec.backend.clone(),
            device: exec.device.clone(),
            precision: exec.precision.clone(),
        });
        self.models.push(ModelProvenance {
            model_ref: model_ref.clone(),
            annotator: prov.annotator.to_owned(),
            version: prov.version.to_owned(),
            config_hash: prov.config,
            bundle: prov.model.as_ref().map(model_to_proto),
            execution,
        });
        self.model_map.insert(key, model_ref.clone());
        model_ref
    }

    pub(crate) fn map_to_wire(&self, layer_view: ViewId, span: Span) -> Result<(u32, u32), Failure> {
        let mapped = if layer_view == self.target_view {
            span
        } else {
            self.doc.map_span(layer_view, self.target_view, span).map_err(|e| {
                bad(format!(
                    "cannot map span [{}..{}) from view {} to target view {}: {e}",
                    span.start, span.end, layer_view.0, self.target_view.0
                ))
            })?
        };
        Ok(self.offsetter.to_wire(self.target_text, mapped))
    }
}

fn sketch_row<L: turbo_analysis::Layer>(sketches: &Sketches<L>, idx: usize) -> Option<SearchSketchRow> {
    if idx >= sketches.len() {
        return None;
    }
    let exact = sketches.exact[idx];
    let minhash = sketches.row(Ix::new(idx as u32)).to_vec();
    Some(SearchSketchRow {
        shingle: u32::from(sketches.shingle),
        words: sketches.words[idx],
        exact_lo: exact as u64,
        exact_hi: (exact >> 64) as u64,
        shape_hash: sketches.shape[idx],
        simhash: sketches.simhash[idx],
        minhash,
    })
}

/// Projects `doc` into a [`SearchDocumentProjection`] on `target_view` in
/// `offsets` under [`Disclosure::FULL`] (for in-process callers holding their
/// own text).
pub fn document_to_search_projection(
    doc_id: &str,
    doc: &Document,
    target_view: ViewId,
    offsets: OffsetMode,
) -> Result<SearchDocumentProjection, Failure> {
    document_to_search_projection_bound(doc_id, doc, target_view, offsets, None, &[], &Disclosure::FULL)
}

/// Projects `doc` under explicit `disclosure`, `binding`, and optional
/// 32-byte `analyzer_config_digest` (`#2345`). Measures nothing: the
/// quality summaries list what `doc` holds.
pub fn document_to_search_projection_bound(
    doc_id: &str,
    doc: &Document,
    target_view: ViewId,
    offsets: OffsetMode,
    binding: Option<&InputBinding>,
    analyzer_config_digest: &[u8],
    disclosure: &Disclosure,
) -> Result<SearchDocumentProjection, Failure> {
    let ask = SearchProjectionAsk {
        target_view,
        offsets,
        binding,
        analyzer_config_digest,
        disclosure,
        measure_quality: false,
        quality_language: "",
    };
    document_to_search_projection_asked(doc_id, doc, &ask)
}

/// What one search projection of a document is asked for.
#[derive(Clone, Copy)]
pub struct SearchProjectionAsk<'a> {
    /// The view every span is mapped to.
    pub target_view: ViewId,
    pub offsets: OffsetMode,
    /// The caller's identity binding (`#1939`), carried unchanged.
    pub binding: Option<&'a InputBinding>,
    /// Empty, or the 32-byte digest of the caller's analyzer config.
    pub analyzer_config_digest: &'a [u8],
    pub disclosure: &'a Disclosure,
    /// Whether the source view and the target view are measured for the
    /// per-view quality summaries where `doc` holds no measurement of the
    /// view alone ([`measure`], `#2416`). It grants nothing: `disclosure`
    /// gates what was measured here like anything else.
    pub measure_quality: bool,
    /// Optional BCP 47 or ISO 639 language tag for the fallback rule
    /// sentence detector when `measure_quality` splits a view with no
    /// sentences and tokens of its own and `doc` carries no determined
    /// `turbo:language` layer on that view or an ancestor view whose text
    /// and layer lineage may leave under `disclosure`. Empty uses `"en"`.
    pub quality_language: &'a str,
}

/// Projects `doc` as `ask` says. The direct call, the request handler and
/// the sink all end here, so the three answer alike.
pub fn document_to_search_projection_asked(
    doc_id: &str,
    doc: &Document,
    ask: &SearchProjectionAsk<'_>,
) -> Result<SearchDocumentProjection, Failure> {
    let SearchProjectionAsk {
        target_view,
        offsets,
        binding,
        analyzer_config_digest,
        disclosure,
        measure_quality,
        quality_language,
    } = *ask;
    let fallback_language = measure::check_quality_language(quality_language).map_err(bad)?;
    check_binding(binding, "binding")?;
    if !analyzer_config_digest.is_empty() && analyzer_config_digest.len() != 32 {
        return Err(bad(format!(
            "analyzer_config_digest must be empty or 32 SHA-256 bytes, got {}",
            analyzer_config_digest.len()
        )));
    }
    let view_ref = doc
        .layers()
        .filter(|k| k.ty == TypeId::of::<View>())
        .find_map(|k| doc.get_key(&Key::<View>::named(k.name)).filter(|v| v.id() == target_view))
        .ok_or_else(|| bad(format!("document has no view {}", target_view.0)))?;
    disclosure.require_view_text(doc, target_view, "ProjectSearchDocument")?;

    // The identities name the caller's document. What is measured for
    // this answer is on a copy, `doc` from here on, and in no graph.
    let exported = export(doc, codecs()).map_err(|e| bad(format!("document graph export: {e}")))?;
    let graph_bytes = exported.to_bytes().map_err(|e| bad(format!("document graph encode: {e}")))?;
    let (input, result) = identity::identities(doc, binding, &graph_bytes, disclosure);
    let views = identity::views(doc, disclosure);
    let measured = if measure_quality {
        measure::measured(doc, target_view, disclosure, fallback_language)?
    } else {
        Cow::Borrowed(doc)
    };
    let doc: &Document = &measured;

    let target_text = view_ref.text();
    let mut cx = SearchProjCx::new(doc, target_view, target_text, offsets, disclosure);
    // Assign m0, m1, ... in full layer-name and instance order. A graph
    // records its views separately, so insertion order can change on import.
    let mut layers: Vec<_> = doc.layers().collect();
    layers.sort_by_cached_key(|k| (k.layer.as_cow(), k.name));
    for k in layers {
        if let Some(p) = doc.provenance(k) {
            cx.register_provenance(p);
        }
    }

    let sentences = project_sentences(&cx)?;
    let chunks = project_chunks(&cx)?;
    let tokens = lexical::project_lexical_tokens(&cx, &sentences)?;
    let numeric_temporal = columns::project_numeric_temporal(&cx)?;
    let geo_locations = columns::project_geo(&cx)?;
    let categories_sentiment = columns::project_categories_sentiment(&cx)?;
    let quality = columns::project_quality(&cx, &exported)?;
    let entities = entities::project_entities(&cx)?;
    let document_sketch = cx.kept::<Sketches<View>>().and_then(|s| sketch_row(s, 0));

    let (_, target_text_len) = cx.offsetter.to_wire(target_text, Span::new(0, target_text.len() as u32));
    let provenance = SearchReplayProvenance {
        input: Some(input),
        result: Some(result),
        views,
        models: cx.models,
        analyzer_config_digest: analyzer_config_digest.to_vec(),
    };

    let out = SearchDocumentProjection {
        doc_id: doc_id.to_owned(),
        target_view: u32::from(target_view.0),
        offset_mode: offsets.to_proto(),
        target_text_len,
        provenance: Some(provenance),
        sentences,
        chunks,
        tokens,
        numeric_temporal: Some(numeric_temporal),
        geo_locations,
        categories_sentiment: Some(categories_sentiment),
        quality: Some(quality),
        entities: Some(entities),
        document_sketch,
    };
    debug_assert!(validate_search_projection_on_doc(&out, doc).is_ok());
    Ok(out)
}

fn project_sentences(cx: &SearchProjCx<'_>) -> Result<Vec<SearchSentenceRow>, Failure> {
    let Some(sents) = cx.kept::<Sentences>() else {
        return Ok(Vec::new());
    };
    let bp = cx.kept::<Boilerplate<Sentences>>();
    let mut rows = Vec::with_capacity(sents.len());
    let mut prev_end = 0u32;
    for i in 0..sents.len() {
        let (mut start, end) = cx.map_to_wire(sents.spans.view(), sents.spans.get(Ix::new(i as u32)))?;
        if i > 0 && start < prev_end {
            start = prev_end.min(end);
        }
        prev_end = prev_end.max(end);
        let (boilerplate_kind, boilerplate_score) = match bp.filter(|b| i < b.len()) {
            Some(b) => (b.kind[i].map(|k| wire_names::boilerplate_kind(k).to_owned()), Some(b.score[i])),
            None => (None, None),
        };
        rows.push(SearchSentenceRow {
            index: i as u32,
            span_start: start,
            span_end: end,
            boilerplate_kind,
            boilerplate_score,
        });
    }
    Ok(rows)
}

fn project_chunks(cx: &SearchProjCx<'_>) -> Result<Vec<SearchChunkRow>, Failure> {
    let Some(chunks) = cx.kept::<Chunks>() else {
        return Ok(Vec::new());
    };
    let bp = cx.kept::<Boilerplate<Chunks>>();
    let sketches = cx.kept::<Sketches<Chunks>>();
    let mut rows = Vec::with_capacity(chunks.len());
    for i in 0..chunks.len() {
        let (span_start, span_end) = cx.map_to_wire(chunks.spans.view(), chunks.spans.get(Ix::new(i as u32)))?;
        let sr = chunks.sentences[i];
        let (boilerplate_kind, boilerplate_score) = match bp.filter(|b| i < b.len()) {
            Some(b) => (b.kind[i].map(|k| wire_names::boilerplate_kind(k).to_owned()), Some(b.score[i])),
            None => (None, None),
        };
        rows.push(SearchChunkRow {
            index: i as u32,
            span_start,
            span_end,
            level: u32::from(chunks.level[i]),
            parent_index: chunks.parent[i].map(|p| p.get() as u32),
            sentence_start: sr.start.get() as u32,
            sentence_end: sr.end.get() as u32,
            cut_reason: wire_names::cut(chunks.cut[i]),
            cut_margin: chunks.cost[i],
            model_tokens: chunks.model_tokens[i],
            over_budget: chunks.over_budget[i],
            boilerplate_kind,
            boilerplate_score,
            sketch: sketches.and_then(|s| sketch_row(s, i)),
        });
    }
    Ok(rows)
}

/// Imports the binary `DocumentGraph` in `req` and projects it under
/// [`PiiOutputPolicy::ALL`].
pub fn project_search_document(req: &ProjectSearchDocumentRequest) -> Result<SearchDocumentProjection, Failure> {
    project_search_document_under(req, PiiOutputPolicy::ALL)
}

/// [`project_search_document`] under the server's `policy`.
pub fn project_search_document_under(
    req: &ProjectSearchDocumentRequest,
    policy: PiiOutputPolicy,
) -> Result<SearchDocumentProjection, Failure> {
    let disclosure = Disclosure::decide(req.pii_output.as_ref(), policy)?;
    check_binding(req.binding.as_ref(), "binding")?;
    if req.graph.len() as u64 > MAX_GRAPH_BYTES {
        return Err(over("max_graph_bytes", "document graph bytes", req.graph.len() as u64));
    }
    let offsets = OffsetMode::from_proto(req.offsets)?;
    let view_u16 = u16::try_from(req.view).map_err(|_| bad(format!("view {} exceeds u16::MAX", req.view)))?;
    let graph = DocumentGraph::from_bytes(&req.graph).map_err(|e| bad(format!("document graph: {e}")))?;
    let doc = import(&graph, codecs()).map_err(|e| bad(format!("document graph import: {e}")))?;
    let ask = SearchProjectionAsk {
        target_view: ViewId(view_u16),
        offsets,
        binding: req.binding.as_ref(),
        analyzer_config_digest: &req.analyzer_config_digest,
        disclosure: &disclosure,
        measure_quality: req.measure_quality,
        quality_language: &req.quality_language,
    };
    document_to_search_projection_asked(&req.doc_id, &doc, &ask)
}

/// Validates `msg` and returns an unchanged clone (`RoundTripSearchProjection`).
pub fn round_trip_search_projection(msg: &SearchDocumentProjection) -> Result<SearchDocumentProjection, Failure> {
    validate_search_projection(msg)?;
    Ok(msg.clone())
}

impl Wire for SearchDocumentProjection {
    type Msg = SearchDocumentProjection;

    fn to_msg(&self) -> Self::Msg {
        self.clone()
    }

    fn from_msg(msg: &Self::Msg) -> Result<Self, Failure> {
        round_trip_search_projection(msg)
    }
}
