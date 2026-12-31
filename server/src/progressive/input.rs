//! Initial [`Document`] construction and pipeline planning for
//! `AnalyzeDocumentProgressive`, including `pipestream_document` seeding and
//! deterministic `InputBinding` derivation from `ParseIdentity`.

use tonic::Status;
use turbo_analysis::export::{DocumentGraph, import};
use turbo_analysis::{Analyzer, Document, Key};
use turbo_analysis_layers::Structure;

use super::{
    CHUNKING_STEPS, DEFAULT_STEPS, MINIMAL_STEPS, StepOptions, bad, cache, compile_analyzer_with_state, config,
    configured, find_profile, plain, seed, steps,
};
use crate::api::{Failure, TURBO_E_CAPACITY, TURBO_E_INVALID_ARGUMENT};
use crate::offsets::OffsetMode;
use crate::pii_policy;
use crate::proto::result::{AnalyzePipelineRequest, InputBinding};
use crate::results::MAX_GRAPH_BYTES;
use crate::results::document::codecs;
use crate::state::State;

/// Protobuf field number of `AnalyzePipelineRequest.pipestream_document`.
pub(super) const PIPESTREAM_FIELD: u32 = 21;

pub(super) fn check_graph_cap(what: &str, len: usize) -> Result<(), Status> {
    if len as u64 > MAX_GRAPH_BYTES {
        let msg = format!("{what} length {len} exceeds max_graph_bytes ({MAX_GRAPH_BYTES})");
        return Err(plain(Failure::new(TURBO_E_CAPACITY, 0, msg)));
    }
    Ok(())
}

pub(super) fn build_initial_document(
    req: &AnalyzePipelineRequest,
    offsets: OffsetMode,
) -> Result<(Document, Option<InputBinding>), Status> {
    if !req.pipestream_document.is_empty() {
        let mut conflicts = Vec::new();
        if !req.text.is_empty() {
            conflicts.push("text");
        }
        if !req.source_bytes.is_empty() {
            conflicts.push("source_bytes");
        }
        if !req.initial_graph.is_empty() {
            conflicts.push("initial_graph");
        }
        if req.structure_seed.is_some() {
            conflicts.push("structure_seed");
        }
        if !conflicts.is_empty() {
            return Err(plain(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                PIPESTREAM_FIELD,
                format!(
                    "pipestream_document is mutually exclusive with {}: leave other input fields empty",
                    conflicts.join(", ")
                ),
            )));
        }
        // The Document is one field of a request `--max-message-bytes` has
        // already bounded. Most of a large one is page and picture images,
        // which seeding steps over, so its bytes have no second limit; the
        // text laid out from it is what the graph's limit bounds.
        let (doc, locator) = turbo_structure::pipestream::seed_document(&req.pipestream_document).map_err(|e| {
            plain(Failure::new(TURBO_E_INVALID_ARGUMENT, PIPESTREAM_FIELD, format!("pipestream_document: {e}")))
        })?;
        check_graph_cap("pipestream_document text", locator.text.len())?;
        let derived_binding = if req.binding.is_some() {
            None
        } else {
            locator.parse.as_ref().and_then(|p| {
                let parse_artifact_id = p.artifact_id()?;
                let parse_artifact_digest = p.digest_hex()?.into_bytes();
                Some(InputBinding { source_revision: String::new(), parse_artifact_id, parse_artifact_digest })
            })
        };
        return Ok((doc, derived_binding));
    }

    if let Some(seed) = &req.structure_seed {
        if !req.initial_graph.is_empty() || !req.source_bytes.is_empty() || !req.text.is_empty() {
            return Err(plain(bad(
                "structure_seed carries the text: leave text, source_bytes and initial_graph empty",
            )));
        }
        check_graph_cap("structure_seed text", seed.text.len())?;
        return seed::seed_document(seed, offsets).map(|doc| (doc, None)).map_err(plain);
    }

    if !req.initial_graph.is_empty() {
        check_graph_cap("initial_graph", req.initial_graph.len())?;
        let graph = DocumentGraph::from_bytes(&req.initial_graph)
            .map_err(|e| plain(bad(format!("initial_graph decode: {e}"))))?;
        let doc = import(&graph, codecs()).map_err(|e| plain(bad(format!("initial_graph import: {e}"))))?;
        return Ok((doc, None));
    }

    if !req.source_bytes.is_empty() {
        check_graph_cap("source_bytes", req.source_bytes.len())?;
        let text = std::str::from_utf8(&req.source_bytes)
            .map_err(|e| plain(bad(format!("source_bytes is not valid UTF-8: {e}"))))?;
        return Ok((Document::new(text), None));
    }

    check_graph_cap("text", req.text.len())?;
    Ok((Document::new(req.text.as_str()), None))
}

pub(super) fn build_pipeline(
    state: &State,
    req: &AnalyzePipelineRequest,
    initial_doc: &Document,
    scope: cache::CallScope,
) -> Result<Analyzer, Status> {
    let configured = match req.steps.is_empty() && find_profile(&req.profile).is_none() {
        true => state.profiles.find(&req.profile).map_err(plain)?,
        false => None,
    };
    let pinned = configured.as_deref().map(|p| configured::pin(state, p, req)).transpose().map_err(plain)?;
    let configured_required = configured.as_deref().map(|p| p.required_bundles()).unwrap_or_default();
    let (mut step_names, profile_name, required_bundles): (Vec<&str>, &str, &[&str]) = if !req.steps.is_empty() {
        (req.steps.iter().map(String::as_str).collect(), "", &[])
    } else if let Some(p) = find_profile(req.profile.as_str()) {
        (p.steps.to_vec(), p.name, p.required_bundles)
    } else if let Some(p) = configured.as_deref() {
        (p.steps(), p.config.name.as_str(), &configured_required)
    } else {
        match req.profile.as_str() {
            "" | "default" | "standard" => (DEFAULT_STEPS.to_vec(), req.profile.as_str(), &[]),
            "minimal" => (MINIMAL_STEPS.to_vec(), req.profile.as_str(), &[]),
            "chunking" => (CHUNKING_STEPS.to_vec(), req.profile.as_str(), &[]),
            other => {
                let names = state.profiles.names();
                let configured = match names.is_empty() {
                    true => String::new(),
                    false => format!(", or a configured profile ('{}')", names.join("', '")),
                };
                return Err(plain(bad(format!(
                    "unknown pipeline profile '{other}': expected 'default-v1', 'retrieval-v1', 'minimal-v1', 'annotate-v1', 'default', 'minimal', or 'chunking'{configured}"
                ))));
            }
        }
    };

    if req.steps.is_empty() && initial_doc.present(Key::<Structure>::DEFAULT.id()) {
        step_names.retain(|&s| !steps::is_structure_blocks_step(s));
    }

    let redaction = match (&req.pii_redaction, pinned.as_ref().and_then(|p| p.redaction.clone())) {
        (_, Some(fixed)) => Some(fixed),
        (None, None) => None,
        (Some(sel), None) => Some(
            pii_policy::select(sel, &state.pii_policies, &*state.pii_resolver)
                .map_err(|e| plain(bad(e.to_string())))?,
        ),
    };
    let (model, relation_model) = match &pinned {
        Some(p) => (p.model, p.relation_model),
        None => (req.model.as_str(), req.relation_model.as_str()),
    };
    let open_span = config::open_span(req.open_span.as_ref()).map_err(plain)?;
    let relations = config::relations(req.relations.as_ref()).map_err(plain)?;
    compile_analyzer_with_state(
        initial_doc,
        &step_names,
        Some(state),
        model,
        profile_name,
        required_bundles,
        StepOptions {
            redaction: redaction.as_ref(),
            open_span,
            ensemble: req.open_span.as_ref().and_then(|s| s.ensemble.as_ref()),
            relations,
            relation_model,
            vocabulary: req.vocabulary.as_ref(),
            chunk_budget: req.chunk_budget.as_ref(),
            query: pinned.as_ref().and_then(|p| p.query.as_ref()).or(req.query.as_ref()),
            concepts: req.concepts.as_ref(),
            conversion: req.money_conversion.as_ref(),
            currency: req.money_currency.as_ref(),
            scope,
        },
    )
    .map_err(plain)
}
