//! The capability listing: what every loaded bundle is and takes, so a
//! client rejects an incompatible request before sending it
//! (docs/grpc-analysis.md), and the LoadBundle request as a
//! configuration.

// The light build reaches only part of this module (lib.rs).
#![cfg_attr(not(feature = "full"), allow(dead_code, unused_imports))]

mod devices;
mod execution;

pub(crate) use execution::{Placement, backend_str, format_device_name};

use crate::api::{self, Failure, TURBO_E_INVALID_ARGUMENT, TURBO_E_INVALID_ENUM};
use crate::config::{Device, ModelConfig};
use crate::proto::result::{
    BundleCapabilities, BundleExecution, CapabilitiesResponse, LoadBundleRequest, ModelRef, ModelSource, ResultLimits,
    SchemaLimits, ServerLimits,
};
use crate::results::{
    MAX_ANSWER_FRAGMENTS, MAX_ANSWERS, MAX_CHUNKS, MAX_FRAGMENTS, MAX_GRAPH_BYTES, MAX_LEVELS, MAX_MAPPING_EDITS,
    MAX_RECORD_VALUES, MAX_RERANK_ITEMS, MAX_SPARSE_ENTRIES, MAX_SPARSE_OCCURRENCES, MAX_TOKEN_VECTOR_BYTES,
    MAX_WINDOWS, over,
};
use crate::state::{Loaded, MAX_LOADED_MODELS, MAX_SESSIONS_PER_MODEL, State};

fn bad(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, 0, message)
}

/// What one result message may carry, as the capability listing shows it.
pub(crate) fn result_limits() -> ResultLimits {
    ResultLimits {
        max_sparse_entries: MAX_SPARSE_ENTRIES,
        max_sparse_occurrences: MAX_SPARSE_OCCURRENCES,
        max_token_vector_bytes: MAX_TOKEN_VECTOR_BYTES,
        max_rerank_items: MAX_RERANK_ITEMS,
        max_answers: MAX_ANSWERS,
        max_answer_fragments: MAX_ANSWER_FRAGMENTS,
        max_windows: MAX_WINDOWS,
        max_chunks: MAX_CHUNKS,
        max_levels: MAX_LEVELS,
        max_fragments: MAX_FRAGMENTS,
        max_graph_bytes: MAX_GRAPH_BYTES,
        max_record_values: MAX_RECORD_VALUES,
        max_mapping_edits: MAX_MAPPING_EDITS,
    }
}

/// What LoadBundle may ask for, as the capability listing shows it.
pub(crate) fn server_limits() -> ServerLimits {
    ServerLimits {
        max_sessions_per_model: MAX_SESSIONS_PER_MODEL,
        max_loaded_models: MAX_LOADED_MODELS as u32,
        #[cfg(feature = "full")]
        stream: Some(crate::stream::stream_limits()),
        // The light build serves no AnalyzeStream.
        #[cfg(not(feature = "full"))]
        stream: None,
    }
}

/// The AnalysisService calls the light build answers; its other calls
/// are UNIMPLEMENTED there (docs/kserve-lite.md).
#[cfg(not(feature = "full"))]
pub(crate) const LITE_ANALYSIS_METHODS: [&str; 5] =
    ["Capabilities", "LoadBundle", "ProjectChunks", "ReloadConfig", "UnloadBundle"];

/// The gRPC methods this server answers, as full paths, sorted: every
/// method of a mounted service, which in the light build is KServe v2,
/// Health, the catalog, reflection, and of AnalysisService only
/// [`LITE_ANALYSIS_METHODS`]. `sink_served` says whether a sink receiver
/// is mounted. A method not listed answers UNIMPLEMENTED (#2428).
pub(crate) fn methods(sink_served: bool) -> Vec<String> {
    let services = crate::reflection::advertised_services(sink_served);
    let mounted = |path: &&&str| path[1..].split_once('/').is_some_and(|(service, _)| services.contains(&service));
    let methods = crate::metrics::GRPC_METHODS.iter().filter(mounted);
    #[cfg(not(feature = "full"))]
    let methods = methods.filter(|path| lite_serves(path));
    methods.map(|path| path.to_string()).collect()
}

/// Whether the light build answers `path`, a method of a mounted service.
#[cfg(not(feature = "full"))]
fn lite_serves(path: &str) -> bool {
    let analysis = crate::proto::result::analysis_service_server::SERVICE_NAME;
    match path[1..].split_once('/') {
        Some((service, method)) if service == analysis => LITE_ANALYSIS_METHODS.contains(&method),
        _ => true,
    }
}

/// Probe at most once per RPC. A failed probe returns an empty listing
/// and leaves the cache cold for the next call. In particular, never
/// retry that read on the async worker building the response.
pub(crate) async fn rpc_listing(state: &std::sync::Arc<State>) -> api::Result<CapabilitiesResponse> {
    rpc_listing_with(state, devices::detected).await
}

async fn rpc_listing_with(
    state: &std::sync::Arc<State>,
    read: impl FnOnce(&State) -> devices::Detected + Send + 'static,
) -> api::Result<CapabilitiesResponse> {
    let found = if devices::ready(state) {
        read(state)
    } else {
        let state = state.clone();
        tokio::task::spawn_blocking(move || read(&state))
            .await
            .map_err(|e| Failure::new(api::TURBO_E_INTERNAL, 0, format!("device probe task failed: {e}")))?
    };
    with_devices(state, found)
}

/// The capability listing as it is now: every loaded bundle, the limits,
/// the profiles, what the runtime logged, and the calls this server
/// answers. It is what the Capabilities rpc answers in both builds, and
/// what the JSON edge's model list is read from.
pub(crate) fn listing(state: &State) -> api::Result<CapabilitiesResponse> {
    with_devices(state, devices::detected(state))
}

fn with_devices(state: &State, found: devices::Detected) -> api::Result<CapabilitiesResponse> {
    let mut bundles = Vec::new();
    let mut default_embed_model = String::new();
    for m in state.listing() {
        if let Some(loaded) = m.loaded.get() {
            if default_embed_model.is_empty() && loaded.text_embedder {
                default_embed_model = m.name.clone();
            }
            bundles.push(bundle_capabilities(&m.name, loaded)?);
            continue;
        }
        #[cfg(feature = "full")]
        if let Some(model) = m.gliner.get() {
            bundles.push(gliner_capabilities(
                &m.name,
                model,
                &m.vocabulary,
                m.placement.get().map(|p| p.execution.clone()),
            ));
        } else if let Some(model) = m.relations.get() {
            bundles.push(relation_capabilities(
                &m.name,
                model,
                &m.vocabulary,
                m.placement.get().map(|p| p.execution.clone()),
            ));
        }
    }
    // No runtime only when it could not be created: nothing was logged.
    let (runtime_warnings, runtime_warnings_dropped) =
        state.runtime.get().map(|rt| rt.log().warnings()).unwrap_or_default();
    Ok(CapabilitiesResponse {
        pii_rewritten_text_allowed: None,
        default_embed_model,
        bundles,
        limits: Some(result_limits()),
        server: Some(server_limits()),
        #[cfg(feature = "full")]
        profiles: crate::progressive::profile_capabilities().into_iter().chain(state.profiles.capabilities()).collect(),
        // The light build serves no AnalyzeDocumentProgressive.
        #[cfg(not(feature = "full"))]
        profiles: Vec::new(),
        runtime_warnings,
        runtime_warnings_dropped,
        methods: state.methods.clone(),
        devices: found.devices,
        backends: found.backends,
        #[cfg(feature = "full")]
        concept_schemes: state.concept_schemes.capabilities(),
        #[cfg(not(feature = "full"))]
        concept_schemes: Vec::new(),
    })
}

/// What a loaded bundle is and takes: its name, identity, task, roles,
/// widths and the limits a request is refused over, from the library's
/// own facts. The limits are the session's, what a request is held to;
/// a server started below the model's limits lists the smaller ones.
/// The truncation limit is the bundle's own default budget for an
/// embedding text row (#2905).
pub(crate) fn bundle_capabilities(name: &str, loaded: &Loaded) -> api::Result<BundleCapabilities> {
    let mi = loaded.model.info()?;
    let source = loaded.model.handle().source();
    let si = loaded.slots[0].info;
    let prefix_query = crate::api::field(&mi.prefix_query);
    let prefix_document = crate::api::field(&mi.prefix_document);
    let mut roles = Vec::new();
    if !prefix_query.is_empty() {
        roles.push("PROMPT_QUERY".to_string());
    }
    if !prefix_document.is_empty() {
        roles.push("PROMPT_DOCUMENT".to_string());
    }
    if roles.is_empty() {
        roles.push("PROMPT_NONE".to_string());
    }
    let mut widths = if mi.task == turbo::TURBO_TASK_EMBED { vec![mi.dim] } else { Vec::new() };
    widths.extend(mi.output_dims.iter().take((mi.output_dims_count as usize).min(mi.output_dims.len())));
    let placement = Placement::from_runtime(loaded.device, &loaded.device_info, si.precision, si.compute_dtype)?;
    Ok(BundleCapabilities {
        source: Some(ModelSource { repository: source.repository.clone(), commit: source.commit.clone() }),
        sparse_embeddings: loaded.embed().ok().map(|e| e.mlm.is_some()),
        checkpoint_sha256: String::new(),
        name: name.to_string(),
        model: Some(ModelRef {
            id: crate::api::field(&mi.model_id),
            revision: crate::api::field(&mi.revision),
            sha256: crate::api::field(&mi.manifest_sha256),
        }),
        task: crate::api::names::task(mi.task),
        roles,
        widths,
        context_limit: si.max_seq,
        truncate_limit: loaded.truncate_limit,
        batch_limit: si.max_batch,
        schema: None,
        #[cfg(feature = "full")]
        head_steps: loaded.head_steps.clone(),
        #[cfg(not(feature = "full"))]
        head_steps: Vec::new(),
        #[cfg(feature = "full")]
        vocabulary: loaded.vocabulary.to_proto(),
        #[cfg(not(feature = "full"))]
        vocabulary: None,
        execution: Some(placement.execution),
    })
}

/// Both span and relation packages mirror their `ModelRef` `id` and
/// `revision` into `source`: GLiNER and GLiNER2 read them from the encoder
/// manifest, while GLiREL reads both from `glirel.json`.
#[cfg(feature = "full")]
fn package_source(identity: &turbo_analysis::ModelRef) -> ModelSource {
    ModelSource { repository: identity.id.clone(), commit: identity.revision.clone() }
}

#[cfg(feature = "full")]
pub(crate) fn gliner_capabilities(
    name: &str,
    model: &turbo_gliner::Model,
    vocabulary: &crate::vocabulary::ResolvedVocabulary,
    execution: Option<BundleExecution>,
) -> BundleCapabilities {
    let identity = model.identity();
    BundleCapabilities {
        name: name.to_owned(),
        model: Some(ModelRef {
            id: identity.id.clone(),
            revision: identity.revision.clone(),
            sha256: identity.sha256.clone(),
        }),
        source: Some(package_source(identity)),
        sparse_embeddings: None,
        checkpoint_sha256: model.checkpoint_sha256().unwrap_or_default().into(),
        task: "TASK_OPEN_SPAN".into(),
        roles: vec!["PROMPT_NONE".into()],
        widths: Vec::new(),
        context_limit: model.context_limit() as u32,
        truncate_limit: 0,
        batch_limit: model.batch_limit() as u32,
        schema: Some(SchemaLimits {
            max_entity_types: turbo_gliner::MAX_LABELS as u32,
            max_classification_tasks: 0,
            max_labels_per_task: 0,
            max_structures: 0,
            max_fields_per_structure: 0,
            max_text_bytes: 128,
            max_prompt_subwords: model.context_limit() as u32,
            max_words: 384,
        }),
        head_steps: vec!["turbo:gliner".into()],
        vocabulary: vocabulary.to_proto(),
        execution,
    }
}

#[cfg(feature = "full")]
pub(crate) fn relation_capabilities(
    name: &str,
    model: &crate::state::RelationPackage,
    vocabulary: &crate::vocabulary::ResolvedVocabulary,
    execution: Option<BundleExecution>,
) -> BundleCapabilities {
    use turbo_relation::RelationScorer as _;
    let identity = model.model();
    let limit = model.context_limit() as u32;
    BundleCapabilities {
        name: name.to_owned(),
        model: Some(ModelRef {
            id: identity.id.clone(),
            revision: identity.revision.clone(),
            sha256: identity.sha256.clone(),
        }),
        source: Some(package_source(identity)),
        sparse_embeddings: None,
        checkpoint_sha256: String::new(),
        task: "TASK_RELATION".into(),
        roles: vec!["PROMPT_NONE".into()],
        widths: Vec::new(),
        context_limit: limit,
        truncate_limit: 0,
        batch_limit: 1,
        schema: Some(SchemaLimits {
            max_entity_types: 0,
            max_classification_tasks: 0,
            max_labels_per_task: model.max_labels() as u32,
            max_structures: 0,
            max_fields_per_structure: 0,
            max_text_bytes: 0,
            max_prompt_subwords: limit,
            max_words: model.max_words(),
        }),
        head_steps: vec!["turbo:zero-shot-relations".into()],
        vocabulary: vocabulary.to_proto(),
        execution,
    }
}

/// A request's device name as the loader's, refusing an unset backend.
fn named(n: &crate::proto::result::DeviceName) -> Result<crate::device::Named, Failure> {
    use crate::proto::result::DeviceBackend;
    let backend = match DeviceBackend::try_from(n.backend) {
        Ok(DeviceBackend::Cpu) if n.ordinal == 0 => "cpu",
        Ok(DeviceBackend::Cuda) => "cuda",
        Ok(DeviceBackend::Levelzero) => "levelzero",
        Ok(DeviceBackend::Metal) => "metal",
        Ok(DeviceBackend::Hailo) => "hailo",
        Ok(DeviceBackend::Npu) => "npu",
        Ok(DeviceBackend::Cpu) => return Err(bad("device_name: the CPU is ordinal 0")),
        Ok(DeviceBackend::Unspecified) | Err(_) => {
            let msg = format!("device_name.backend {}: not a DEVICE_BACKEND_* other than UNSPECIFIED", n.backend);
            return Err(Failure::new(TURBO_E_INVALID_ENUM, 0, msg));
        }
    };
    Ok(crate::device::Named { backend, ordinal: n.ordinal })
}

/// The LoadBundle request as the configuration the loader takes,
/// refusing what a request cannot mean. The name, when empty, is the
/// bundle path's last component, exactly as a startup `--model` names it.
pub(crate) fn load_config(req: &LoadBundleRequest) -> Result<(String, ModelConfig), Failure> {
    if req.bundle.is_empty() {
        return Err(bad("bundle: the bundle directory is required"));
    }
    let name = if req.name.is_empty() {
        let last = req.bundle.rsplit(std::path::is_separator).next().unwrap_or("");
        if matches!(last, "" | "." | "..") {
            return Err(bad(format!("bundle {}: the path names no bundle", req.bundle)));
        }
        last.to_string()
    } else {
        req.name.clone()
    };
    // The caps are refused before anything is allocated, with the
    // limit named.
    if req.sessions == 0 {
        return Err(bad("sessions: at least 1"));
    }
    if req.sessions > MAX_SESSIONS_PER_MODEL {
        return Err(over("max_sessions_per_model", "sessions", req.sessions as u64));
    }
    if crate::api::names::PRECISION.iter().all(|(v, _)| *v != req.precision) {
        return Err(Failure::new(
            TURBO_E_INVALID_ENUM,
            0,
            format!("precision {}: not PRECISION_MODEL, PRECISION_FASTEST or PRECISION_EXACT", req.precision),
        ));
    }
    let device = match (&req.device_name, req.select_device) {
        (Some(_), true) => return Err(bad("device_name: cannot set both select_device and device_name")),
        (Some(_), false) | (None, true) if req.device != 0 => {
            return Err(bad("device: cannot set a non-zero device index with select_device or device_name"));
        }
        (Some(n), false) => Device::Named(named(n)?),
        (None, true) => Device::Select,
        (None, false) => Device::Position(req.device),
    };
    Ok((
        name,
        ModelConfig {
            bundle: req.bundle.clone(),
            name: if req.name.is_empty() { None } else { Some(req.name.clone()) },
            device,
            precision: req.precision,
            max_batch: req.max_batch,
            max_seq: req.max_seq,
            sessions: req.sessions,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::TURBO_E_CAPACITY;
    use crate::state::MAX_LOADED_MODELS;

    fn req(sessions: u32) -> LoadBundleRequest {
        LoadBundleRequest {
            name: "x".into(),
            bundle: "b/x".into(),
            device: 0,
            sessions,
            precision: 0,
            max_batch: 0,
            max_seq: 0,
            select_device: false,
            device_name: None,
            user: String::new(),
            vocabulary: None,
            accept_licences: Vec::new(),
        }
    }

    #[test]
    fn sessions_are_capped_before_anything_is_allocated() {
        let (name, config) = load_config(&req(MAX_SESSIONS_PER_MODEL)).unwrap();
        assert_eq!(name, "x");
        assert_eq!(config.sessions, MAX_SESSIONS_PER_MODEL);
        let e = load_config(&req(MAX_SESSIONS_PER_MODEL + 1)).unwrap_err();
        assert_eq!(e.code, TURBO_E_CAPACITY);
        assert!(e.message.contains("max_sessions_per_model"), "{e:?}");
        assert!(e.message.contains(&(MAX_SESSIONS_PER_MODEL + 1).to_string()), "{e:?}");
        let e = load_config(&req(0)).unwrap_err();
        assert_eq!(e.code, TURBO_E_INVALID_ARGUMENT);
    }

    #[test]
    fn select_device_maps_to_select_and_rejects_non_zero_device() {
        let mut r = req(1);
        r.select_device = true;
        let (_, config) = load_config(&r).unwrap();
        assert_eq!(config.device, Device::Select);

        r.device = 2;
        let e = load_config(&r).unwrap_err();
        assert_eq!(e.code, TURBO_E_INVALID_ARGUMENT);
        assert!(e.message.contains("select_device"), "{e:?}");
    }

    #[test]
    fn the_listing_shows_the_server_limits() {
        let l = server_limits();
        assert_eq!(l.max_sessions_per_model, MAX_SESSIONS_PER_MODEL);
        assert_eq!(l.max_loaded_models, MAX_LOADED_MODELS as u32);
    }

    #[tokio::test]
    async fn a_failed_device_read_is_retried_only_by_the_next_rpc() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let state = Arc::new(State::new(vec![], vec![]));
        let attempts = Arc::new(AtomicUsize::new(0));
        let worker = std::thread::current().id();
        for expected in 0..=1 {
            let count = attempts.clone();
            let reply = rpc_listing_with(&state, move |_| {
                assert_ne!(worker, std::thread::current().id());
                // A failed runtime read returns an empty, uncached listing.
                let mut found = devices::Detected::default();
                if count.fetch_add(1, Ordering::SeqCst) > 0 {
                    found.devices.push(crate::proto::result::DetectedDevice {
                        device_name: "second read".into(),
                        ..Default::default()
                    });
                }
                found
            })
            .await
            .unwrap();
            assert_eq!(attempts.load(Ordering::SeqCst), expected + 1);
            assert_eq!(reply.devices.len(), expected);
            if expected == 1 {
                assert_eq!(reply.devices[0].device_name, "second read");
            }
        }
    }
}
