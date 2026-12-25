//! Registry of loaded ontology [`ConceptScheme`]s (`LoadConceptScheme`,
//! `UnloadConceptScheme`, `CapabilitiesResponse.concept_schemes`, and
//! per-model cached dense [`OntologyProvider`] instances).

#![cfg(feature = "full")]

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};

use turbo_analysis::Error;
use turbo_entity_linker::{
    ConceptEncoder, ConceptProviderEntry, ConceptProviderOptions, ConceptScheme, ConceptTagger, OntologyProvider,
    SchemeFormat, SchemeReadOptions, read_scheme, read_scheme_path,
};
use turbo_vector_index::Normalization;

use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_CAPACITY, TURBO_E_INVALID_ARGUMENT};
use crate::proto::result::{ConceptSchemeCapabilities, LoadConceptSchemeRequest};

/// Maximum number of concept schemes registered concurrently on one server.
pub(crate) const MAX_CONCEPT_SCHEMES: usize = 64;

/// Programmatic concept-scheme specification accepted by [`crate::Serve`].
#[derive(Clone, Debug)]
pub struct ConceptSchemeSpec {
    /// Optional server alias; when `None`, uses `scheme.scheme_id()`.
    pub name: Option<String>,
    /// Validated ontology or SKOS concept scheme.
    pub scheme: ConceptScheme,
    /// Optional provider identifier override; when `None`, uses `scheme.scheme_id()`.
    pub provider_id: Option<String>,
    /// Candidate retrieval and dense admission options.
    pub options: ConceptProviderOptions,
}

impl ConceptSchemeSpec {
    /// Creates a [`ConceptSchemeSpec`] registered under `scheme.scheme_id()` with default options.
    pub fn new(scheme: ConceptScheme) -> Self {
        Self { name: None, scheme, provider_id: None, options: ConceptProviderOptions::default() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DenseKey {
    model_id: String,
    model_rev: String,
    model_sha: String,
    dim: u32,
    norm: u8,
}

/// One loaded concept scheme in [`ConceptSchemes`], holding its pre-built
/// alias-only index and a lazily populated cache of device-embedded
/// [`OntologyProvider`]s keyed by embedding model identity.
pub(crate) struct RegisteredConceptScheme {
    name: String,
    scheme: Arc<ConceptScheme>,
    provider_id: String,
    options: ConceptProviderOptions,
    alias_entry: ConceptProviderEntry,
    dense_cache: Mutex<HashMap<DenseKey, Arc<OntologyProvider>>>,
}

impl RegisteredConceptScheme {
    fn build(
        name: Option<&str>,
        scheme: ConceptScheme,
        provider_id: Option<&str>,
        options: ConceptProviderOptions,
    ) -> Result<Arc<Self>, String> {
        options.validate().map_err(|e| e.to_string())?;
        let reg_name = match name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => {
                turbo_analysis::iri::check_scheme_id(n).map_err(|e| format!("name: {e}"))?;
                n.to_owned()
            }
            None => scheme.scheme_id().to_owned(),
        };
        let prov_id = match provider_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(p) => {
                turbo_analysis::iri::check_scheme_id(p).map_err(|e| format!("provider_id: {e}"))?;
                p.to_owned()
            }
            None => scheme.scheme_id().to_owned(),
        };
        let shared = Arc::new(scheme);
        let alias_entry = ConceptProviderEntry::alias_only_shared(Arc::clone(&shared), options.clone())
            .and_then(|e| e.with_provider_id(prov_id.clone()))
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(Self {
            name: reg_name,
            scheme: shared,
            provider_id: prov_id,
            options,
            alias_entry,
            dense_cache: Mutex::new(HashMap::new()),
        }))
    }

    pub(crate) fn capabilities(&self) -> ConceptSchemeCapabilities {
        ConceptSchemeCapabilities {
            name: self.name.clone(),
            scheme_id: self.scheme.scheme_id().to_owned(),
            provider_id: self.provider_id.clone(),
            concept_count: self.scheme.len() as u32,
            min_dense_similarity: self.options.min_dense_similarity,
        }
    }

    pub(crate) fn scheme(&self) -> &ConceptScheme {
        &self.scheme
    }

    /// Returns a dense [`ConceptProviderEntry`] backed by `encoder` (embedding
    /// the scheme's concepts on first use for that model and caching the index),
    /// or the pre-built alias-only entry when `encoder` is `None`.
    pub(crate) fn entry_for(&self, encoder: Option<&mut ConceptEncoder>) -> Result<ConceptProviderEntry, Error> {
        let Some(enc) = encoder else {
            return Ok(self.alias_entry.clone());
        };
        let sp = enc.space();
        let m = enc.model();
        let key = DenseKey {
            model_id: m.id.clone(),
            model_rev: m.revision.clone(),
            model_sha: m.sha256.clone(),
            dim: sp.dim,
            norm: match sp.normalization {
                Normalization::Unit => 1,
                Normalization::None => 0,
            },
        };
        {
            let guard = self.dense_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = guard.get(&key) {
                return Ok(ConceptProviderEntry::from_shared_provider(Arc::clone(cached)));
            }
        }
        let vindex = enc
            .embed_scheme(&self.scheme, self.options.concept_prompt)
            .map_err(|e| Error::Annotator { annotator: ConceptTagger::ID, detail: e.to_string() })?;
        let provider =
            OntologyProvider::from_shared_scheme(Arc::clone(&self.scheme), Arc::new(vindex), self.options.clone())
                .and_then(|p| p.with_provider_id(self.provider_id.clone()))
                .map_err(|e| Error::Annotator { annotator: ConceptTagger::ID, detail: e.to_string() })?;
        let arc = Arc::new(provider);
        let mut guard = self.dense_cache.lock().unwrap_or_else(|e| e.into_inner());
        let slot = guard.entry(key).or_insert_with(|| Arc::clone(&arc));
        Ok(ConceptProviderEntry::from_shared_provider(Arc::clone(slot)))
    }
}

/// Concurrent server registry of loaded ontology concept schemes.
#[derive(Default)]
pub(crate) struct ConceptSchemes {
    entries: RwLock<Vec<Arc<RegisteredConceptScheme>>>,
}

impl ConceptSchemes {
    pub(crate) fn from_specs(specs: Vec<ConceptSchemeSpec>) -> Result<Self, String> {
        if specs.len() > MAX_CONCEPT_SCHEMES {
            return Err(format!("concept_schemes count {} exceeds maximum {MAX_CONCEPT_SCHEMES}", specs.len()));
        }
        let mut list: Vec<Arc<RegisteredConceptScheme>> = Vec::with_capacity(specs.len());
        for spec in specs {
            let reg = RegisteredConceptScheme::build(
                spec.name.as_deref(),
                spec.scheme,
                spec.provider_id.as_deref(),
                spec.options,
            )?;
            if list.iter().any(|e| e.name == reg.name) {
                return Err(format!("duplicate concept scheme name '{}'", reg.name));
            }
            list.push(reg);
        }
        Ok(Self { entries: RwLock::new(list) })
    }

    pub(crate) fn capabilities(&self) -> Vec<ConceptSchemeCapabilities> {
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        guard.iter().map(|e| e.capabilities()).collect()
    }

    pub(crate) fn resolve(&self, id: &str, field: u32) -> Result<Arc<RegisteredConceptScheme>, Failure> {
        let trimmed = id.trim();
        if trimmed.is_empty() {
            return Err(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                field,
                "concept scheme identifier must not be empty or blank",
            ));
        }
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        if let Some(found) =
            guard.iter().find(|e| e.name == trimmed).or_else(|| guard.iter().find(|e| e.scheme.scheme_id() == trimmed))
        {
            return Ok(Arc::clone(found));
        }
        Err(Failure::new(TURBO_E_BUNDLE_NOT_FOUND, field, format!("concept scheme {trimmed:?} is not loaded")))
    }

    pub(crate) fn load_request(&self, req: LoadConceptSchemeRequest) -> Result<ConceptSchemeCapabilities, Failure> {
        let has_path = !req.path.trim().is_empty();
        let has_content = !req.content.is_empty();
        if has_path == has_content {
            return Err(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                0,
                "LoadConceptScheme requires exactly one of path or content",
            ));
        }
        let mut read_opts = SchemeReadOptions::new();
        if !req.scheme_id.trim().is_empty() {
            read_opts.scheme_id = Some(req.scheme_id.trim().to_owned());
        }
        if !req.languages.is_empty() {
            read_opts.languages = req.languages;
        }
        if !req.base_iri.trim().is_empty() {
            read_opts.base_iri = Some(req.base_iri.trim().to_owned());
        }
        let explicit_fmt = parse_scheme_format(&req.format)?;
        let scheme = if has_path {
            let p = Path::new(req.path.trim());
            match explicit_fmt {
                Some(fmt) => {
                    let bytes = std::fs::read(p).map_err(|e| {
                        Failure::new(
                            TURBO_E_INVALID_ARGUMENT,
                            2,
                            format!("failed to read concept scheme '{}': {e}", p.display()),
                        )
                    })?;
                    read_scheme(&bytes, fmt, &read_opts)
                }
                None => read_scheme_path(p, &read_opts),
            }
        } else {
            let fmt = explicit_fmt.unwrap_or_else(|| SchemeFormat::sniff(&req.content));
            read_scheme(&req.content, fmt, &read_opts)
        }
        .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 0, e.to_string()))?;

        let mut prov_opts = ConceptProviderOptions::default();
        if let Some(min_sim) = req.min_dense_similarity {
            prov_opts.min_dense_similarity = min_sim;
        }
        let reg =
            RegisteredConceptScheme::build(Some(req.name.as_str()), scheme, Some(req.provider_id.as_str()), prov_opts)
                .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 0, e))?;

        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|e| e.name == reg.name) {
            guard[pos] = Arc::clone(&reg);
        } else {
            if guard.len() >= MAX_CONCEPT_SCHEMES {
                return Err(Failure::new(
                    TURBO_E_CAPACITY,
                    0,
                    format!("loaded concept schemes reached maximum capacity ({MAX_CONCEPT_SCHEMES})"),
                ));
            }
            guard.push(Arc::clone(&reg));
        }
        Ok(reg.capabilities())
    }

    pub(crate) fn register_with_embeddings(
        &self,
        name: Option<&str>,
        scheme: ConceptScheme,
        provider_id: Option<&str>,
        options: ConceptProviderOptions,
        embeddings: &turbo_entity_linker::vocabulary_capture::ConceptEmbeddingSet,
    ) -> Result<ConceptSchemeCapabilities, Failure> {
        let reg = RegisteredConceptScheme::build(name, scheme, provider_id, options.clone())
            .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 5, e))?;
        let vindex = embeddings
            .to_vector_index(&reg.scheme)
            .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 5, e.to_string()))?;
        let provider = OntologyProvider::from_shared_scheme(Arc::clone(&reg.scheme), Arc::new(vindex), options)
            .and_then(|p| p.with_provider_id(reg.provider_id.clone()))
            .map_err(|e| Failure::new(TURBO_E_INVALID_ARGUMENT, 5, e.to_string()))?;
        let key = DenseKey {
            model_id: embeddings.model.id.clone(),
            model_rev: embeddings.model.revision.clone(),
            model_sha: embeddings.model.sha256.clone(),
            dim: embeddings.dim,
            norm: u8::from(embeddings.l2_normalized),
        };
        reg.dense_cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, Arc::new(provider));

        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|e| e.name == reg.name) {
            guard[pos] = Arc::clone(&reg);
        } else {
            if guard.len() >= MAX_CONCEPT_SCHEMES {
                return Err(Failure::new(
                    TURBO_E_CAPACITY,
                    5,
                    format!("loaded concept schemes reached maximum capacity ({MAX_CONCEPT_SCHEMES})"),
                ));
            }
            guard.push(Arc::clone(&reg));
        }
        Ok(reg.capabilities())
    }

    pub(crate) fn unload(&self, name: &str) -> Result<(), Failure> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(Failure::new(TURBO_E_INVALID_ARGUMENT, 1, "name: concept scheme name is required"));
        }
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard
            .iter()
            .position(|e| e.name == trimmed)
            .or_else(|| guard.iter().position(|e| e.scheme.scheme_id() == trimmed))
        {
            guard.remove(pos);
            return Ok(());
        }
        Err(Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 1, format!("no concept scheme {trimmed:?} is loaded")))
    }
}

fn parse_scheme_format(raw: &str) -> Result<Option<SchemeFormat>, Failure> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "turtle" | "ttl" => Ok(Some(SchemeFormat::Turtle)),
        "rdfxml" | "rdf" | "owl" | "xml" | "skos" => Ok(Some(SchemeFormat::RdfXml)),
        "ossie" | "yaml" | "yml" => Ok(Some(SchemeFormat::OssieYaml)),
        _ => Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            4,
            format!("format {trimmed:?}: expected 'turtle', 'rdfxml', or 'ossie'"),
        )),
    }
}
