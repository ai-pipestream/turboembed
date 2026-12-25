//! Ontology and concept-scheme loading (SKOS Turtle and RDF/XML, OWL classes,
//! and Apache Ossie YAML), batched device concept embedding, and dense + alias
//! [`KbProvider`](crate::KbProvider) candidate generation.

pub(crate) mod build;
mod embed;
mod entry;
mod iri;
pub(crate) mod occurrences;
mod ossie;
mod provider;
mod rdfxml;
mod tagger;
mod turtle;

const MAX_NESTING: usize = 64;

use std::fmt;
use std::path::Path;

pub use embed::{ConceptEncoder, EmbeddedSlices};
pub use entry::ConceptProviderEntry;
pub use occurrences::ConceptInputSelection;
pub use provider::{ConceptProviderOptions, OntologyProvider};
pub use tagger::{ConceptTagger, ConceptTaggerConfig, TaggedConcepts};

/// Supported concept-scheme serialization formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SchemeFormat {
    /// W3C Turtle (`.ttl`, `.turtle`), covering SKOS concepts and OWL classes.
    Turtle,
    /// W3C RDF/XML (`.rdf`, `.owl`, `.xml`, `.skos`), covering SKOS concepts and OWL classes.
    RdfXml,
    /// Apache Ossie ontology YAML (`.yaml`, `.yml`).
    OssieYaml,
}

impl SchemeFormat {
    /// Infers the serialization format from a file path's extension, if recognized.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "ttl" | "turtle" | "nt" => Some(Self::Turtle),
            "rdf" | "owl" | "xml" | "skos" => Some(Self::RdfXml),
            "yaml" | "yml" => Some(Self::OssieYaml),
            _ => None,
        }
    }

    /// Infers the serialization format by inspecting leading non-comment content of `bytes`.
    pub fn sniff(bytes: &[u8]) -> Self {
        const BOM: &[u8] = b"\xEF\xBB\xBF";
        let raw = if bytes.starts_with(BOM) { &bytes[BOM.len()..] } else { bytes };
        let Ok(text) = std::str::from_utf8(raw) else {
            return Self::Turtle;
        };
        let trimmed = text.trim_start();
        if trimmed.starts_with('<')
            && !trimmed.starts_with("<http://")
            && !trimmed.starts_with("<https://")
            && (trimmed.starts_with("<?xml")
                || trimmed.starts_with("<!DOCTYPE")
                || trimmed.starts_with("<!--")
                || trimmed.get(1..).and_then(|s| s.chars().next()).is_some_and(|c| c.is_alphabetic() || c == '_'))
        {
            return Self::RdfXml;
        }
        for line in trimmed.lines() {
            let l = line.trim_start();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            if l.starts_with("@prefix")
                || l.starts_with("@base")
                || l.get(..7).is_some_and(|s| s.eq_ignore_ascii_case("prefix "))
                || l.get(..5).is_some_and(|s| s.eq_ignore_ascii_case("base "))
                || l.starts_with('<')
            {
                return Self::Turtle;
            }
            if l.starts_with("---") || l.contains(':') && !l.ends_with('.') && !l.ends_with(';') {
                return Self::OssieYaml;
            }
            break;
        }
        Self::Turtle
    }
}

impl fmt::Display for SchemeFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Turtle => f.write_str("Turtle"),
            Self::RdfXml => f.write_str("RDF/XML"),
            Self::OssieYaml => f.write_str("Ossie YAML"),
        }
    }
}

/// Options controlling how a [`ConceptScheme`] is read and validated.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SchemeReadOptions {
    /// Optional explicit scheme identifier overriding any scheme IRI or name in the file.
    pub scheme_id: Option<String>,
    /// Requested BCP 47 language tags in priority order (empty accepts all languages).
    /// When non-empty, every concept must carry at least one preferred label matching
    /// one of the requested language tags or loading refuses the concept by IRI.
    pub languages: Vec<String>,
    /// Optional base IRI used to resolve relative IRIs when the file declares no base.
    pub base_iri: Option<String>,
}

impl SchemeReadOptions {
    /// Creates default options accepting labels in all languages.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit scheme identifier (used as [`KbProvider::provider_id`](crate::KbProvider::provider_id)).
    pub fn with_scheme_id(mut self, scheme_id: impl Into<String>) -> Self {
        self.scheme_id = Some(scheme_id.into());
        self
    }

    /// Restricts loaded labels to the given BCP 47 language prefixes in priority order.
    pub fn with_languages<I, S>(mut self, languages: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.languages = languages.into_iter().map(Into::into).collect();
        self
    }

    /// Sets a fallback base IRI for resolving relative IRIs in the file.
    pub fn with_base_iri(mut self, base_iri: impl Into<String>) -> Self {
        self.base_iri = Some(base_iri.into());
        self
    }
}

/// One text literal paired with its optional BCP 47 language tag.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalizedText {
    pub text: String,
    pub lang: Option<String>,
}

impl LocalizedText {
    pub fn new(text: impl Into<String>, lang: Option<String>) -> Self {
        Self { text: text.into(), lang }
    }
}

/// One validated ontology concept or class in a [`ConceptScheme`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Concept {
    /// Canonical absolute IRI of this concept.
    pub iri: String,
    /// Preferred labels (`skos:prefLabel`, `rdfs:label`, or Ossie `name`), non-empty.
    pub pref_labels: Vec<LocalizedText>,
    /// Alternative labels (`skos:altLabel` or Ossie aliases).
    pub alt_labels: Vec<LocalizedText>,
    /// Hidden lexical labels (`skos:hiddenLabel`) used for alias lookup only.
    pub hidden_labels: Vec<LocalizedText>,
    /// Definitions or comments (`skos:definition`, `rdfs:comment`, or Ossie `description`).
    pub definitions: Vec<LocalizedText>,
    /// Broader or superclass concept IRIs (`skos:broader`, `rdfs:subClassOf`, Ossie `extends`).
    pub broader: Vec<String>,
    /// Narrower or subclass concept IRIs (`skos:narrower`).
    pub narrower: Vec<String>,
    /// Associatively related concept IRIs (`skos:related`, Ossie `related` / `relationships`).
    pub related: Vec<String>,
}

impl Concept {
    /// Primary display label, or the IRI for an unvalidated concept with no label.
    pub fn canonical_label(&self) -> &str {
        self.pref_labels.first().map_or(self.iri.as_str(), |label| label.text.as_str())
    }

    /// Best preferred label matching `languages` (BCP 47 prefix priority order),
    /// falling back to [`Self::canonical_label`] when `languages` is empty or
    /// no preferred label matches the requested tags.
    pub fn preferred_label(&self, languages: &[String]) -> &str {
        if languages.is_empty() {
            return self.canonical_label();
        }
        self.pref_labels
            .iter()
            .enumerate()
            .filter_map(|(ord, l)| build::lang_rank(languages, l.lang.as_deref()).map(|rank| (rank, ord, l)))
            .min_by_key(|&(rank, ord, _)| (rank, ord))
            .map_or_else(|| self.canonical_label(), |(_, _, l)| l.text.as_str())
    }

    /// Canonical passage text embedded by the dense encoder at load time:
    /// preferred labels, distinct alternative labels, and definitions.
    pub fn embedding_text(&self) -> String {
        let mut seen = Vec::<&str>::new();
        let mut prefs = Vec::<&str>::new();
        for p in &self.pref_labels {
            let t = p.text.as_str();
            if !seen.iter().any(|s| s.eq_ignore_ascii_case(t)) {
                seen.push(t);
                prefs.push(t);
            }
        }
        let mut alts = Vec::<&str>::new();
        for a in &self.alt_labels {
            let t = a.text.as_str();
            if !seen.iter().any(|s| s.eq_ignore_ascii_case(t)) {
                seen.push(t);
                alts.push(t);
            }
        }
        let head =
            if alts.is_empty() { prefs.join("; ") } else { format!("{} ({})", prefs.join("; "), alts.join(", ")) };
        if self.definitions.is_empty() {
            head
        } else {
            let defs: Vec<&str> = self.definitions.iter().map(|d| d.text.as_str()).collect();
            format!("{head}: {}", defs.join(" "))
        }
    }

    /// Sorted, deduplicated union of `broader`, `narrower`, and `related` IRIs
    /// (excluding `self.iri`), used for document-level coherence scoring.
    pub fn related_iris(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .broader
            .iter()
            .chain(&self.narrower)
            .chain(&self.related)
            .filter(|&r| r != &self.iri)
            .cloned()
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Validated in-memory ontology or SKOS concept scheme.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConceptScheme {
    scheme_id: String,
    concepts: Vec<Concept>,
}

impl ConceptScheme {
    /// Builds and validates a [`ConceptScheme`] from explicit concepts.
    pub fn new(scheme_id: impl Into<String>, concepts: Vec<Concept>) -> Result<Self, SchemeError> {
        build::validate_direct_scheme(scheme_id.into(), concepts)
    }

    /// Stable scheme identifier (used as [`KbProvider::provider_id`](crate::KbProvider::provider_id)).
    pub fn scheme_id(&self) -> &str {
        &self.scheme_id
    }

    pub fn len(&self) -> usize {
        self.concepts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.concepts.is_empty()
    }

    pub fn concepts(&self) -> &[Concept] {
        &self.concepts
    }

    pub fn concept_by_iri(&self, iri: &str) -> Option<&Concept> {
        self.concepts.iter().find(|c| c.iri == iri)
    }
}

/// Structured errors returned when reading, validating, or indexing a [`ConceptScheme`].
#[derive(Clone, Debug, PartialEq)]
pub enum SchemeError {
    BlankSchemeId,
    EmptyScheme { scheme_id: String },
    BlankLanguageTag,
    InvalidIri { iri: String, detail: String },
    DuplicateConceptIri { iri: String },
    MissingLabel { iri: String },
    NoLabelInRequestedLanguages { iri: String, requested: Vec<String>, available: Vec<String> },
    InvalidOptions { detail: String },
    ParseError { format: SchemeFormat, line: usize, detail: String },
    IoError { path: String, detail: String },
    EncodeError { detail: String },
    IndexError { detail: String },
}

impl fmt::Display for SchemeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlankSchemeId => f.write_str("concept scheme id must not be blank"),
            Self::EmptyScheme { scheme_id } => write!(f, "concept scheme '{scheme_id}' contains no concepts"),
            Self::BlankLanguageTag => f.write_str("requested language tag must not be blank"),
            Self::InvalidIri { iri, detail } => write!(f, "invalid concept IRI '{iri}': {detail}"),
            Self::DuplicateConceptIri { iri } => {
                write!(f, "concept scheme contains duplicate concept IRI '{iri}'")
            }
            Self::MissingLabel { iri } => write!(f, "concept '{iri}' has no label"),
            Self::NoLabelInRequestedLanguages { iri, requested, available } => write!(
                f,
                "concept '{iri}' has no label in requested languages [{}] (available: [{}])",
                requested.join(", "),
                available.join(", ")
            ),
            Self::InvalidOptions { detail } => write!(f, "invalid concept provider options: {detail}"),
            Self::ParseError { format, line, detail } => {
                write!(f, "{format} parse error at line {line}: {detail}")
            }
            Self::IoError { path, detail } => write!(f, "failed to read concept scheme '{path}': {detail}"),
            Self::EncodeError { detail } => write!(f, "failed to embed concept scheme: {detail}"),
            Self::IndexError { detail } => write!(f, "concept vector index error: {detail}"),
        }
    }
}

impl std::error::Error for SchemeError {}

/// Reads and validates a [`ConceptScheme`] from `bytes` in `format`.
pub fn read_scheme(
    bytes: &[u8],
    format: SchemeFormat,
    options: &SchemeReadOptions,
) -> Result<ConceptScheme, SchemeError> {
    match format {
        SchemeFormat::Turtle => turtle::read_turtle(bytes, options),
        SchemeFormat::RdfXml => rdfxml::read_rdfxml(bytes, options),
        SchemeFormat::OssieYaml => ossie::read_ossie_yaml(bytes, options),
    }
}

/// Reads and validates a [`ConceptScheme`] from `path`, inferring [`SchemeFormat`]
/// from the file extension (falling back to content sniffing for unknown extensions).
pub fn read_scheme_path(path: &Path, options: &SchemeReadOptions) -> Result<ConceptScheme, SchemeError> {
    let bytes = std::fs::read(path)
        .map_err(|e| SchemeError::IoError { path: path.display().to_string(), detail: e.to_string() })?;
    let format = SchemeFormat::from_path(path).unwrap_or_else(|| SchemeFormat::sniff(&bytes));
    read_scheme(&bytes, format, options)
}
