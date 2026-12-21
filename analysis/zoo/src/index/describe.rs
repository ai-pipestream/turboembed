//! Searchable metadata, task categories, and device tiers for index
//! [`Artifact`] entries.

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{Artifact, Component, Format, Kind, Task};

/// Upper bound (`64 MiB`) for artifacts classified as [`DeviceTier::Edge`]
/// when no explicit `device_tier` is recorded.
pub const EDGE_TIER_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Upper bound (`768 MiB`) for artifacts classified as [`DeviceTier::Cpu`]
/// when no explicit `device_tier` is recorded.
pub const CPU_TIER_MAX_BYTES: u64 = 768 * 1024 * 1024;

constant_enum! {
    /// Target hardware tier for running an artifact.
    DeviceTier, "a device tier" {
        /// Lightweight artifacts (`<= 64 MiB`), static models, classifier
        /// heads, tokenizers, and lexicons suited to constrained targets.
        Edge => "TIER_EDGE",
        /// Compact and base neural checkpoints (`<= 768 MiB`) suited to
        /// general CPU inference.
        Cpu => "TIER_CPU",
        /// Large checkpoints (`> 768 MiB`) suited to GPU accelerators.
        Gpu => "TIER_GPU",
        /// Bundles carrying compiled OpenVINO IR graphs for Intel NPUs.
        Npu => "TIER_NPU",
        /// Bundles carrying compiled `.hef` artifacts for Hailo accelerators.
        Hailo => "TIER_HAILO",
    }
}

constant_enum! {
    /// High-level task category an artifact serves across encoder bundles,
    /// analysis models, heads, lexicons, and datasets.
    ZooTask, "a task" {
        /// Dense, static, sparse, or late-interaction text embeddings.
        Embed => "TASK_EMBED",
        /// Cross-encoder passage reranking.
        Rerank => "TASK_RERANK",
        /// Extractive question answering over a context span.
        ExtractiveQa => "TASK_EXTRACTIVE_QA",
        /// Document, zero-shot, language, or aspect-polarity classification.
        Classification => "TASK_CLASSIFICATION",
        /// Span, entity, schema, relation, PII, or coreference extraction.
        Extraction => "TASK_EXTRACTION",
        /// Part-of-speech tagging, lemmatization, chunking, or parsing.
        Syntax => "TASK_SYNTAX",
        /// Tokenization or sentence boundary segmentation.
        Segmentation => "TASK_SEGMENTATION",
        /// Word frequency or dictionary lexicon.
        Lexicon => "TASK_LEXICON",
        /// Training or evaluation corpus dataset.
        Dataset => "TASK_DATASET",
    }
}

impl From<Task> for ZooTask {
    fn from(task: Task) -> Self {
        match task {
            Task::Embed => ZooTask::Embed,
            Task::Rerank => ZooTask::Rerank,
            Task::ExtractiveQa => ZooTask::ExtractiveQa,
        }
    }
}

impl Component {
    /// Short human-readable title for this component.
    pub const fn label(self) -> &'static str {
        match self {
            Component::Lemmatizer => "Lemmatizer",
            Component::Tokenizer => "Tokenizer",
            Component::SentenceDetector => "Sentence detector",
            Component::Pos => "Part-of-speech tagger",
            Component::NameFinder => "Named-entity finder",
            Component::Chunker => "Phrase chunker",
            Component::Parser => "Constituency parser",
            Component::LanguageDetector => "Language detector",
            Component::DocumentCategorizer => "Document categorizer",
            Component::EntityExtractor => "Entity extractor",
            Component::SchemaExtractor => "Schema extractor",
            Component::RelationExtractor => "Relation extractor",
            Component::ExtractiveQa => "Extractive question answering",
            Component::ZeroShotCategorizer => "Zero-shot categorizer",
            Component::DependencyParser => "Dependency parser",
            Component::CoreferenceResolver => "Coreference resolver",
            Component::DenseEncoder => "Dense text encoder",
            Component::SparseEncoder => "Sparse text encoder",
            Component::LateInteractionEncoder => "Late-interaction encoder",
            Component::Reranker => "Cross-encoder reranker",
            Component::AspectSentiment => "Aspect sentiment analyzer",
            Component::PiiDetector => "PII detector",
        }
    }

    /// Plain one-line description of what this component computes.
    pub const fn purpose(self) -> &'static str {
        match self {
            Component::Lemmatizer => "Reduces inflected tokens to dictionary lemmas",
            Component::Tokenizer => "Splits text into tokens",
            Component::SentenceDetector => "Splits text into sentences",
            Component::Pos => "Tags tokens with parts of speech",
            Component::NameFinder => "Finds named-entity spans",
            Component::Chunker => "Groups tokens into shallow syntactic phrases",
            Component::Parser => "Builds constituency parse trees",
            Component::LanguageDetector => "Identifies the language of text",
            Component::DocumentCategorizer => "Classifies text into document categories",
            Component::EntityExtractor => "Extracts open-vocabulary named-entity spans",
            Component::SchemaExtractor => "Extracts structured entities, classes, and schema fields",
            Component::RelationExtractor => "Extracts typed relations between entity spans",
            Component::ExtractiveQa => "Answers questions with spans from a context passage",
            Component::ZeroShotCategorizer => "Scores text against caller-supplied labels",
            Component::DependencyParser => "Predicts typed dependency arcs between tokens",
            Component::CoreferenceResolver => "Links mentions into coreference chains",
            Component::DenseEncoder => "Embeds text into one pooled dense vector",
            Component::SparseEncoder => "Embeds text into sparse vocabulary term weights",
            Component::LateInteractionEncoder => "Embeds text into per-token vectors for late interaction",
            Component::Reranker => "Scores query and passage pairs for relevance",
            Component::AspectSentiment => "Extracts aspect spans and sentiment polarity",
            Component::PiiDetector => "Detects personally identifiable information spans",
        }
    }

    /// The high-level [`ZooTask`] this component serves.
    pub const fn zoo_task(self) -> ZooTask {
        match self {
            Component::DenseEncoder | Component::SparseEncoder | Component::LateInteractionEncoder => ZooTask::Embed,
            Component::Reranker => ZooTask::Rerank,
            Component::ExtractiveQa => ZooTask::ExtractiveQa,
            Component::LanguageDetector
            | Component::DocumentCategorizer
            | Component::ZeroShotCategorizer
            | Component::AspectSentiment => ZooTask::Classification,
            Component::NameFinder
            | Component::EntityExtractor
            | Component::SchemaExtractor
            | Component::RelationExtractor
            | Component::CoreferenceResolver
            | Component::PiiDetector => ZooTask::Extraction,
            Component::Lemmatizer
            | Component::Pos
            | Component::Chunker
            | Component::Parser
            | Component::DependencyParser => ZooTask::Syntax,
            Component::Tokenizer | Component::SentenceDetector => ZooTask::Segmentation,
        }
    }
}

impl Artifact {
    /// Sum of all pinned file sizes in bytes.
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    /// High-level [`ZooTask`] for search and faceting, derived from the
    /// bundle's task, the entry's component, or its artifact kind/format.
    pub fn zoo_task(&self) -> Option<ZooTask> {
        if let Some(bundle) = &self.bundle {
            return Some(ZooTask::from(bundle.task));
        }
        if let Some(component) = self.component {
            return Some(component.zoo_task());
        }
        match self.kind {
            Kind::Dataset => Some(ZooTask::Dataset),
            Kind::Lexicon => Some(ZooTask::Lexicon),
            Kind::Centroids => Some(ZooTask::Classification),
            Kind::Model if self.format == Format::Sentencepiece => Some(ZooTask::Segmentation),
            Kind::Model | Kind::Head => None,
        }
    }

    /// Target [`DeviceTier`] for search and faceting: the entry's explicit
    /// `device_tier` when recorded, else `None` for datasets, [`DeviceTier::Hailo`]
    /// for `.hef` artifacts, [`DeviceTier::Npu`] for OpenVINO IR graphs, or
    /// size-based [`DeviceTier::Edge`] / [`DeviceTier::Cpu`] / [`DeviceTier::Gpu`].
    pub fn effective_device_tier(&self) -> Option<DeviceTier> {
        if let Some(tier) = self.device_tier {
            return Some(tier);
        }
        if self.kind == Kind::Dataset {
            return None;
        }
        if self.files.iter().any(|f| f.path.as_str().ends_with(".hef")) {
            return Some(DeviceTier::Hailo);
        }
        if self.files.iter().any(|f| {
            let p = f.path.as_str();
            p.starts_with("openvino/") || p.ends_with(".xml")
        }) {
            return Some(DeviceTier::Npu);
        }
        let bytes = self.total_bytes();
        if bytes <= EDGE_TIER_MAX_BYTES {
            Some(DeviceTier::Edge)
        } else if bytes <= CPU_TIER_MAX_BYTES {
            Some(DeviceTier::Cpu)
        } else {
            Some(DeviceTier::Gpu)
        }
    }

    /// Display title used by search and CLI output: the explicit `title`
    /// when recorded, else the bundle's `model`, else a concise name
    /// derived from attribution, component, or id.
    pub fn effective_title(&self) -> Cow<'_, str> {
        if let Some(title) = &self.title {
            return Cow::Borrowed(title.as_str());
        }
        if let Some(bundle) = &self.bundle {
            return Cow::Borrowed(bundle.model.as_str());
        }
        if let Some(derived) = self.attribution.as_deref().and_then(|attr| derived_attribution_title(self.kind, attr)) {
            return Cow::Borrowed(derived);
        }
        if let Some(component) = self.component {
            return Cow::Borrowed(component.label());
        }
        if self.format == Format::Sentencepiece {
            return Cow::Borrowed("SentencePiece tokenizer");
        }
        Cow::Borrowed(self.id.as_str())
    }

    /// Concise one-line summary for CLI listings.
    pub fn summary_description(&self) -> Cow<'_, str> {
        if let Some(desc) = &self.description {
            return Cow::Borrowed(desc.as_str());
        }
        let base = if let Some(c) = self.component {
            c.purpose()
        } else if self.format == Format::Sentencepiece {
            "SentencePiece tokenizer vocabulary and configuration"
        } else {
            kind_purpose(self.kind)
        };
        match self.trained_on.first() {
            Some(first) => Cow::Owned(format!("{base} (trained on {})", first.name)),
            None => Cow::Borrowed(base),
        }
    }

    /// Full searchable description text: explicit `description` when set on
    /// the entry, else the derived purpose, training dataset names, and
    /// attribution text.
    pub fn effective_description(&self) -> Cow<'_, str> {
        if let Some(desc) = &self.description {
            return Cow::Borrowed(desc.as_str());
        }
        let mut out = self.summary_description().into_owned();
        for data in &self.trained_on {
            out.push(' ');
            out.push_str(&data.name);
        }
        if let Some(attr) = &self.attribution {
            out.push(' ');
            out.push_str(attr);
        }
        Cow::Owned(out)
    }
}

const fn kind_purpose(kind: Kind) -> &'static str {
    match kind {
        Kind::Model => "Analysis model files",
        Kind::Head => "Classifier head on a shared encoder",
        Kind::Lexicon => "Word frequency lexicon",
        Kind::Centroids => "Label centroid vectors",
        Kind::Dataset => "Training and evaluation dataset",
    }
}

fn derived_attribution_title(kind: Kind, attr: &str) -> Option<&str> {
    if kind == Kind::Dataset
        && let Some(rest) = attr.strip_prefix("Trained on ")
    {
        let end = rest.find([',', '(']).unwrap_or(rest.len());
        let name = rest[..end].trim();
        if !name.is_empty() {
            return Some(name);
        }
    }
    if attr.starts_with("Trained ") || attr.starts_with("Experimental ") {
        return None;
    }
    let before_at = attr.split_once(" at ").map(|(head, _)| head).unwrap_or(attr);
    let before_by = before_at.split_once(" by ").map(|(head, _)| head).unwrap_or(before_at);
    let before_paren = before_by.split_once(" (").map(|(head, _)| head).unwrap_or(before_by);
    let candidate = before_paren.trim().trim_end_matches('.');
    (!candidate.is_empty() && candidate.len() <= 80).then_some(candidate)
}
