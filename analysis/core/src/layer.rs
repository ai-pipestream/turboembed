//! What a layer is, how a document names one, and where it came from.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::span::{Overlap, TextSpans};
use crate::splice::LayerSplicer;

/// Optional ontology concept IRI (RFC 3987) and concept-scheme identifier
/// bound to one label in a [`TagSet`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TagConcept {
    pub iri: Option<Box<str>>,
    pub scheme: Option<Box<str>>,
}

impl TagConcept {
    pub fn new(iri: Option<impl Into<Box<str>>>, scheme: Option<impl Into<Box<str>>>) -> Self {
        Self { iri: iri.map(Into::into), scheme: scheme.map(Into::into) }
    }

    pub fn is_empty(&self) -> bool {
        self.iri.is_none() && self.scheme.is_none()
    }

    pub fn check(&self) -> Result<(), String> {
        if let Some(iri) = &self.iri {
            crate::iri::check_absolute_iri(iri)?;
        }
        if let Some(scheme) = &self.scheme {
            crate::iri::check_scheme_id(scheme)?;
        }
        Ok(())
    }
}

/// A closed set of labels (a POS tag set, entity kinds, dependency
/// relations, edge kinds), interned: a layer stores a u16 per item,
/// never a string.
#[derive(Debug, Default)]
pub struct TagSet {
    pub name: String,
    names: Vec<Box<str>>,
    index: HashMap<Box<str>, u16>,
    /// Empty when no label carries a concept IRI or scheme; otherwise one
    /// validated [`TagConcept`] per label in `0..names.len()`.
    concepts: Vec<TagConcept>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tag(pub u16);

impl Tag {
    /// No label: what a layer item holds when nothing was predicted, the
    /// categorizer's abstention (no category cleared its threshold). Never
    /// a [`TagSet`] index; readers see it as the empty name.
    pub const NONE: Tag = Tag(u16::MAX);
}

impl TagSet {
    pub fn new(name: &str, labels: &[&str]) -> Arc<TagSet> {
        Self::build(name, labels, Vec::new())
    }

    /// Builds a [`TagSet`] where labels carry optional ontology concept IRIs
    /// and scheme identifiers, validating every present IRI against RFC 3987.
    pub fn try_with_concepts(
        name: &str,
        labels: &[&str],
        mut concepts: Vec<TagConcept>,
    ) -> Result<Arc<TagSet>, String> {
        if labels.len() > usize::from(u16::MAX) + 1 {
            return Err("a tag set longer than a u16 can index".into());
        }
        if !concepts.is_empty() && concepts.len() != labels.len() {
            return Err(format!("{} concept entries for {} labels", concepts.len(), labels.len()));
        }
        for c in &concepts {
            c.check()?;
        }
        if concepts.iter().all(TagConcept::is_empty) {
            concepts.clear();
        }
        Ok(Self::build(name, labels, concepts))
    }

    fn build(name: &str, labels: &[&str], concepts: Vec<TagConcept>) -> Arc<TagSet> {
        let names: Vec<Box<str>> = labels.iter().map(|&l| l.into()).collect();
        let mut index = HashMap::with_capacity(names.len());
        for (i, n) in names.iter().enumerate() {
            index.entry(n.clone()).or_insert(i as u16);
        }
        Arc::new(TagSet { name: name.into(), names, index, concepts })
    }

    pub fn tag(&self, label: &str) -> Option<Tag> {
        self.index.get(label).map(|&i| Tag(i))
    }

    /// Looks up the tag matching `(label, iri, scheme)`.
    pub fn tag_with_concept(&self, label: &str, iri: Option<&str>, scheme: Option<&str>) -> Option<Tag> {
        if !self.has_concepts() && iri.is_none() && scheme.is_none() {
            return self.tag(label);
        }
        (0..self.names.len())
            .find(|&i| {
                let t = Tag(i as u16);
                &*self.names[i] == label && self.iri(t) == iri && self.scheme(t) == scheme
            })
            .map(|i| Tag(i as u16))
    }

    pub fn label(&self, t: Tag) -> &str {
        &self.names[t.0 as usize]
    }

    pub fn has_concepts(&self) -> bool {
        !self.concepts.is_empty()
    }

    pub fn concepts(&self) -> &[TagConcept] {
        &self.concepts
    }

    pub fn concept(&self, t: Tag) -> Option<&TagConcept> {
        self.concepts.get(t.0 as usize)
    }

    pub fn iri(&self, t: Tag) -> Option<&str> {
        self.concept(t).and_then(|c| c.iri.as_deref())
    }

    pub fn scheme(&self, t: Tag) -> Option<&str> {
        self.concept(t).and_then(|c| c.scheme.as_deref())
    }

    pub fn check_concepts(&self) -> Result<(), String> {
        if !self.concepts.is_empty() && self.concepts.len() != self.names.len() {
            return Err(format!("{} concept entries for {} labels", self.concepts.len(), self.names.len()));
        }
        for c in &self.concepts {
            c.check()?;
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The ordered label definitions in this tag set (`Tag(i)` maps to `labels()[i]`).
    pub fn labels(&self) -> &[Box<str>] {
        &self.names
    }

    /// Deterministic fingerprint of this tag set's name, ordered label
    /// definitions, and any bound concept IRIs or scheme identifiers.
    pub fn content_hash(&self) -> u64 {
        let mut h = crate::hash::Fnv1a::new();
        h.str("turbo:tagset:v1").str(&self.name).usize(self.names.len());
        for label in &self.names {
            h.str(label);
        }
        if self.has_concepts() {
            h.str("turbo:tagset-concepts:v1");
            for c in &self.concepts {
                for opt in [&c.iri, &c.scheme] {
                    match opt {
                        None => {
                            h.u8(0);
                        }
                        Some(v) => {
                            h.u8(1).str(v);
                        }
                    }
                }
            }
        }
        h.finish()
    }
}

/// A layer: one typed, columnar result over a document. Each layer is its
/// own Rust type (Sentences, Tokens, PosTags, Dependencies, Chunks...),
/// so reading one gives that type, with its own fields, not a list of
/// generic annotations. Add-ons define new layer types in their own
/// crates; the container never enumerates them.
pub trait Layer: Any + Send + Sync + Sized {
    /// The stable, namespaced id the wire and provenance use. A shared
    /// layer's id is in the `turbo:` namespace, from [`crate::ids`]
    /// ("turbo:tokens", "turbo:pos"); an add-on's own layers are in
    /// its own namespace ("acme:invoice-fields").
    const ID: &'static str;
    /// Bumped when what the layer's fields mean changes.
    const SCHEMA: u16 = 1;
    /// For a layer generic over another (`Vectors<Sentences>`,
    /// `Groups<Tokens>`), that layer's name, or for a layer generic over
    /// two (`Edges<From, To>`), the first one's, so distinct instantiations
    /// have distinct names. It is the inner layer's full name, so nested
    /// generic layers stay distinct too: `Groups<Edges<Entities, Tokens>>`
    /// is `turbo:groups<turbo:edges<turbo:entities, turbo:tokens>>`.
    const OF: Option<&'static LayerName> = None;
    /// For a layer generic over two layers (`Edges<From, To>`), the second
    /// one's name, so `Edges<Entities, Tokens>` is
    /// `turbo:edges<turbo:entities, turbo:tokens>`. Set only with `OF`.
    const TO: Option<&'static LayerName> = None;
    /// The static name a `KeyId` points at.
    const NAME: &'static LayerName = &LayerName { id: Self::ID, of: Self::OF, to: Self::TO };
    /// What overlap the layer's spans may have when anchored to text.
    const OVERLAP: Overlap = Overlap::None;

    /// What the layer's items are anchored to.
    fn anchor() -> Anchor {
        Anchor::Text
    }

    /// How many items it holds.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// For a layer anchored to text: the view its spans are in, the
    /// envelope columns (`[start]` and `[end]`), and the fragment columns
    /// (`[frag_start]`, `[frag_end]` and `[frag_item_end]`), so the
    /// container can check `Self::OVERLAP`, every envelope and every
    /// fragment before it takes the layer.
    fn text_spans(&self) -> Option<TextSpans<'_>> {
        None
    }

    /// The other layers its items point into by index, besides an anchor:
    /// a token's sentence, an entity's tokens, an edge's endpoints. Each is
    /// named by its key (`Key::DEFAULT` unless the layer names a specific
    /// instance), with one past the largest index held. The document checks
    /// that every index is inside that layer, and records which instance of
    /// it the layer was made on, as it does an anchor.
    fn indexes(&self) -> Vec<(KeyId, usize)> {
        Vec::new()
    }

    /// For a text layer over [`crate::ViewId::PENDING`], written by the
    /// step that writes the view it is over: moves its spans onto `view`,
    /// the id the document gave that view. Called when a step's outputs are
    /// stored, for every output after a view. A layer that never sits over
    /// a pending view keeps the default, which does nothing, and is refused
    /// by the document if it is over one.
    fn bind_pending_view(&mut self, _view: crate::ViewId) {}

    /// Invariants only the layer knows: tags inside their tag set, heads
    /// inside their sentence, columns of one length.
    fn check(&self) -> Result<(), String> {
        Ok(())
    }

    /// Invariants requiring the document, checked after `check`, anchor lengths
    /// and index bounds, before insertion. `on` contains the resolved anchor
    /// first, followed by indexed layers, including their actual instance names.
    /// This also runs when restoring a layer through a graph codec.
    fn check_document(&self, _doc: &crate::Document, _on: &[KeyId]) -> Result<(), String> {
        Ok(())
    }

    /// Deterministic fingerprint for payload fields not covered by `len()`,
    /// `text_spans()`, and `indexes()`.
    ///
    /// Returning `Some(hash)` certifies that `hash` covers all semantically
    /// significant payload columns of `Self`, enabling upstream content-cutoff
    /// caching when a producer re-runs and yields an identical layer value.
    /// Returning `None` (the default) marks the layer as having no complete
    /// payload fingerprint, so downstream steps reading `Self` never skip on
    /// structural-only equality.
    fn content_hash(&self) -> Option<u64> {
        None
    }

    /// How [`Analyzer::run_spliced`](crate::Analyzer::run_spliced) carries
    /// the layer's items across an edit: `Some(Splicer::<Self>::boxed())`
    /// for a layer that implements [`Splice`](crate::splice::Splice). With
    /// `None` (the default) a step writing the layer is re-run whole.
    fn splicer() -> Option<Box<dyn LayerSplicer>> {
        None
    }

    /// Feeds all semantically significant payload columns directly into a
    /// 256-bit [`turbo_sha256::Sha256`] hasher for [`Document::content_digest`](crate::Document::content_digest),
    /// returning `true` when this layer provides a complete payload fingerprint.
    /// Defaults to folding [`Self::content_hash`] when present.
    fn content_sha256(&self, hasher: &mut turbo_sha256::Sha256) -> bool {
        match self.content_hash() {
            Some(hash) => {
                hasher.u64(hash);
                true
            }
            None => false,
        }
    }
}

/// What a layer's items hang on.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Anchor {
    /// Each item carries a span of one text view.
    Text,
    /// Item i describes item i of another layer: a tag per token, a vector
    /// per sentence. The container checks the lengths match.
    Aligned { ty: TypeId, layer: &'static LayerName },
    /// The layer describes the document as a whole: its language, its
    /// category. No spans.
    Document,
}

impl Anchor {
    pub fn aligned<L: Layer>() -> Anchor {
        Anchor::Aligned { ty: TypeId::of::<L>(), layer: L::NAME }
    }
}

/// Names one instance of layer `L` on a document. Most layers have one
/// instance, `Key::DEFAULT`; a gold layer beside a predicted one, or two
/// tokenizations, are two names.
pub struct Key<L> {
    pub name: &'static str,
    _l: PhantomData<fn() -> L>,
}

impl<L: Layer> Key<L> {
    pub const DEFAULT: Key<L> = Key { name: "", _l: PhantomData };

    pub const fn named(name: &'static str) -> Key<L> {
        Key { name, _l: PhantomData }
    }

    pub const fn id(&self) -> KeyId {
        KeyId { ty: TypeId::of::<L>(), layer: L::NAME, name: self.name }
    }
}

impl<L> Clone for Key<L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<L> Copy for Key<L> {}
impl<L> fmt::Debug for Key<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = std::any::type_name::<L>();
        write!(f, "Key<{}>", name.rsplit("::").next().unwrap_or(name))?;
        if !self.name.is_empty() {
            write!(f, "@{}", self.name)?;
        }
        Ok(())
    }
}

/// A layer type's full name: its id, and for a generic layer the full
/// names of the layers it is generic over.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct LayerName {
    pub id: &'static str,
    pub of: Option<&'static LayerName>,
    pub to: Option<&'static LayerName>,
}

impl LayerName {
    /// Returns this layer name as a borrowed `'static` string when it has no
    /// generic type parameters, or formats its full parameterized name.
    pub fn as_cow(&self) -> std::borrow::Cow<'static, str> {
        match (self.of, self.to) {
            (None, None) => std::borrow::Cow::Borrowed(self.id),
            _ => std::borrow::Cow::Owned(self.to_string()),
        }
    }
}

impl fmt::Display for LayerName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id)?;
        match (self.of, self.to) {
            (Some(of), Some(to)) => write!(f, "<{of}, {to}>"),
            (Some(of), None) => write!(f, "<{of}>"),
            (None, Some(to)) => write!(f, "<, {to}>"),
            (None, None) => Ok(()),
        }
    }
}

/// A key with its type erased, for pipelines built at run time. It is the
/// layer's type and the instance's name; the type's own name rides along
/// for messages, so a key stays small enough to pass by value.
#[derive(Copy, Clone)]
pub struct KeyId {
    pub ty: TypeId,
    pub layer: &'static LayerName,
    pub name: &'static str,
}

impl PartialEq for KeyId {
    fn eq(&self, other: &KeyId) -> bool {
        self.ty == other.ty && self.name == other.name
    }
}

impl Eq for KeyId {}

impl std::hash::Hash for KeyId {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.ty.hash(h);
        self.name.hash(h);
    }
}

impl fmt::Debug for KeyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.layer)?;
        if !self.name.is_empty() {
            write!(f, "@{}", self.name)?;
        }
        Ok(())
    }
}

impl fmt::Display for KeyId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

const _: () = assert!(std::mem::size_of::<KeyId>() <= 40);

/// Which model produced a layer, by the bundle's own identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRef {
    pub id: String,
    pub revision: String,
    pub sha256: String,
}

/// Where a model ran. Backends give measurably different numbers (an FP16
/// run is not an FP32 run), so a vector says which it was.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Execution {
    pub backend: String,
    pub device: String,
    pub precision: String,
}

/// Where a layer came from. Every layer has one, so a chunk, an entity or
/// a vector can say exactly what made it and from what.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub annotator: &'static str,
    pub version: &'static str,
    /// A hash of the annotator's configuration.
    pub config: u64,
    pub model: Option<ModelRef>,
    pub execution: Option<Execution>,
    /// The layers it read, optional ones only when they were there.
    pub reads: Vec<KeyId>,
    /// The layers it was made on that its step wrote itself rather than
    /// read: the tokens a tokenizer's own confidence column is aligned to,
    /// or the sentences a sentence and token splitter's tokens index. Only
    /// outputs the step wrote before this one are listed. Empty for a layer
    /// made only on what its step read.
    pub on: Vec<KeyId>,
}

impl Provenance {
    pub fn by(annotator: &'static str) -> Provenance {
        Provenance {
            annotator,
            version: "0",
            config: 0,
            model: None,
            execution: None,
            reads: Vec::new(),
            on: Vec::new(),
        }
    }

    /// Computes the deterministic 256-bit SHA-256 chained provenance digest
    /// for this provenance record against `doc`.
    pub fn chained_digest(&self, doc: &crate::Document) -> crate::doc::ProvenanceDigest {
        doc.compute_provenance_digest(self)
    }
}

pub(crate) fn as_any_mut<L: Layer>(l: &mut L) -> &mut dyn Any {
    l
}
