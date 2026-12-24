//! Which layers a search projection may read (#1932, #2345). When the
//! document holds PII and only a rewrite view's text may leave, a term,
//! an entity name or a value column made from another view carries that
//! view's words, so the projection reads a layer only when its whole
//! lineage may leave ([`disclosure::withheld_layers`]). A figure that is
//! not text is held to the same rule: a sentence or chunk row, a token
//! count, a cut reason, a boilerplate mark and a noise, artifact or text
//! quality figure each describe the text they were measured on, and tell
//! two values apart that the rewrite made alike.
//!
//! The same lineage labels a quality measurement (#2416): the view it
//! sits on and every view it was made from ([`Gate::measured`]), so a
//! figure of the source is never handed out as a figure of the rewrite,
//! whichever view the answer is on.

use std::any::TypeId;
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};

use turbo_analysis::{Document, Key, KeyId, Layer, View, ViewId};
use turbo_analysis_layers::{
    Aspects, Boilerplate, Categories, Chunks, Concepts, Containment, Dependencies, DocumentDate, Entities, Lemmas,
    Modality, Money, MorphFeatures, Pii, PosTags, Quantities, Sentences, SpanQuality, Stems, Temporals, TextQuality,
    Times, TokenGraph, Tokens, WordDependencies, WordLemmas, WordPosTags, Words,
};
use turbo_entity_linker::LinkedEntities;
use turbo_geo::Locations;
use turbo_group::Sketches;
use turbo_normalize_layers::{Artifacts, Noise};

use crate::results::disclosure::{self, Disclosure};

/// The layers held back from one projection.
pub(crate) struct Gate {
    /// `None` when all may leave.
    withheld: Option<HashSet<KeyId>>,
    disclosure: Disclosure,
    /// The view each text-anchored layer sits on, made when first asked.
    own: OnceCell<HashMap<KeyId, ViewId>>,
}

/// Where one layer instance was measured and whether it may leave.
pub(crate) struct Measured {
    /// The view its spans are in; for an instance with no data (skipped
    /// or failed), the view its step read, else the first of `lineage`.
    pub(crate) view: ViewId,
    /// Every view its data was made from, ascending
    /// ([`disclosure::root_views`]).
    pub(crate) lineage: Vec<ViewId>,
    /// Whether its data may leave: the gate keeps it and the text of
    /// every view in `lineage` may leave.
    pub(crate) given: bool,
}

/// Records the view each text-anchored instance of `L` sits on.
fn own<L: Layer>(doc: &Document, out: &mut HashMap<KeyId, ViewId>) {
    for k in doc.layers().filter(|k| k.ty == TypeId::of::<L>()) {
        if let Some(ts) = doc.get_key(&Key::<L>::named(k.name)).and_then(Layer::text_spans) {
            out.insert(k, ts.view);
        }
    }
}

/// The view every text-anchored layer a search projection reads sits on.
fn own_views(doc: &Document) -> HashMap<KeyId, ViewId> {
    let mut views = HashMap::new();
    own::<Tokens>(doc, &mut views);
    own::<Words>(doc, &mut views);
    own::<Sentences>(doc, &mut views);
    own::<Chunks>(doc, &mut views);
    own::<TokenGraph>(doc, &mut views);
    own::<PosTags>(doc, &mut views);
    own::<WordPosTags>(doc, &mut views);
    own::<MorphFeatures<Tokens>>(doc, &mut views);
    own::<MorphFeatures<Words>>(doc, &mut views);
    own::<Stems>(doc, &mut views);
    own::<Lemmas>(doc, &mut views);
    own::<WordLemmas>(doc, &mut views);
    own::<Entities>(doc, &mut views);
    own::<Concepts>(doc, &mut views);
    own::<LinkedEntities>(doc, &mut views);
    own::<Dependencies>(doc, &mut views);
    own::<WordDependencies>(doc, &mut views);
    own::<Modality>(doc, &mut views);
    own::<Money>(doc, &mut views);
    own::<Quantities>(doc, &mut views);
    own::<DocumentDate>(doc, &mut views);
    own::<Temporals>(doc, &mut views);
    own::<Times>(doc, &mut views);
    own::<Locations>(doc, &mut views);
    own::<Containment>(doc, &mut views);
    own::<Aspects>(doc, &mut views);
    own::<Pii>(doc, &mut views);
    own::<Categories<View>>(doc, &mut views);
    own::<Categories<Chunks>>(doc, &mut views);
    own::<Categories<Sentences>>(doc, &mut views);
    own::<Boilerplate<Sentences>>(doc, &mut views);
    own::<Boilerplate<Chunks>>(doc, &mut views);
    own::<Sketches<View>>(doc, &mut views);
    own::<Sketches<Chunks>>(doc, &mut views);
    own::<Noise>(doc, &mut views);
    own::<Artifacts>(doc, &mut views);
    own::<TextQuality>(doc, &mut views);
    own::<SpanQuality>(doc, &mut views);
    views
}

impl Gate {
    pub(crate) fn new(doc: &Document, disclosure: &Disclosure) -> Gate {
        let own = OnceCell::new();
        let withheld = (!disclosure.graph(doc))
            .then(|| disclosure::withheld_layers(doc, disclosure, own.get_or_init(|| own_views(doc))));
        Gate { withheld, disclosure: *disclosure, own }
    }

    /// Whether the data of `key` may leave.
    pub(crate) fn keeps(&self, key: KeyId) -> bool {
        self.withheld.as_ref().is_none_or(|w| !w.contains(&key))
    }

    /// Whether the source text, and so every digest that chains its
    /// digest, may leave.
    pub(crate) fn source_shown(&self) -> bool {
        self.withheld.is_none()
    }

    /// Whether the text of `view` may leave.
    pub(crate) fn view_text(&self, doc: &Document, view: ViewId) -> bool {
        self.disclosure.view_text(doc, view)
    }

    /// Where the layer instance `key` of `doc` was measured, what it was
    /// made from, and whether it may leave. The view is the instance's
    /// own, never the answer's target, so no choice of target view moves
    /// a measurement from one text to another (#2416).
    pub(crate) fn measured(&self, doc: &Document, key: KeyId) -> Measured {
        let own = self.own.get_or_init(|| own_views(doc));
        let lineage = disclosure::root_views(doc, &|k| own.get(&k).copied(), key);
        let read_view = || {
            let reads = &doc.provenance(key)?.reads;
            reads.iter().find(|r| r.ty == TypeId::of::<View>()).and_then(|r| doc.get_key(&Key::<View>::named(r.name)))
        };
        let view = own
            .get(&key)
            .copied()
            .or_else(|| read_view().map(View::id))
            .or_else(|| lineage.first().copied())
            .unwrap_or(ViewId::SOURCE);
        let given = self.keeps(key) && lineage.iter().all(|v| self.view_text(doc, *v));
        Measured { view, lineage: lineage.into_iter().collect(), given }
    }
}
