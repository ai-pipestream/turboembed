//! Measures the source view and the target view for the per-view quality
//! summaries of a search projection (#2416), when the request asks for it
//! (`ProjectSearchDocumentRequest.measure_quality`).
//!
//! The projection reads layer instances; it does not write to the
//! caller's document. So the measuring is done on a copy of the document
//! (a clone shares every layer), which gains `turbo:noise`,
//! `turbo:artifacts` and `turbo:text_quality` instances named
//! [`ORIGINAL`] on the source view and [`REWRITTEN`] on the target view.
//! Each is written by its ordinary annotator, bound to the view it
//! measures, so it has the provenance, lineage and status of any other
//! instance and passes the same disclosure gate. Nothing is relabelled and
//! no span is projected from one view to another.
//!
//! What is measured, per view and kind:
//!
//! - A view whose text may not leave is not measured at all.
//! - A kind the document already holds on the view, made from that view
//!   alone, is reused in whatever state it is in (measured, skipped or
//!   failed) and not measured again. An instance on the view that was made
//!   with another view's layers (a projected copy) is not a measurement of
//!   this view's text, so the kind is measured beside it.
//! - Text quality reads sentences and tokens. The view's own are used
//!   when it has them (complete, on the view, made from it alone): the
//!   first tokens in document order with the sentences they index, else
//!   the first sentences. Otherwise the view is split by the rule
//!   sentence detector and the UAX #29 word tokenizer, the steps
//!   `turbo:sentences` and `turbo:tokens` run by default. Placeholders and
//!   structure are read under the same rule and never made here.
//!
//! The cost is one pass over the view's text for each step that runs, on
//! the calling thread: at most a noise scan, an artifact scan, a sentence
//! split, a tokenization and a quality scan per view. A document its
//! pipeline measured on both views runs none of them.
//!
//! The two names are reserved. A document that already holds an instance
//! of any layer under either is projected as it is, unmeasured.

use std::any::TypeId;
use std::borrow::Cow;

use turbo_analysis::{Bound, Document, Key, KeyId, Layer, Status, Step, View, ViewId};
use turbo_analysis_layers::{Sentences, Structure, TextQuality, Tokens};
use turbo_normalize::artifacts::ArtifactDetector;
use turbo_normalize::noise::NoiseScorer;
use turbo_normalize_layers::{Artifacts, Noise, Placeholders, TextQualityAnnotator};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

use super::gate::Gate;
use crate::results::disclosure::Disclosure;

/// The instance name of every layer measured here on the source view.
pub const ORIGINAL: &str = "search:original";
/// The instance name of every layer measured here on a target view that
/// is not the source.
pub const REWRITTEN: &str = "search:rewritten";

/// One view of a document, and how to tell what was made from it alone.
struct Site<'a> {
    doc: &'a Document,
    /// Under full disclosure: only its lineage walk is used.
    gate: &'a Gate,
    view: ViewId,
}

impl Site<'_> {
    /// Whether the document holds an instance of `L` measured on this
    /// view from this view alone, in any state.
    fn holds<L: Layer>(&self) -> bool {
        self.doc.layers().filter(|k| k.ty == TypeId::of::<L>()).any(|k| {
            let m = self.gate.measured(self.doc, k);
            m.view == self.view && m.lineage == [self.view]
        })
    }

    /// The first complete instance of `L` whose spans are in this view
    /// and which was made from this view alone.
    fn own<L: Layer>(&self) -> Option<&'static str> {
        let on_view = |k: &KeyId| {
            let layer = self.doc.get_key(&Key::<L>::named(k.name));
            layer.and_then(Layer::text_spans).is_some_and(|ts| ts.view == self.view)
        };
        self.doc
            .layers()
            .filter(|k| k.ty == TypeId::of::<L>() && matches!(self.doc.status(*k), Some(Status::Complete)))
            .filter(on_view)
            .find(|k| self.gate.measured(self.doc, *k).lineage == [self.view])
            .map(|k| k.name)
    }

    /// The sentences the tokens `tokens` index, when they index any: the
    /// two are read as the pair they were made as.
    fn sentences_of(&self, tokens: &'static str) -> Option<&'static str> {
        let made_on = self.doc.made_on(Key::<Tokens>::named(tokens).id());
        made_on.iter().find(|k| k.ty == TypeId::of::<Sentences>()).map(|k| k.name)
    }
}

/// The instance name of the view `view` of `doc`.
fn view_name(doc: &Document, view: ViewId) -> Option<&'static str> {
    doc.layers()
        .filter(|k| k.ty == TypeId::of::<View>())
        .find(|k| doc.get_key(&Key::<View>::named(k.name)).is_some_and(|v| v.id() == view))
        .map(|k| k.name)
}

/// `doc`, or a copy of it that also holds a noise, an artifact and a text
/// quality measurement of the source view and of `target`, each where
/// `doc` holds none made from that view alone and `disclosure` lets the
/// view's text leave. A step that fails leaves its instance failed on
/// the copy, with its error, like a failed pipeline step.
pub(super) fn measured<'a>(doc: &'a Document, target: ViewId, disclosure: &Disclosure) -> Cow<'a, Document> {
    let mut out = Cow::Borrowed(doc);
    if doc.layers().any(|k| k.name == ORIGINAL || k.name == REWRITTEN) {
        return out;
    }
    let gate = Gate::new(doc, &Disclosure::FULL);
    let views = [Some(ViewId::SOURCE), Some(target).filter(|t| *t != ViewId::SOURCE)];
    for view in views.into_iter().flatten().filter(|v| disclosure.view_text(doc, *v)) {
        let Some(text) = view_name(doc, view) else { continue };
        let site = Site { doc, gate: &gate, view };
        let name = if view == ViewId::SOURCE { ORIGINAL } else { REWRITTEN };
        // A step's result is its instance's status on the copy; the
        // answer reads it there.
        if !site.holds::<Noise>() {
            let placeholders = site.own::<Placeholders>().unwrap_or(name);
            let step = Bound::new(NoiseScorer::new()).read(0, text).read(1, placeholders).write(0, name);
            let _ = step.run_one(out.to_mut());
        }
        if !site.holds::<Artifacts>() {
            let _ = Bound::new(ArtifactDetector::default()).read(0, text).write(0, name).run_one(out.to_mut());
        }
        if !site.holds::<TextQuality>() {
            let held = site.own::<Tokens>();
            let paired = held.and_then(|tokens| site.sentences_of(tokens));
            let sentences = paired.or_else(|| site.own::<Sentences>()).unwrap_or_else(|| {
                let _ = Bound::new(RuleSentenceDetector::new("en")).read(0, text).write(0, name).run_one(out.to_mut());
                name
            });
            let tokens = held.unwrap_or_else(|| {
                let step = Bound::new(UntypedWordTokenizer::default()).read(0, text).read(1, sentences).write(0, name);
                let _ = step.run_one(out.to_mut());
                name
            });
            let structure = site.own::<Structure>().unwrap_or(name);
            let step = Bound::new(TextQualityAnnotator)
                .read(0, text)
                .read(1, tokens)
                .read(2, sentences)
                .read(3, structure)
                .write(0, name)
                .write(1, name);
            let _ = step.run_one(out.to_mut());
        }
    }
    out
}
