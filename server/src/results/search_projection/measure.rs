//! Measures the source view and the target view for the per-view quality
//! summaries of a search projection (#2416), when the request asks for it
//! (`ProjectSearchDocumentRequest.measure_quality`).
//!
//! The projection reads layer instances; it does not write to the
//! caller's document. So the measuring is done on a copy of the document
//! (a clone shares every layer), which gains `turbo:noise`,
//! `turbo:artifacts`, `turbo:text_quality` and `turbo:span_quality`
//! instances named [`ORIGINAL`] on the source view and [`REWRITTEN`] on
//! the target view. Each is written by its ordinary annotator, bound to
//! the view it measures, so it has the provenance, lineage and status of
//! any other instance and passes the same disclosure gate. Nothing is
//! relabelled and no span is projected from one view to another.
//!
//! What is measured, per view and kind:
//!
//! - A view whose text may not leave is not measured at all.
//! - A kind the document already holds on the view, made from that view
//!   alone, is reused in whatever state it is in (measured, skipped or
//!   failed) and not measured again. An instance on the view that was made
//!   with another view's layers (a projected copy) is not a measurement of
//!   this view's text, so the kind is measured beside it.
//! - Text and span quality read sentences and tokens. The view's own are
//!   used when it has them (complete, on the view, made from it alone):
//!   the first tokens in document order with the sentences they index,
//!   else the first sentences. Otherwise the view is split by the rule
//!   sentence detector (for the language of a complete `turbo:language`
//!   layer on the view or an ancestor view whose text and layer lineage
//!   may leave under the disclosure, else the request's `quality_language`,
//!   else `"en"`) and the UAX #29 word tokenizer. Placeholders and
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
use turbo_analysis_layers::{Language, Sentences, SpanQuality, Structure, TextQuality, Tokens};
use turbo_normalize::artifacts::ArtifactDetector;
use turbo_normalize::noise::NoiseScorer;
use turbo_normalize_layers::{Artifacts, Noise, Placeholders, TextQualityAnnotator};
use turbo_sentdetect::RuleSentenceDetector;
use turbo_tokenize::uax29::UntypedWordTokenizer;

use super::bad;
use super::gate::Gate;
use crate::api::Failure;
use crate::results::disclosure::Disclosure;

/// The instance name of every layer measured here on the source view.
pub const ORIGINAL: &str = "search:original";
/// The instance name of every layer measured here on a target view that
/// is not the source.
pub const REWRITTEN: &str = "search:rewritten";
/// The fallback rule sentence detector language when neither the document
/// nor the request names one.
pub const DEFAULT_QUALITY_LANGUAGE: &str = "en";
/// Maximum byte length of a caller-supplied language tag.
pub const MAX_QUALITY_LANGUAGE_BYTES: usize = 64;

/// Checks whether `tag` has the shape of a BCP 47 or ISO 639 language tag:
/// a 2-to-8-letter ASCII primary subtag followed by optional `-` or `_`
/// separated 1-to-8-character ASCII alphanumeric subtags.
pub(crate) fn is_valid_language_tag(tag: &str) -> bool {
    if tag.is_empty() || tag.len() > MAX_QUALITY_LANGUAGE_BYTES {
        return false;
    }
    let mut parts = tag.split(['-', '_']);
    let Some(primary) = parts.next() else { return false };
    (2..=8).contains(&primary.len())
        && primary.bytes().all(|b| b.is_ascii_alphabetic())
        && parts.all(|p| (1..=8).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn is_undetermined(tag: &str) -> bool {
    tag.split(['-', '_']).next().is_some_and(|primary| primary.eq_ignore_ascii_case("und"))
}

fn check_language_tag<'a>(what: &str, raw: &'a str) -> Result<Option<&'a str>, String> {
    if raw.is_empty() {
        return Ok(None);
    }
    if raw.len() > MAX_QUALITY_LANGUAGE_BYTES || raw.chars().any(char::is_control) {
        return Err(format!(
            "{what} ({} bytes) must be at most {MAX_QUALITY_LANGUAGE_BYTES} bytes without control characters",
            raw.len()
        ));
    }
    let tag = raw.trim();
    if tag != raw || !is_valid_language_tag(tag) {
        return Err(format!("{what} ({} bytes) is not a valid BCP 47 or ISO 639 language tag", raw.len()));
    }
    Ok(Some(tag))
}

/// Validates a caller-supplied `quality_language` field: empty means unset
/// (`Ok(None)`), while malformed or control-character strings are refused.
pub(crate) fn check_quality_language(raw: &str) -> Result<Option<&str>, String> {
    check_language_tag("quality_language", raw)
}

/// One view of a document, and how to tell what was made from it alone.
struct Site<'a> {
    doc: &'a Document,
    /// Enforces the answer's PII disclosure when consulting `turbo:language`
    /// and supplies the lineage walk for `holds` and `own`.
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

    /// Resolves the language for the fallback rule sentence detector on
    /// `self.view`: a complete `turbo:language` layer on `self.view` or on
    /// an ancestor view whose text and layer lineage may leave under the
    /// disclosure (preferring the default instance on each view), treating
    /// empty and undetermined (`und`) codes as absent and refusing malformed
    /// tags; then `fallback`, then `"en"`.
    fn language<'b>(&'b self, fallback: Option<&'b str>) -> Result<&'b str, Failure> {
        let best_of = |k: KeyId| -> Result<Option<&'b str>, Failure> {
            if !matches!(self.doc.status(k), Some(Status::Complete)) {
                return Ok(None);
            }
            let Some((code, _)) = self.doc.get_key(&Key::<Language>::named(k.name)).and_then(Language::best) else {
                return Ok(None);
            };
            let what = if k.name.is_empty() {
                Cow::Borrowed(Language::ID)
            } else {
                Cow::Owned(format!("{} instance {:?}", Language::ID, k.name))
            };
            match check_language_tag(&what, code).map_err(bad)? {
                Some(tag) if !is_undetermined(tag) => Ok(Some(tag)),
                _ => Ok(None),
            }
        };
        let mut cur = Some(self.view);
        while let Some(v) = cur {
            if self.gate.view_text(self.doc, v) {
                let def = Key::<Language>::DEFAULT.id();
                if self.doc.present(def) {
                    let m = self.gate.measured(self.doc, def);
                    if m.view == v
                        && m.given
                        && let Some(code) = best_of(def)?
                    {
                        return Ok(code);
                    }
                }
                for k in self.doc.layers().filter(|k| k.ty == TypeId::of::<Language>() && !k.name.is_empty()) {
                    let m = self.gate.measured(self.doc, k);
                    if m.view == v
                        && m.given
                        && let Some(code) = best_of(k)?
                    {
                        return Ok(code);
                    }
                }
            }
            cur = view_of(self.doc, v).and_then(View::parent);
        }
        Ok(fallback.unwrap_or(DEFAULT_QUALITY_LANGUAGE))
    }
}

fn view_of(doc: &Document, view: ViewId) -> Option<&View> {
    doc.layers()
        .filter(|k| k.ty == TypeId::of::<View>())
        .find_map(|k| doc.get_key(&Key::<View>::named(k.name)).filter(|v| v.id() == view))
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
pub(super) fn measured<'a>(
    doc: &'a Document,
    target: ViewId,
    disclosure: &Disclosure,
    fallback_language: Option<&str>,
) -> Result<Cow<'a, Document>, Failure> {
    let mut out = Cow::Borrowed(doc);
    if doc.layers().any(|k| k.name == ORIGINAL || k.name == REWRITTEN) {
        return Ok(out);
    }
    let gate = Gate::new(doc, disclosure);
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
        let (need_text, need_span) = (!site.holds::<TextQuality>(), !site.holds::<SpanQuality>());
        if need_text || need_span {
            let held = site.own::<Tokens>();
            let paired = held.and_then(|tokens| site.sentences_of(tokens));
            let sentences = match paired.or_else(|| site.own::<Sentences>()) {
                Some(s) => s,
                None => {
                    let lang = site.language(fallback_language)?;
                    let _ =
                        Bound::new(RuleSentenceDetector::new(lang)).read(0, text).write(0, name).run_one(out.to_mut());
                    name
                }
            };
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
            if !need_text {
                out.to_mut().remove(Key::<TextQuality>::named(name).id());
            }
            if !need_span {
                out.to_mut().remove(Key::<SpanQuality>::named(name).id());
            }
        }
    }
    Ok(out)
}
