//! Which model's subwords each step of a progressive call reads. Subwords
//! are one model's pieces, so a step reads those of the model it runs on.
//! The call's own, or the ones of the graph it starts from, are the
//! default `turbo:subwords`. Where that is another model's, `turbo:sat`
//! splits the text itself, and the sparse terms, the vectors and the
//! chunker read an instance of their own.

use std::sync::Arc;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Annotator, Document, Error, Execution, Key, ModelRef, Refs};
use turbo_analysis_layers::Subwords;
use turbo_sat::SatAnnotator;

use super::bundles::Bundles;
use super::embed::{EmbedContext, add_subwords, is_chunker_step};
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};

/// `AnalyzePipelineRequest.initial_graph`, the field a refusal of its
/// subwords names.
const INITIAL_GRAPH_FIELD: u32 = 8;

/// The sparse model's instance of the subwords.
const SPARSE: &str = "sparse";

/// The instance of the model of the vectors and the chunk budget.
const VECTORS: &str = "vectors";

/// The instances of `Subwords` a call's steps read, and the ones the call
/// writes beside the default.
#[derive(Default)]
pub(super) struct SubwordInstances {
    /// What the vectors and the chunker read.
    pub(super) text: &'static str,
    /// What the sparse terms read.
    pub(super) sparse: &'static str,
    /// The instances no step is added for yet.
    unwritten: Vec<(&'static str, EmbedContext)>,
}

impl SubwordInstances {
    /// The instances `steps` read over `doc`. One that `doc` holds is
    /// given to `builder`.
    pub(super) fn resolve(
        mut builder: Builder,
        doc: &Document,
        steps: &[&str],
        bundles: &Bundles,
    ) -> Result<(Builder, SubwordInstances), Failure> {
        let mut out = SubwordInstances::default();
        let any = |is: fn(&str) -> bool| steps.iter().copied().any(is);
        let default = match &bundles.text {
            Some(cx) if any(super::is_subwords_step) => Some(model_of(cx)?),
            _ => doc.get::<Subwords>().map(|s| s.model.clone()),
        };
        let Some(default) = default else { return Ok((builder, out)) };
        let mut sparse_model = None;
        if let Some(cx) = bundles.sparse.as_ref().filter(|_| any(super::step_needs_sparse)) {
            let model = model_of(cx)?;
            if model != default {
                builder = out.own(builder, doc, SPARSE, cx, &model)?;
                out.sparse = SPARSE;
                sparse_model = Some(model);
            }
        }
        let reads = any(super::step_needs_vectors) || any(is_chunker_step);
        if let Some(cx) = bundles.text.as_ref().filter(|_| reads) {
            let model = model_of(cx)?;
            if sparse_model.as_ref() == Some(&model) {
                out.text = SPARSE;
            } else if model != default {
                builder = out.own(builder, doc, VECTORS, cx, &model)?;
                out.text = VECTORS;
            }
        }
        Ok((builder, out))
    }

    /// Takes the instance `name` for the subwords of `cx`'s `model`: as
    /// `doc` holds it, or to be written.
    fn own(
        &mut self,
        builder: Builder,
        doc: &Document,
        name: &'static str,
        cx: &EmbedContext,
        model: &ModelRef,
    ) -> Result<Builder, Failure> {
        let key = Key::<Subwords>::named(name);
        match doc.get_key(&key) {
            Some(held) if held.model == *model => Ok(builder.given(key)),
            Some(held) => Err(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                INITIAL_GRAPH_FIELD,
                format!(
                    "initial_graph has the subwords of {} as its {name:?} instance, which the steps need for {}",
                    held.model.id, model.id
                ),
            )),
            None => {
                self.unwritten.push((name, cx.clone()));
                Ok(builder)
            }
        }
    }

    /// Adds the steps that write the call's own instances, over
    /// `norm_view` when the call normalizes its text.
    pub(super) fn write(&mut self, mut builder: Builder, norm_view: Option<&'static str>) -> Result<Builder, Failure> {
        for (name, cx) in self.unwritten.drain(..) {
            builder = add_subwords(builder, cx.subword_annotator()?, norm_view, name);
        }
        Ok(builder)
    }
}

/// The model whose pieces `cx` splits text into.
fn model_of(cx: &EmbedContext) -> Result<ModelRef, Failure> {
    Ok(cx.subword_annotator()?.model().expect("a subword annotator has a model"))
}

/// `turbo:sat` reading the subwords when they are its own model's, and
/// splitting the text itself when they are not.
pub(super) struct SatStep(pub(super) Arc<SatAnnotator>);

impl Annotator for SatStep {
    const ID: &'static str = SatAnnotator::ID;
    const VERSION: &'static str = SatAnnotator::VERSION;
    type Reads = <SatAnnotator as Annotator>::Reads;
    type Writes = <SatAnnotator as Annotator>::Writes;

    fn annotate(&self, input: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        self.annotate_batch(vec![input]).remove(0)
    }

    fn annotate_batch<'d>(&self, inputs: Vec<Refs<'d, Self>>) -> Vec<Result<Self::Writes, Error>> {
        let model = self.0.model();
        let own = |s: &&Subwords| Some(&s.model) == model.as_ref();
        self.0.annotate_batch(inputs.into_iter().map(|(view, subwords)| (view, subwords.filter(own))).collect())
    }

    fn model(&self) -> Option<ModelRef> {
        self.0.model()
    }

    fn execution(&self) -> Option<Execution> {
        self.0.execution()
    }

    fn config_hash(&self) -> u64 {
        self.0.config_hash()
    }
}
