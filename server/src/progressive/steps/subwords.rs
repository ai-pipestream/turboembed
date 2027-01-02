//! Which subwords the steps of a progressive call read. Subwords are one
//! model's pieces, so a step reads those of the model the call names. The
//! call's own, or the ones of the graph it starts from, are the default
//! `turbo:subwords`. Where the graph's are another model's, `turbo:sat`
//! splits the text itself, and the sparse terms, the vectors and the
//! chunker read an instance of their own.

use std::sync::Arc;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Annotator, Document, Error, Execution, Key, ModelRef, Refs};
use turbo_analysis_layers::Subwords;
use turbo_sat::SatAnnotator;

use super::embed::{EmbedContext, add_subwords, is_chunker_step};
use crate::api::{Failure, TURBO_E_INVALID_ARGUMENT};

/// `AnalyzePipelineRequest.initial_graph`, the field a refusal of its
/// subwords names.
const INITIAL_GRAPH_FIELD: u32 = 8;

/// The instance of a call with sparse terms.
const SPARSE: &str = "sparse";

/// The instance of a call with vectors or chunks and no sparse terms.
const VECTORS: &str = "vectors";

/// The instance of `Subwords` a call's steps read, and whether the call
/// writes it beside the default.
#[derive(Default)]
pub(super) struct SubwordInstance {
    /// What the sparse terms, the vectors and the chunker read.
    pub(super) name: &'static str,
    /// The bundle of an instance no step is added for yet.
    unwritten: Option<EmbedContext>,
}

impl SubwordInstance {
    /// The instance `steps` read over `doc`. One that `doc` holds is
    /// given to `builder`.
    pub(super) fn resolve(
        builder: Builder,
        doc: &Document,
        steps: &[&str],
        cx: Option<&EmbedContext>,
    ) -> Result<(Builder, SubwordInstance), Failure> {
        let mut out = SubwordInstance::default();
        let any = |is: fn(&str) -> bool| steps.iter().copied().any(is);
        let sparse = any(super::step_needs_sparse);
        let reads = sparse || any(super::step_needs_vectors) || any(is_chunker_step);
        let (Some(cx), Some(held), true) = (cx, doc.get::<Subwords>(), reads) else { return Ok((builder, out)) };
        let model = cx.subword_annotator()?.model().expect("a subword annotator has a model");
        if any(super::is_subwords_step) || held.model == model {
            return Ok((builder, out));
        }
        out.name = if sparse { SPARSE } else { VECTORS };
        let builder = out.own(builder, doc, cx, &model)?;
        Ok((builder, out))
    }

    /// Takes the instance for the subwords of `cx`'s `model`: as `doc`
    /// holds it, or to be written.
    fn own(
        &mut self,
        builder: Builder,
        doc: &Document,
        cx: &EmbedContext,
        model: &ModelRef,
    ) -> Result<Builder, Failure> {
        let key = Key::<Subwords>::named(self.name);
        match doc.get_key(&key) {
            Some(held) if held.model == *model => Ok(builder.given(key)),
            Some(held) => Err(Failure::new(
                TURBO_E_INVALID_ARGUMENT,
                INITIAL_GRAPH_FIELD,
                format!(
                    "initial_graph has the subwords of {} as its {:?} instance, which the steps need for {}",
                    held.model.id, self.name, model.id
                ),
            )),
            None => {
                self.unwritten = Some(cx.clone());
                Ok(builder)
            }
        }
    }

    /// Adds the step that writes the call's own instance, over
    /// `norm_view` when the call normalizes its text.
    pub(super) fn write(&mut self, builder: Builder, norm_view: Option<&'static str>) -> Result<Builder, Failure> {
        match self.unwritten.take() {
            Some(cx) => Ok(add_subwords(builder, cx.subword_annotator()?, norm_view, self.name)),
            None => Ok(builder),
        }
    }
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
