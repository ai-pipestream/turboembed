//! The head steps as annotators, each decoding its layer from the
//! request's [`HeadGroup`] read: [`GroupStep`] for the layers a tagger
//! crate head writes from shared features (part of speech, morphology,
//! BIO entities, dependencies, lemmas, syntactic words), [`XposStep`]
//! for a second tag head's part-of-speech layer, and [`SentenceStep`],
//! [`SpanStep`], [`RelationStep`] and [`CorefStep`] through the tagger
//! crate's own decoders. Each layer is the one that
//! crate's annotator writes from the same features; only the step id and,
//! where docs/grpc-analysis.md says so, the output instance differ.

use std::marker::PhantomData;
use std::sync::Arc;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Annotator, Bound, Edges, Error, Execution, Fnv1a, Groups, Layer as _, ModelRef, Refs, View};
use turbo_analysis_embed::RunFailure;
use turbo_analysis_layers::{
    Dependencies, Entities, Lemmas, MorphFeatures, PosTags, Sentences, Subwords, Tokens, WordDependencies, WordLemmas,
    WordPosTags, Words, XPOS_INSTANCE,
};
use turbo_relation::Relations;
use turbo_tagger::multi::{Head, HeadLayer, READS_MARKS, marked_words};
use turbo_tagger::segment::decode_sentences;

use super::group::GroupHead;
use super::{COREF_INSTANCE, HeadGroup, HeadStep, Plan};

/// A layer a shared head step writes.
pub trait GroupLayer: HeadLayer {
    const STEP: HeadStep;
}

macro_rules! group_layer {
    ($($L:ty => $S:ident),+ $(,)?) => {
        $(impl GroupLayer for $L {
            const STEP: HeadStep = HeadStep::$S;
        })+
    };
}

group_layer!(
    PosTags => Pos,
    MorphFeatures<Tokens> => Morphology,
    Entities => Entities,
    Dependencies<Tokens> => Dependencies,
    Lemmas => Lemmas,
    Words => Words,
    WordPosTags => Pos,
    MorphFeatures<Words> => Morphology,
    WordDependencies => Dependencies,
    WordLemmas => Lemmas,
);

/// The step `id`'s error for a failure of its read or its decode:
/// refused for now when the encoder's ask for a session was, else the
/// step's own failure.
fn failed(id: &'static str) -> impl Fn(RunFailure) -> Error {
    move |failure| failure.into_error(id)
}

/// A step's configuration: its head, the encoder width, and the group's
/// read plan, since a head reads other features over the whole view than
/// a sentence at a time and a cached layer of one is not the other's.
fn config(group: &HeadGroup, step: HeadStep) -> u64 {
    let name = group.head(step).map_or(String::new(), |h| h.spec_name());
    Fnv1a::new().str(&name).u64(group.width as u64).u64(u64::from(group.reads_whole_view())).finish()
}

impl GroupHead {
    fn spec_name(&self) -> String {
        match self {
            GroupHead::Layer(h) => h.spec().name.clone(),
            GroupHead::Span(h) => h.head().spec().name.clone(),
            GroupHead::Relation(h) => h.head().spec().name.clone(),
            GroupHead::Coref(h) => h.head().spec().name.clone(),
        }
    }
}

/// The configuration of a step over the tokens: [`config`], and for a head
/// that reads the punctuation beside them, that it does.
fn token_config(group: &HeadGroup, step: HeadStep) -> u64 {
    let config = config(group, step);
    if step.reads_marks() { Fnv1a::new().u64(config).str(READS_MARKS).finish() } else { config }
}

/// The token-anchored layer `L` of the head of `step`, from the group's
/// read of the tokens, or where the head reads the punctuation beside them
/// (`HeadStep::reads_marks`) from the read that has it.
fn on_tokens<L: HeadLayer>(
    group: &HeadGroup,
    step: HeadStep,
    (view, tokens, subwords, sentences): (&View, &Tokens, Option<&Subwords>, Option<&Sentences>),
) -> Result<L, RunFailure> {
    let head = layer_head(group, step)?;
    if step.reads_marks()
        && let Some(words) = marked_words(view, tokens)?
    {
        return Ok(L::write(head, &group.marked_input(view, tokens, &words, sentences, subwords)?)?);
    }
    Ok(L::write(head, &group.input(view, tokens, sentences, subwords)?)?)
}

macro_rules! provenance {
    ($step:expr $(, $least:ident)?) => {
        fn model(&self) -> Option<ModelRef> {
            Some(self.group.model.clone())
        }

        fn execution(&self) -> Option<Execution> {
            Some(self.group.execution.clone())
        }

        fn config_hash(&self) -> u64 {
            let config = token_config(&self.group, $step);
            $(
                if self.$least != 0.0 {
                    return Fnv1a::new().u64(config).f64(self.$least).finish();
                }
            )?
            config
        }
    };
}

/// A shared head step: layer `L` from its group's one encoder read, with
/// the punctuation the tokens leave out for a head trained on it
/// (`HeadGroup::marked_input`).
pub struct GroupStep<L: GroupLayer> {
    group: Arc<HeadGroup>,
    _layer: PhantomData<fn() -> L>,
}

impl<L: GroupLayer> GroupStep<L> {
    pub fn new(group: Arc<HeadGroup>) -> GroupStep<L> {
        GroupStep { group, _layer: PhantomData }
    }
}

fn layer_head(group: &HeadGroup, step: HeadStep) -> Result<&Head, String> {
    match group.head(step)? {
        GroupHead::Layer(h) => Ok(h),
        _ => Err(format!("{} is not a layer head", step.name())),
    }
}

impl<L: GroupLayer> Annotator for GroupStep<L> {
    const ID: &'static str = L::STEP.name();
    type Reads = (View, Tokens, Option<Subwords>, Option<Sentences>);
    type Writes = (L,);

    fn annotate(&self, refs: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        const { assert!(L::WITH_MARKS == L::STEP.reads_marks(), "the step and its layer read the same words") };
        on_tokens(&self.group, L::STEP, refs).map(|l| (l,)).map_err(failed(Self::ID))
    }

    provenance!(L::STEP);
}

/// A tagging head step over the syntactic words (#4476): the
/// word-anchored layer `L` from the group's read of `turbo:words`
/// (group/word_read.rs), under the step id of its token-anchored twin.
/// The request's split step writes the words, so this step runs after it.
pub struct WordStep<L: GroupLayer> {
    group: Arc<HeadGroup>,
    _layer: PhantomData<fn() -> L>,
}

impl<L: GroupLayer> WordStep<L> {
    pub fn new(group: Arc<HeadGroup>) -> WordStep<L> {
        WordStep { group, _layer: PhantomData }
    }
}

impl<L: GroupLayer> Annotator for WordStep<L> {
    const ID: &'static str = L::STEP.name();
    type Reads = (View, Tokens, Words, Option<Subwords>, Option<Sentences>);
    type Writes = (L,);

    fn annotate(&self, (view, tokens, words, subwords, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let run = || -> Result<L, RunFailure> {
            let head = layer_head(&self.group, L::STEP)?;
            Ok(L::write(head, &self.group.word_input(view, tokens, words, sentences, subwords)?)?)
        };
        run().map(|l| (l,)).map_err(failed(Self::ID))
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.group.model.clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.group.execution.clone())
    }

    /// The token step's configuration and that the words are read: a
    /// layer over the words is not the layer over the tokens.
    fn config_hash(&self) -> u64 {
        Fnv1a::new().u64(config(&self.group, L::STEP)).str(Words::ID).finish()
    }
}

/// The language-specific tag head's tags (#4477): the part-of-speech
/// layer of a second tag head of the bundle, decoded as the universal
/// one is from the same read. The step is bound to write the layer's
/// [`XPOS_INSTANCE`] instance (`add`), so the default instance stays
/// the universal head's and no reader of it sees these tags.
pub struct XposStep {
    pub group: Arc<HeadGroup>,
}

impl Annotator for XposStep {
    const ID: &'static str = HeadStep::Xpos.name();
    type Reads = (View, Tokens, Option<Subwords>, Option<Sentences>);
    type Writes = (PosTags,);

    fn annotate(&self, refs: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        on_tokens(&self.group, HeadStep::Xpos, refs).map(|l| (l,)).map_err(failed(Self::ID))
    }

    provenance!(HeadStep::Xpos);
}

/// [`XposStep`] over the syntactic words: under the request's split step
/// the language-specific tags are read from `turbo:words` and written as
/// the [`XPOS_INSTANCE`] instance of [`WordPosTags`], beside the universal
/// tags [`WordStep`] writes there, so the two tag columns describe the
/// same units.
pub struct WordXposStep {
    pub group: Arc<HeadGroup>,
}

impl Annotator for WordXposStep {
    const ID: &'static str = HeadStep::Xpos.name();
    type Reads = (View, Tokens, Words, Option<Subwords>, Option<Sentences>);
    type Writes = (WordPosTags,);

    fn annotate(&self, (view, tokens, words, subwords, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let run = || -> Result<WordPosTags, RunFailure> {
            let head = layer_head(&self.group, HeadStep::Xpos)?;
            Ok(WordPosTags::write(head, &self.group.word_input(view, tokens, words, sentences, subwords)?)?)
        };
        run().map(|l| (l,)).map_err(failed(Self::ID))
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.group.model.clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.group.execution.clone())
    }

    /// As [`WordStep`]: the token step's configuration and the words read.
    fn config_hash(&self) -> u64 {
        Fnv1a::new().u64(config(&self.group, HeadStep::Xpos)).str(Words::ID).finish()
    }
}

/// The learned sentence boundary head's sentences, from the group's
/// whole-view read.
pub struct SentenceStep(pub Arc<HeadGroup>);

impl Annotator for SentenceStep {
    const ID: &'static str = HeadStep::Sentences.name();
    type Reads = (View, Tokens, Option<Subwords>);
    type Writes = (Sentences,);

    fn annotate(&self, (view, tokens, subwords): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let run = || -> Result<Sentences, RunFailure> {
            let Head::Sentence { boundary } = layer_head(&self.0, HeadStep::Sentences)? else {
                return Err("the sentence step's head is not a sentence boundary head".into());
            };
            if boundary.spec().kind == turbo::manifest::HeadKind::SourceSentenceBoundaryV1 {
                self.0.source_sentences(view, tokens, subwords, |input| decode_sentences(boundary, input))
            } else {
                self.0.whole(view, tokens, subwords, |input| decode_sentences(boundary, input))
            }
        };
        run().map(|s| (s,)).map_err(failed(Self::ID))
    }

    fn model(&self) -> Option<ModelRef> {
        Some(self.0.model.clone())
    }

    fn execution(&self) -> Option<Execution> {
        Some(self.0.execution.clone())
    }

    fn config_hash(&self) -> u64 {
        config(&self.0, HeadStep::Sentences)
    }
}

/// The span classifier head's entities, a sentence at a time.
pub struct SpanStep {
    pub group: Arc<HeadGroup>,
}

impl Annotator for SpanStep {
    const ID: &'static str = HeadStep::Spans.name();
    type Reads = (View, Tokens, Option<Subwords>, Option<Sentences>);
    type Writes = (Entities,);

    fn annotate(&self, (view, tokens, subwords, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let run = || -> Result<Entities, RunFailure> {
            let GroupHead::Span(head) = self.group.head(HeadStep::Spans)? else { return Err("not a span head".into()) };
            let input = self.group.input(view, tokens, sentences, subwords)?;
            let f = self.group.features_for(HeadStep::Spans, &input)?;
            Ok(head.decode(view, tokens, &input.seqs, &f)?)
        };
        run().map(|e| (e,)).map_err(failed(Self::ID))
    }

    provenance!(HeadStep::Spans);
}

/// The relation classifier head's relations among the default entity
/// layer, a sentence at a time.
pub struct RelationStep {
    pub group: Arc<HeadGroup>,
    /// The least score an entity needs to be a mention.
    pub least: f64,
}

impl Annotator for RelationStep {
    const ID: &'static str = HeadStep::Relations.name();
    type Reads = (View, Tokens, Entities, Option<Subwords>, Option<Sentences>);
    type Writes = (Relations, Edges<Entities, Entities>);

    fn annotate(&self, (view, tokens, entities, subwords, sentences): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let run = || -> Result<Self::Writes, RunFailure> {
            let GroupHead::Relation(head) = self.group.head(HeadStep::Relations)? else {
                return Err("not a relation head".into());
            };
            let input = self.group.input(view, tokens, sentences, subwords)?;
            let f = self.group.features_for(HeadStep::Relations, &input)?;
            let made = head.relations_with(view, tokens, (entities, self.least), input.seqs.clone(), |places, _| {
                Ok(places.iter().map(|&p| f[p].clone()).collect())
            });
            Ok(made?)
        };
        run().map_err(failed(Self::ID))
    }

    provenance!(HeadStep::Relations, least);
}

/// The coreference head's chains and links over the default entity
/// layer, from the group's whole-view read.
pub struct CorefStep {
    pub group: Arc<HeadGroup>,
    /// The least score an entity needs to be scored as a mention.
    pub least: f64,
}

impl Annotator for CorefStep {
    const ID: &'static str = HeadStep::Coref.name();
    type Reads = (View, Tokens, Entities, Option<Subwords>);
    type Writes = (Groups<Entities>, Edges<Entities, Entities>);

    fn annotate(&self, (view, tokens, entities, subwords): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let run = || {
            let GroupHead::Coref(head) = self.group.head(HeadStep::Coref)? else {
                return Err("not a coreference head".into());
            };
            self.group.whole(view, tokens, subwords, |input| {
                let f = self.group.features_for(HeadStep::Coref, input)?;
                head.resolve_with(view, tokens, (entities, self.least), |_, _| Ok(f))
            })
        };
        run().map_err(failed(Self::ID))
    }

    provenance!(HeadStep::Coref, least);
}

/// `builder` with the step of `step` added over the plan's group.
pub(super) fn add(builder: Builder, step: HeadStep, plan: &Plan) -> Builder {
    let g = || Arc::clone(&plan.group);
    match step {
        HeadStep::Pos if plan.words => builder.add(WordStep::<WordPosTags>::new(g())),
        HeadStep::Morphology if plan.words => builder.add(WordStep::<MorphFeatures<Words>>::new(g())),
        HeadStep::Dependencies if plan.words => builder.add(WordStep::<WordDependencies>::new(g())),
        HeadStep::Lemmas if plan.words => builder.add(WordStep::<WordLemmas>::new(g())),
        HeadStep::Xpos if plan.words => builder.step(Bound::new(WordXposStep { group: g() }).write(0, XPOS_INSTANCE)),
        HeadStep::Pos => builder.add(GroupStep::<PosTags>::new(g())),
        HeadStep::Morphology => builder.add(GroupStep::<MorphFeatures<Tokens>>::new(g())),
        HeadStep::Entities => builder.step(Bound::new(GroupStep::<Entities>::new(g())).write(0, plan.entities)),
        HeadStep::Dependencies => builder.add(GroupStep::<Dependencies<Tokens>>::new(g())),
        HeadStep::Lemmas => builder.add(GroupStep::<Lemmas>::new(g())),
        HeadStep::Words => builder.add(GroupStep::<Words>::new(g())),
        HeadStep::Sentences => builder.add(SentenceStep(g())),
        HeadStep::Spans => builder.step(Bound::new(SpanStep { group: g() }).write(0, plan.spans)),
        HeadStep::Relations => builder.add(RelationStep { group: g(), least: plan.least_entity_score }),
        HeadStep::Coref => {
            builder.step(Bound::new(CorefStep { group: g(), least: plan.least_entity_score }).write(1, COREF_INSTANCE))
        }
        HeadStep::Xpos => builder.step(Bound::new(XposStep { group: g() }).write(0, XPOS_INSTANCE)),
    }
}
