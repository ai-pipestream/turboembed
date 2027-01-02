//! Progressive pipeline steps for phrase chunking (`turbo:phrase-chunks`) and
//! ontology concept linking (`turbo:concepts` / `turbo-entity-linker:concepts`).

use std::any::Any;
use std::sync::{Arc, OnceLock};

use turbo_analysis::analyzer::Builder;
use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Document, Error, Execution, Key, KeyId, ModelRef, Provenance, View, ViewId};
use turbo_analysis_layers::{
    Concepts, Dependencies, Entities, Language, PhraseChunks, Phrases, PosTags, Sentences, Tokens, Vectors,
    WordDependencies, WordPosTags, Words,
};
use turbo_entity_linker::{ConceptInputSelection, ConceptTagger, ConceptTaggerConfig, LinkerConfig};
use turbo_keywords::Keywords;
use turbo_phrase_chunker::{DependencyChunker, PatternChunker};

use super::super::cache::CallScope;
use super::super::normalize::check_required_inputs;
use super::EmbedContext;
use super::bundles::Bundles;
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::concept_schemes::RegisteredConceptScheme;
use crate::proto::result::ConceptLinkingOptions;
use crate::state::State;

/// Protobuf field number of `AnalyzePipelineRequest.concepts`.
pub(crate) const CONCEPTS_FIELD: u32 = 22;

fn bad_concepts(message: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, CONCEPTS_FIELD, message)
}

pub(super) fn is_concepts_step(name: &str) -> bool {
    matches!(name, "turbo:concepts" | "turbo-entity-linker:concepts")
}

pub(super) fn is_phrase_chunks_step(name: &str) -> bool {
    matches!(
        name,
        "turbo:phrase-chunks"
            | "turbo-phrase-chunker:pattern"
            | "turbo-phrase-chunker:penn"
            | "turbo-phrase-chunker:ud"
            | "turbo-phrase-chunker:dependencies"
    )
}

fn combined_phrase_chunker() -> PatternChunker {
    static CHUNKER: OnceLock<PatternChunker> = OnceLock::new();
    CHUNKER
        .get_or_init(|| {
            PatternChunker::from_patterns([
                ("NP", "<DET|PDT|DT|PRP$|WDT|WP$>?<NUM|CD>*<ADV|ADJ|RB.*|JJ.*>*<NOUN|PROPN|PRON|NN.*|PRP|WP>+"),
                ("VP", "<AUX|MD>*<ADV|RB.*>*<VERB|VB.*>+<PART|RP>?"),
                ("PP", "<ADP|IN|TO>"),
            ])
            .expect("valid built-in UD and Penn phrase chunk patterns")
        })
        .clone()
}

pub(super) fn add_phrase_chunks_step(builder: Builder, name: &str) -> (Builder, bool) {
    let builder = match name {
        "turbo:phrase-chunks" | "turbo-phrase-chunker:pattern" => builder.add(combined_phrase_chunker()),
        "turbo-phrase-chunker:penn" => builder.add(PatternChunker::penn_default()),
        "turbo-phrase-chunker:ud" => builder.add(PatternChunker::ud_default()),
        "turbo-phrase-chunker:dependencies" => builder.add(DependencyChunker::default()),
        _ => return (builder, false),
    };
    (builder, true)
}

pub(super) struct ResolvedConceptsPlan {
    schemes: Vec<Arc<RegisteredConceptScheme>>,
    config: ConceptTaggerConfig,
}

pub(super) fn resolve_plan(
    state: Option<&State>,
    step_names: &[&str],
    options: Option<&ConceptLinkingOptions>,
) -> Result<Option<ResolvedConceptsPlan>, Failure> {
    let wants = step_names.iter().copied().any(is_concepts_step);
    if !wants {
        if options.is_some() {
            return Err(bad_concepts("concepts is set but the steps do not include turbo:concepts"));
        }
        return Ok(None);
    }
    let Some(opts) = options else {
        return Err(bad_concepts("turbo:concepts requires concepts options naming scheme_ids and inputs"));
    };
    if opts.scheme_ids.is_empty() {
        return Err(bad_concepts("concepts.scheme_ids must name at least one loaded concept scheme"));
    }
    let inputs =
        ConceptInputSelection { entities: opts.entities, keywords: opts.keywords, noun_chunks: opts.noun_chunks };
    if inputs.is_empty() {
        return Err(bad_concepts(
            "concepts must enable at least one input source (entities, keywords, or noun_chunks)",
        ));
    }
    let mut linker = LinkerConfig::default();
    if let Some(min_score) = opts.min_score {
        if !min_score.is_finite() || !(0.0..=1.0).contains(&min_score) {
            return Err(bad_concepts(format!("concepts.min_score {min_score} must be finite and in [0.0, 1.0]")));
        }
        linker.nil_threshold = f64::from(min_score);
    }
    if let Some(fuzzy) = opts.fuzzy_threshold {
        if !fuzzy.is_finite() || !(0.0..=1.0).contains(&fuzzy) {
            return Err(bad_concepts(format!("concepts.fuzzy_threshold {fuzzy} must be finite and in [0.0, 1.0]")));
        }
        linker.fuzzy_threshold = f64::from(fuzzy);
    }
    let config =
        ConceptTaggerConfig { linker, inputs, languages: opts.languages.clone(), ..ConceptTaggerConfig::default() };
    config.validate().map_err(bad_concepts)?;

    let Some(st) = state else {
        let first = opts.scheme_ids[0].trim();
        return Err(Failure::new(
            TURBO_E_BUNDLE_NOT_FOUND,
            CONCEPTS_FIELD,
            format!("concept scheme {first:?} is not loaded"),
        ));
    };
    let mut schemes = Vec::with_capacity(opts.scheme_ids.len());
    for id in &opts.scheme_ids {
        schemes.push(st.concept_schemes.resolve(id, CONCEPTS_FIELD)?);
    }
    Ok(Some(ResolvedConceptsPlan { schemes, config }))
}

pub(super) fn add_concepts_step(
    builder: Builder,
    initial_doc: &Document,
    step_names: &[&str],
    plan: &ResolvedConceptsPlan,
    bundles: &Bundles,
    norm_view: Option<&'static str>,
    scope: CallScope,
) -> Builder {
    let mut reads = vec![Key::<View>::DEFAULT.id()];
    let mut req_flags = vec![true];
    let mut push_read = |key: KeyId, is_req: bool| {
        if let Some(pos) = reads.iter().position(|&k| k == key) {
            if is_req {
                req_flags[pos] = true;
            }
        } else {
            reads.push(key);
            req_flags.push(is_req);
        }
    };

    let inputs = plan.config.inputs;
    if inputs.entities {
        push_read(Key::<Entities>::DEFAULT.id(), true);
        push_read(Key::<Vectors<Entities>>::DEFAULT.id(), false);
    }
    if inputs.keywords {
        push_read(Key::<Keywords>::DEFAULT.id(), true);
    }
    if inputs.noun_chunks {
        let runs_head = |target: super::heads::HeadStep| {
            step_names.iter().any(|&s| {
                super::heads::HeadStep::parse(s) == Some(target)
                    || (s == super::heads::ALL_STEP
                        && bundles
                            .heads
                            .as_ref()
                            .is_some_and(|cx| cx.loaded.head_steps.iter().any(|h| h == target.name())))
            })
        };
        let runs_words = runs_head(super::heads::HeadStep::Words);
        let has_pc = initial_doc.present(Key::<PhraseChunks>::DEFAULT.id())
            || step_names.iter().copied().any(is_phrase_chunks_step);
        let has_phrases = initial_doc.present(Key::<Phrases>::DEFAULT.id());
        let has_words = initial_doc.present(Key::<Words>::DEFAULT.id()) || runs_words;
        let has_word_pos = has_words
            && (initial_doc.present(Key::<WordPosTags>::DEFAULT.id())
                || (runs_words && runs_head(super::heads::HeadStep::Pos)));
        if has_pc {
            push_read(Key::<PhraseChunks>::DEFAULT.id(), true);
        } else if has_phrases {
            push_read(Key::<Phrases>::DEFAULT.id(), true);
        } else if has_word_pos {
            push_read(Key::<Tokens>::DEFAULT.id(), true);
            push_read(Key::<Words>::DEFAULT.id(), true);
            push_read(Key::<WordPosTags>::DEFAULT.id(), true);
            push_read(Key::<WordDependencies>::DEFAULT.id(), false);
        } else {
            push_read(Key::<Tokens>::DEFAULT.id(), true);
            push_read(Key::<PosTags>::DEFAULT.id(), true);
            push_read(Key::<Dependencies<Tokens>>::DEFAULT.id(), false);
        }
    }
    push_read(Key::<Sentences>::DEFAULT.id(), false);
    push_read(Key::<Tokens>::DEFAULT.id(), false);
    push_read(Key::<Language>::DEFAULT.id(), false);

    builder.step(ConceptsStep {
        schemes: plan.schemes.clone(),
        config: plan.config.clone(),
        embed_cx: bundles.concepts.clone(),
        project_to_source: norm_view.is_some(),
        scope,
        reads,
        required: req_flags,
    })
}

type StepItem = Result<(Concepts, Vec<KeyId>, Option<(ModelRef, Execution)>, u64), Error>;

struct ConceptsStep {
    schemes: Vec<Arc<RegisteredConceptScheme>>,
    config: ConceptTaggerConfig,
    embed_cx: Option<EmbedContext>,
    project_to_source: bool,
    scope: CallScope,
    reads: Vec<KeyId>,
    required: Vec<bool>,
}

impl Step for ConceptsStep {
    fn id(&self) -> &'static str {
        ConceptTagger::ID
    }

    fn reads(&self) -> Vec<KeyId> {
        self.reads.clone()
    }

    fn required(&self) -> Vec<bool> {
        self.required.clone()
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Concepts>::DEFAULT.id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let _g = self.scope.enter();
        let req_keys: Vec<KeyId> =
            self.reads.iter().copied().zip(&self.required).filter_map(|(k, &r)| r.then_some(k)).collect();

        let mut enc_res = match &self.embed_cx {
            Some(cx) => cx
                .concept_encoder()
                .map(Some)
                .map_err(|f| Error::Annotator { annotator: ConceptTagger::ID, detail: f.message }),
            None => Ok(None),
        };

        let tagger_res: Result<ConceptTagger, Error> = match &mut enc_res {
            Err(e) => Err(e.clone()),
            Ok(enc_opt) => (|| {
                let mut t = ConceptTagger::new(self.config.clone());
                for s in &self.schemes {
                    let entry = s.entry_for(enc_opt.as_mut())?;
                    t = t.add_entry(entry);
                }
                Ok(t)
            })(),
        };

        let out: Vec<Option<StepItem>> = docs
            .iter()
            .map(|doc| {
                if let Some(why) = check_required_inputs(doc, &req_keys) {
                    return Some(Err(Error::Skipped(why)));
                }
                let tagger = match &tagger_res {
                    Ok(t) => t,
                    Err(e) => return Some(Err(e.clone())),
                };
                let enc_mut = enc_res.as_mut().ok().and_then(Option::as_mut);
                let res = (|| {
                    let (mut concepts, actual_reads, model_exec) = tagger.tag_with_provenance(doc, enc_mut)?;
                    if self.project_to_source && concepts.spans.view() != ViewId::SOURCE {
                        concepts = doc.project_layer(&concepts, ViewId::SOURCE)?;
                    }
                    Ok((concepts, actual_reads, model_exec, tagger.config_hash()))
                })();
                Some(res)
            })
            .collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let out = *out.downcast::<Vec<Option<StepItem>>>().expect("ConceptsStep output");
        let write_key = Key::<Concepts>::DEFAULT;
        let key_id = write_key.id();
        for (i, item) in out.into_iter().enumerate() {
            let Some(item) = item else { continue };
            match item {
                Ok((layer, reads, model_exec, config)) => {
                    let (model, execution) = match model_exec {
                        Some((m, e)) => (Some(m), Some(e)),
                        None => (None, None),
                    };
                    let p = Provenance {
                        annotator: ConceptTagger::ID,
                        version: ConceptTagger::VERSION,
                        config,
                        model,
                        execution,
                        reads,
                        on: Vec::new(),
                    };
                    if let Err(e) = docs[i].add(&write_key, layer, p.clone()) {
                        if !docs[i].has(key_id) {
                            let _ = docs[i].fail(key_id, e.clone(), p);
                        }
                        if status[i].is_ok() {
                            status[i] = Err(e);
                        }
                    }
                }
                Err(Error::Skipped(why)) => {
                    let p = Provenance {
                        annotator: ConceptTagger::ID,
                        version: ConceptTagger::VERSION,
                        config: 0,
                        model: None,
                        execution: None,
                        reads: self.reads.clone(),
                        on: Vec::new(),
                    };
                    if let Err(e) = docs[i].skip(key_id, why, p)
                        && status[i].is_ok()
                    {
                        status[i] = Err(e);
                    }
                }
                Err(e) => {
                    let p = Provenance {
                        annotator: ConceptTagger::ID,
                        version: ConceptTagger::VERSION,
                        config: 0,
                        model: None,
                        execution: None,
                        reads: self.reads.clone(),
                        on: Vec::new(),
                    };
                    if !docs[i].has(key_id) {
                        let _ = docs[i].fail(key_id, e.clone(), p);
                    }
                    if status[i].is_ok() {
                        status[i] = Err(e);
                    }
                }
            }
        }
    }
}
