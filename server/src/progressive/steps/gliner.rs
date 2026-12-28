use std::any::Any;
use std::sync::Arc;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Evidence, Execution, Key, KeyId, ModelRef, View};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_gliner::{Decisions, ExtractionSchema, GlinerAnnotator, Model};

use super::super::cache::CallScope;
use super::super::normalize::check_required_inputs;
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::metrics::DeviceQueue;
use crate::state::State;

#[derive(Clone)]
pub(crate) struct GlinerTarget {
    pub(crate) model: Arc<Model>,
    telemetry: Option<DeviceQueue>,
    /// The call's lane and cancellation flag: the model's encoder runs
    /// ask for their sessions under them (`PackageLanes`).
    scope: CallScope,
}

impl GlinerTarget {
    pub(crate) fn untracked(model: Arc<Model>) -> Self {
        Self { model, telemetry: None, scope: CallScope::default() }
    }

    pub(super) fn scope(&self) -> &CallScope {
        &self.scope
    }
}

pub(super) fn open(state: Option<&State>, name: &str, scope: CallScope) -> Result<GlinerTarget, Failure> {
    let name = name.trim();
    if name.is_empty() {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            0,
            "turbo:gliner requires model to name a converted GLiNER package",
        ));
    }
    let state = state.ok_or_else(|| {
        Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, "turbo:gliner requires a loaded converted GLiNER package")
    })?;
    let (served, _) = state.peek(name)?;
    let model = served.gliner.get().cloned().ok_or_else(|| {
        Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("model {name} is not a converted GLiNER package"))
    })?;
    Ok(GlinerTarget { model, telemetry: DeviceQueue::for_package(state, &served), scope })
}

pub(super) struct GlinerStep {
    instance: &'static str,
    annotator: GlinerAnnotator,
    telemetry: Option<DeviceQueue>,
    scope: CallScope,
}

impl GlinerStep {
    pub(super) fn new(target: GlinerTarget, schema: ExtractionSchema, instance: &'static str) -> Self {
        Self {
            instance,
            annotator: GlinerAnnotator::new(target.model, schema),
            telemetry: target.telemetry,
            scope: target.scope,
        }
    }

    fn keys(&self) -> [KeyId; 3] {
        [
            Key::<Entities>::named(self.instance).id(),
            Key::<Decisions>::named(self.instance).id(),
            Key::<Evidence<Entities>>::named(self.instance).id(),
        ]
    }
}

impl Step for GlinerStep {
    fn id(&self) -> &'static str {
        GlinerAnnotator::ID
    }

    fn version(&self) -> &'static str {
        GlinerAnnotator::VERSION
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![Key::<View>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id(), Key::<Sentences>::DEFAULT.id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true, true, false]
    }

    fn writes(&self) -> Vec<KeyId> {
        self.keys().to_vec()
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        let entities = Key::<Entities>::named(self.instance).id();
        vec![AnchorUse::None, AnchorUse::To(entities), AnchorUse::To(entities)]
    }

    fn model(&self) -> Option<ModelRef> {
        self.annotator.model()
    }

    fn execution(&self) -> Option<Execution> {
        self.annotator.execution()
    }

    fn config_hash(&self) -> u64 {
        self.annotator.config_hash()
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let _queue = self.telemetry.as_ref().map(|queue| queue.enter(docs.len()));
        // The encoder runs below ask for their sessions on this thread.
        let _scope = self.scope.enter();
        let req_keys = [Key::<View>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id()];
        let out: Vec<Option<Result<(Entities, Decisions), Error>>> = docs
            .iter()
            .map(|doc| {
                if let Some(why) = check_required_inputs(doc, &req_keys) {
                    return Some(Err(Error::Skipped(why)));
                }
                let result = (|| {
                    let view = doc.require(&Key::<View>::DEFAULT)?;
                    let tokens = doc.require(&Key::<Tokens>::DEFAULT)?;
                    let sentences = doc.get::<Sentences>();
                    self.annotator.annotate((view, tokens, sentences))
                })();
                Some(result)
            })
            .collect();
        Box::new(out)
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let out = *out.downcast::<Vec<Option<Result<(Entities, Decisions), Error>>>>().expect("step output");
        for (i, result) in out.into_iter().enumerate() {
            let Some(result) = result else { continue };
            let doc = &mut docs[i];
            let provenance = self.expected_provenance(doc);
            // A skip that is refused fails like a store that is: the
            // outputs it could not write are failed with the refusal, and
            // the document's status carries it.
            let failure = match result {
                Ok((entities, decisions)) => (|| {
                    let entity_key = Key::named(self.instance);
                    let decision_key = Key::named(self.instance);
                    doc.add(&entity_key, entities, provenance.clone())?;
                    let mut derived = provenance.clone();
                    derived.on.push(entity_key.id());
                    doc.add(&decision_key, decisions, derived.clone())?;
                    let evidence = GlinerAnnotator::evidence(doc, entity_key, decision_key)?;
                    derived.on.push(decision_key.id());
                    doc.add(&Key::<Evidence<Entities>>::named(self.instance), evidence, derived)
                })()
                .err(),
                Err(Error::Skipped(why)) => {
                    self.keys().into_iter().try_for_each(|key| doc.skip(key, why.clone(), provenance.clone())).err()
                }
                Err(error) => Some(error),
            };
            if let Some(error) = failure {
                for key in self.keys() {
                    if !doc.has(key) {
                        let _ = doc.fail(key, error.clone(), provenance.clone());
                    }
                }
                if status[i].is_ok() {
                    status[i] = Err(error);
                }
            }
        }
    }
}
