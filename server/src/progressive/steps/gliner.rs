use std::any::Any;
use std::sync::Arc;

use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Evidence, Execution, Key, KeyId, ModelRef, View};
use turbo_analysis_layers::{Entities, Sentences, Tokens};
use turbo_gliner::{Decisions, ExtractionSchema, GlinerAnnotator, Model};

use super::super::normalize::check_required_inputs;
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::metrics::{DeviceLabel, Metrics};
use crate::state::State;

#[derive(Clone)]
pub(crate) struct GlinerTarget {
    pub(crate) model: Arc<Model>,
    telemetry: Option<(Arc<Metrics>, Option<DeviceLabel>)>,
}

impl GlinerTarget {
    pub(crate) fn untracked(model: Arc<Model>) -> Self {
        Self { model, telemetry: None }
    }
}

pub(super) fn open(state: Option<&State>, name: &str) -> Result<GlinerTarget, Failure> {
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
    Ok(GlinerTarget { model, telemetry: Some((Arc::clone(&state.metrics), served.placement.get().map(|p| p.label))) })
}

struct DeviceQueueGuard {
    telemetry: Option<(Arc<Metrics>, DeviceLabel, usize)>,
}

impl DeviceQueueGuard {
    fn enter(telemetry: &Option<(Arc<Metrics>, Option<DeviceLabel>)>, count: usize) -> Self {
        let telemetry = telemetry.as_ref().and_then(|(metrics, label)| {
            label.map(|d| {
                metrics.add_device_queue(d, count);
                (Arc::clone(metrics), d, count)
            })
        });
        Self { telemetry }
    }
}

impl Drop for DeviceQueueGuard {
    fn drop(&mut self) {
        if let Some((metrics, d, count)) = &self.telemetry {
            metrics.sub_device_queue(*d, *count);
        }
    }
}

pub(super) struct GlinerStep {
    annotator: GlinerAnnotator,
    telemetry: Option<(Arc<Metrics>, Option<DeviceLabel>)>,
}

impl GlinerStep {
    pub(super) fn new(target: GlinerTarget, schema: ExtractionSchema) -> Self {
        Self { annotator: GlinerAnnotator::new(target.model, schema), telemetry: target.telemetry }
    }

    fn keys() -> [KeyId; 3] {
        [Key::<Entities>::DEFAULT.id(), Key::<Decisions>::DEFAULT.id(), Key::<Evidence<Entities>>::DEFAULT.id()]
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
        Self::keys().to_vec()
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        let entities = Key::<Entities>::DEFAULT.id();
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
        let _queue = DeviceQueueGuard::enter(&self.telemetry, docs.len());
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
                    doc.add(&Key::<Entities>::DEFAULT, entities, provenance.clone())?;
                    doc.add(&Key::<Decisions>::DEFAULT, decisions, provenance.clone())?;
                    let evidence = GlinerAnnotator::evidence(doc, Key::DEFAULT, Key::DEFAULT)?;
                    doc.add(&Key::<Evidence<Entities>>::DEFAULT, evidence, provenance.clone())
                })()
                .err(),
                Err(Error::Skipped(why)) => {
                    Self::keys().into_iter().try_for_each(|key| doc.skip(key, why.clone(), provenance.clone())).err()
                }
                Err(error) => Some(error),
            };
            if let Some(error) = failure {
                for key in Self::keys() {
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
