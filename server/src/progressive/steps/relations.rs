use turbo_analysis::analyzer::Builder;
use turbo_analysis::{EvidenceStep, Key, ModelRef};
use turbo_relation::{
    Mention, RelationError, RelationScorer, Relations, ZeroShotRelationAnnotator, ZeroShotRelationConfig,
};

use super::super::cache::CallScope;
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_INVALID_ARGUMENT};
use crate::metrics::DeviceQueue;
use crate::state::{RelationPackage, State};

#[derive(Clone)]
pub(super) struct RelationTarget {
    model: RelationPackage,
    queue: Option<DeviceQueue>,
    /// The call's lane and cancellation flag: the package's encoder runs
    /// ask for their sessions under them (`PackageLanes`).
    scope: CallScope,
}

impl RelationTarget {
    pub(super) fn untracked(model: RelationPackage) -> Self {
        Self { model, queue: None, scope: CallScope::default() }
    }
}

impl RelationScorer for RelationTarget {
    fn execution(&self) -> Option<turbo_analysis::Execution> {
        self.model.execution()
    }

    fn model_ref(&self) -> Option<ModelRef> {
        self.model.model_ref()
    }

    fn max_labels(&self) -> usize {
        self.model.max_labels()
    }

    fn confirm_sentence_scores(&self) -> bool {
        self.model.confirm_sentence_scores()
    }

    fn max_mentions(&self) -> usize {
        self.model.max_mentions()
    }

    fn score(
        &self,
        text: &str,
        mentions: &[Mention<'_>],
        pairs: &[(u32, u32)],
        labels: &[&str],
        out: &mut Vec<f32>,
    ) -> Result<(), RelationError> {
        let _queue = self.queue.as_ref().map(|queue| queue.enter(1));
        // The encoder run below asks for its session on this thread.
        let _scope = self.scope.enter();
        self.model.score(text, mentions, pairs, labels, out)
    }
}

pub(super) fn open(state: Option<&State>, name: &str, scope: CallScope) -> Result<RelationTarget, Failure> {
    let name = name.trim();
    if name.is_empty() {
        return Err(Failure::new(
            TURBO_E_INVALID_ARGUMENT,
            0,
            "turbo:zero-shot-relations requires relation_model to name a GLiNER2 or GLiREL relation package",
        ));
    }
    let state = state.ok_or_else(|| {
        Failure::new(
            TURBO_E_BUNDLE_NOT_FOUND,
            0,
            "turbo:zero-shot-relations requires a loaded GLiNER2 or GLiREL relation package",
        )
    })?;
    let (served, _) = state.peek(name)?;
    let model = served.relations.get().cloned().ok_or_else(|| {
        Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("model {name} is not a GLiNER2 or GLiREL relation package"))
    })?;
    Ok(RelationTarget { model, queue: DeviceQueue::for_package(state, &served), scope })
}

pub(super) fn add(builder: Builder, model: RelationTarget, config: ZeroShotRelationConfig) -> Result<Builder, Failure> {
    let annotator = ZeroShotRelationAnnotator::new(config, model)
        .map_err(|error| Failure::new(TURBO_E_INVALID_ARGUMENT, 15, error.to_string()))?;
    Ok(builder.add(annotator).step(EvidenceStep::new(Key::<Relations>::DEFAULT)))
}
