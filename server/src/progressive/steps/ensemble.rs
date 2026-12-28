use std::{collections::HashSet, num::NonZeroU32};

use turbo_analysis::{FilterRule, Key, analyzer::Builder};
use turbo_analysis_layers::Entities;
use turbo_gliner::ExtractionSchema;
use turbo_namefind::{ConsensusEntityMerger, EntityMergePolicy};

use crate::{api::Failure, proto::result::EntityEnsemble, state::State};

use super::gliner::{GlinerStep, GlinerTarget};

const INSTANCES: [&str; 8] = [
    "ner-voter-1",
    "ner-voter-2",
    "ner-voter-3",
    "ner-voter-4",
    "ner-voter-5",
    "ner-voter-6",
    "ner-voter-7",
    "ner-voter-8",
];

pub(super) struct Voters {
    models: Vec<GlinerTarget>,
    quorum: NonZeroU32,
}

pub(super) fn resolve(
    spec: Option<&EntityEnsemble>,
    state: Option<&State>,
    first: Option<&GlinerTarget>,
) -> Result<Option<Voters>, Failure> {
    let Some(spec) = spec else { return Ok(None) };
    let first = first.ok_or_else(|| super::bad("an entity ensemble requires turbo:gliner"))?;
    let count = 1 + spec.additional_models.len();
    if !(2..=INSTANCES.len()).contains(&count) {
        return Err(super::bad("choose two to eight entity models"));
    }
    let quorum = NonZeroU32::new(spec.min_votes)
        .filter(|n| n.get() <= count as u32)
        .ok_or_else(|| super::bad("min_votes must be between one and the number of models"))?;
    let checkpoint = |target: &GlinerTarget| {
        target
            .model
            .checkpoint_sha256()
            .map(str::to_owned)
            .ok_or_else(|| super::bad("an entity voter requires verified checkpoint weights"))
    };
    let mut hashes = HashSet::from([checkpoint(first)?]);
    let mut models = vec![first.clone()];
    for name in &spec.additional_models {
        let model = super::gliner::open(state, name, first.scope().clone())?;
        if !hashes.insert(checkpoint(&model)?) {
            return Err(super::bad(format!("duplicate entity voter: {name}")));
        }
        models.push(model);
    }
    Ok(Some(Voters { models, quorum }))
}

impl Voters {
    pub(super) fn add(&self, mut builder: Builder, schema: &ExtractionSchema, output: &'static str) -> Builder {
        let mut inputs = Vec::with_capacity(self.models.len());
        for (model, name) in self.models.iter().zip(INSTANCES) {
            builder = builder.step(GlinerStep::new(model.clone(), schema.clone(), name));
            inputs.push(Key::<Entities>::named(name));
        }
        builder.step(ConsensusEntityMerger::new(
            inputs,
            Key::named(output),
            EntityMergePolicy::Consensus { min_votes: self.quorum, overlap_rule: FilterRule::HighestScore },
        ))
    }
}
