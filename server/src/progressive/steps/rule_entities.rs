//! Deterministic rule-backed entity extraction (`"turbo-namefind:rule-entities"`)
//! over `"date"`, `"time"`, `"money"`, and `"percent"` mentions, with
//! multi-producer [`ConsensusEntityMerger`] fallback merging when other entity
//! recognizers run in the same `AnalyzeDocumentProgressive` request.

mod split;
mod times;

use std::any::Any;
use std::marker::PhantomData;

use turbo_analysis::analyzer::Builder;
use turbo_analysis::annotate::{AnchorUse, Step};
use turbo_analysis::{Annotator, Document, Error, Fnv1a, Key, KeyId, Layer, ProjectableLayer, Provenance, View};
use turbo_analysis_layers::{Entities, Money, NATIONALITY_TYPE, PLACE_SCORE, Quantities, Temporals, Times, Tokens};
use turbo_grammar::TimeAnnotator;
use turbo_namefind::{
    ConsensusEntityMerger, EntityMergePolicy, RuleEntitiesAnnotator, RuleEntityProjector, RuleEntitySource,
    TimeEntityFilter, rule_entities, times_to_entities_with,
};
use turbo_numeric::money::MoneyExtractor;
use turbo_numeric::quantity::QuantityExtractor;
use turbo_numeric::temporal::TemporalExtractor;

use self::times::{NormalizedTimesStep, ResolvedTimes, resolved_rule_times};
use super::super::normalize::{NormalizedSourceStep, check_required_inputs};
use super::heads::{HeadStep, SPANS_INSTANCE};
use super::{PLACES, bad, region};
use crate::api::Failure;

/// Canonical step identifier for deterministic rule entity projection.
pub(super) const RULE_ENTITIES_STEP: &str = RuleEntitiesAnnotator::ID;

/// Named `Entities` instance for rule-projected monetary mentions in consensus mode.
pub(super) const RULE_MONEY_INSTANCE: &str = "rule-money";
/// Named `Entities` instance for rule-projected percentage mentions in consensus mode.
pub(super) const RULE_PERCENT_INSTANCE: &str = "rule-percent";
/// Named `Entities` instance for rule-projected calendar date mentions in consensus mode.
pub(super) const RULE_TEMPORAL_INSTANCE: &str = "rule-temporal";
/// Named `Entities` instance for rule-projected `Times` mentions in consensus mode.
pub(super) const RULE_TIMES_INSTANCE: &str = "rule-times";
/// Named `Entities` instance for `turbo:gliner` when merged with rule entities.
pub(super) const GLINER_ENTITIES_INSTANCE: &str = "gliner";
/// Named `Entities` instance for `turbo-tagger:entities` when merged with rule entities.
pub(super) const TAGGER_ENTITIES_INSTANCE: &str = "tagger";

const TIMES_PROJECTOR_CONFIG_SALT: u64 = 0x5449_4d45_434c_4b32;

fn times_config_hash() -> u64 {
    Fnv1a::new().u64(TimeEntityFilter::DatesAndTimes.code()).u64(TIMES_PROJECTOR_CONFIG_SALT).finish()
}

pub(super) fn is_rule_entities_step(name: &str) -> bool {
    name == RULE_ENTITIES_STEP
}

pub(super) fn is_money_step(name: &str) -> bool {
    matches!(name, "turbo-numeric:money" | "turbo:money" | "money")
}

pub(super) fn is_quantities_step(name: &str) -> bool {
    matches!(name, "turbo-numeric:quantities" | "turbo:quantities" | "quantities")
}

pub(super) fn is_temporal_step(name: &str) -> bool {
    matches!(name, "turbo-numeric:temporal" | "turbo:temporal" | "temporal")
}

pub(super) fn is_times_step(name: &str) -> bool {
    matches!(name, "turbo-grammar:times" | "turbo:times" | "times")
}

pub(super) fn is_geo_step(name: &str) -> bool {
    matches!(name, "turbo-geo:names" | "turbo:entities")
}

pub(super) fn is_tokenizer_step(name: &str) -> bool {
    matches!(name, "turbo-tokenize:uax29-untyped" | "turbo:tokens" | "turbo-tokenize:gliner-words")
}

/// Whether `name` reads cased text (for example ISO 4217 currency codes,
/// case-sensitive unit symbols, or uppercase `T` in ISO timestamps).
pub(super) fn reads_cased_view(name: &str) -> bool {
    is_rule_entities_step(name)
        || is_money_step(name)
        || is_quantities_step(name)
        || is_temporal_step(name)
        || is_times_step(name)
}

fn add_cased_source<A, L>(builder: Builder, annotator: A, cased_norm_view: Option<&'static str>) -> Builder
where
    A: Annotator<Reads = (View,), Writes = (L,)> + 'static,
    L: ProjectableLayer,
{
    match cased_norm_view {
        Some(norm_view) => builder.step(NormalizedSourceStep { annotator, norm_view, _marker: PhantomData }),
        None => builder.add(annotator),
    }
}

pub(super) fn add_money(builder: Builder, cased_norm_view: Option<&'static str>) -> Builder {
    add_cased_source(builder, MoneyExtractor::default(), cased_norm_view)
}

pub(super) fn add_quantities(builder: Builder, cased_norm_view: Option<&'static str>) -> Builder {
    add_cased_source(builder, QuantityExtractor::default(), cased_norm_view)
}

pub(super) fn add_temporal(builder: Builder, cased_norm_view: Option<&'static str>) -> Builder {
    add_cased_source(builder, TemporalExtractor::new(), cased_norm_view)
}

pub(super) fn add_times(builder: Builder, cased_norm_view: Option<&'static str>) -> Builder {
    let annotator = TimeAnnotator::english();
    match cased_norm_view {
        Some(norm_view) => builder.step(NormalizedTimesStep { annotator, norm_view }),
        None => builder.add(annotator),
    }
}

fn compute_entities_batch(
    docs: &[Document],
    req_keys: &[KeyId],
    build: impl Fn(&Document) -> Result<Entities, Error>,
) -> Box<dyn Any + Send> {
    let out: Vec<Option<Result<Entities, Error>>> = docs
        .iter()
        .map(|doc| match check_required_inputs(doc, req_keys) {
            Some(why) => Some(Err(Error::Skipped(why))),
            None => Some(build(doc)),
        })
        .collect();
    Box::new(out)
}

fn store_entities_batch(
    out: Box<dyn Any + Send>,
    output: Key<Entities>,
    prov_of: impl Fn(&Document) -> Provenance,
    docs: &mut [Document],
    status: &mut [Result<(), Error>],
) {
    let out = *out.downcast::<Vec<Option<Result<Entities, Error>>>>().expect("rule entity step output");
    let key_id = output.id();
    for (i, res) in out.into_iter().enumerate() {
        let Some(res) = res else { continue };
        let prov = prov_of(&docs[i]);
        let failure = match res {
            Ok(layer) => docs[i].add(&output, layer, prov.clone()).err(),
            Err(Error::Skipped(why)) => docs[i].skip(key_id, why, prov.clone()).err(),
            Err(e) => Some(e),
        };
        if let Some(e) = failure {
            if !docs[i].has(key_id) {
                let _ = docs[i].fail(key_id, e.clone(), prov);
            }
            if status[i].is_ok() {
                status[i] = Err(e);
            }
        }
    }
}

/// Standalone `"turbo-namefind:rule-entities"` step writing default
/// `Key::<Entities>::DEFAULT` when no other entity recognizer runs in the
/// request.
struct StandaloneRuleEntitiesStep;

impl Step for StandaloneRuleEntitiesStep {
    fn id(&self) -> &'static str {
        RULE_ENTITIES_STEP
    }

    fn version(&self) -> &'static str {
        RuleEntityProjector::VERSION
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![
            Key::<Tokens>::DEFAULT.id(),
            Key::<Temporals>::DEFAULT.id(),
            Key::<Times>::DEFAULT.id(),
            Key::<Money>::DEFAULT.id(),
            Key::<Quantities>::DEFAULT.id(),
        ]
    }

    fn required(&self) -> Vec<bool> {
        vec![true, false, false, false, false]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Entities>::DEFAULT.id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn config_hash(&self) -> u64 {
        times_config_hash()
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let req = [Key::<Tokens>::DEFAULT.id()];
        compute_entities_batch(docs, &req, |doc| {
            let tokens = doc.require(&Key::<Tokens>::DEFAULT)?;
            let temporals = doc.get::<Temporals>();
            let times = doc.get::<Times>();
            let resolved = times.map(|t| resolved_rule_times(doc, tokens.spans.view(), temporals, t)).transpose()?;
            rule_entities(
                tokens,
                temporals,
                resolved.as_ref().map(ResolvedTimes::as_times),
                doc.get::<Money>(),
                doc.get::<Quantities>(),
                TimeEntityFilter::DatesAndTimes,
            )
            .map_err(|detail| Error::Annotator { annotator: RULE_ENTITIES_STEP, detail })
        })
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        let all_reads = self.reads();
        let cfg = self.config_hash();
        store_entities_batch(
            out,
            Key::<Entities>::DEFAULT,
            |doc| Provenance {
                reads: all_reads.iter().copied().filter(|&k| doc.present(k)).collect(),
                version: RuleEntityProjector::VERSION,
                config: cfg,
                ..Provenance::by(RULE_ENTITIES_STEP)
            },
            docs,
            status,
        );
    }
}

/// Projects non-overlapping calendar dates, clock times, and split composite
/// `DateTime` mentions from `Key::<Times>::DEFAULT` into
/// `Key::<Entities>::named(RULE_TIMES_INSTANCE)` while preserving the upstream
/// `turbo-grammar:times` provenance for [`ConsensusEntityMerger`].
struct ClockTimeEntityProjector;

impl ClockTimeEntityProjector {
    fn source() -> RuleEntitySource {
        RuleEntitySource::Times(Key::DEFAULT, TimeEntityFilter::DatesAndTimes)
    }

    fn provenance(&self, doc: &Document) -> Provenance {
        let times_id = Key::<Times>::DEFAULT.id();
        let tok_id = Key::<Tokens>::DEFAULT.id();
        let temp_id = Key::<Temporals>::DEFAULT.id();
        let mut reads = Vec::with_capacity(3);
        for key in [times_id, tok_id, temp_id] {
            if doc.present(key) {
                reads.push(key);
            }
        }
        let default_producer = Self::source().default_producer();
        if let Some(src) = doc.provenance(times_id) {
            let annotator = if src.annotator.is_empty() { default_producer } else { src.annotator };
            let version = if src.version.is_empty() { RuleEntityProjector::VERSION } else { src.version };
            let config = Fnv1a::new().u64(src.config).u64(self.config_hash()).finish();
            Provenance {
                annotator,
                version,
                config,
                model: src.model.clone(),
                execution: src.execution.clone(),
                reads,
                on: Vec::new(),
            }
        } else {
            Provenance {
                reads,
                version: RuleEntityProjector::VERSION,
                config: self.config_hash(),
                ..Provenance::by(default_producer)
            }
        }
    }
}

impl Step for ClockTimeEntityProjector {
    fn id(&self) -> &'static str {
        Self::source().step_id()
    }

    fn reads(&self) -> Vec<KeyId> {
        vec![Key::<Times>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id(), Key::<Temporals>::DEFAULT.id()]
    }

    fn required(&self) -> Vec<bool> {
        vec![true, true, false]
    }

    fn writes(&self) -> Vec<KeyId> {
        vec![Key::<Entities>::named(RULE_TIMES_INSTANCE).id()]
    }

    fn anchors(&self) -> Vec<AnchorUse> {
        vec![AnchorUse::None]
    }

    fn config_hash(&self) -> u64 {
        times_config_hash()
    }

    fn expected_provenance(&self, doc: &Document) -> Provenance {
        self.provenance(doc)
    }

    fn compute(&self, docs: &[Document]) -> Box<dyn Any + Send> {
        let req = [Key::<Times>::DEFAULT.id(), Key::<Tokens>::DEFAULT.id()];
        compute_entities_batch(docs, &req, |doc| {
            let times = doc.require(&Key::<Times>::DEFAULT)?;
            let tokens = doc.require(&Key::<Tokens>::DEFAULT)?;
            let resolved = resolved_rule_times(doc, tokens.spans.view(), doc.get::<Temporals>(), times)?;
            times_to_entities_with(resolved.as_times(), tokens, TimeEntityFilter::DatesAndTimes)
                .map_err(|detail| Error::Annotator { annotator: Self::source().step_id(), detail })
        })
    }

    fn store(&self, out: Box<dyn Any + Send>, docs: &mut [Document], status: &mut [Result<(), Error>]) {
        store_entities_batch(out, Key::named(RULE_TIMES_INSTANCE), |doc| self.provenance(doc), docs, status);
    }
}

/// Resolution plan for `"turbo-namefind:rule-entities"` within one pipeline.
pub(super) struct Plan {
    auto_money: bool,
    auto_quantities: bool,
    auto_temporal: bool,
    auto_times: bool,
    has_gliner: bool,
    has_tagger_entities: bool,
    has_tagger_spans: bool,
    has_geo: bool,
    /// Whether the country step passes on the place names with its own.
    has_countries: bool,
    consensus: bool,
}

impl Plan {
    pub(super) fn resolve(initial_doc: &Document, step_names: &[&str]) -> Result<Option<Self>, Failure> {
        let count = step_names.iter().copied().filter(|&s| is_rule_entities_step(s)).count();
        if count == 0 {
            return Ok(None);
        }
        if count > 1 {
            return Err(bad(format!(
                "ambiguous output: {RULE_ENTITIES_STEP} is listed more than once for {}",
                Entities::ID
            )));
        }
        if initial_doc.present(Key::<Entities>::DEFAULT.id()) {
            return Err(bad(format!(
                "ambiguous output: initial_graph and {RULE_ENTITIES_STEP} both write {}",
                Entities::ID
            )));
        }
        let has_tokens =
            initial_doc.present(Key::<Tokens>::DEFAULT.id()) || step_names.iter().copied().any(is_tokenizer_step);
        if !has_tokens {
            return Err(bad(
                "turbo-namefind:rule-entities requires turbo:tokens: include a preceding tokenizer step such as turbo-tokenize:uax29-untyped",
            ));
        }

        let auto_money = !initial_doc.present(Key::<Money>::DEFAULT.id())
            && !step_names.iter().any(|s| is_money_step(s) || region::money::is_step(s));
        let auto_quantities = !initial_doc.present(Key::<Quantities>::DEFAULT.id())
            && !step_names.iter().copied().any(is_quantities_step);
        let auto_temporal =
            !initial_doc.present(Key::<Temporals>::DEFAULT.id()) && !step_names.iter().copied().any(is_temporal_step);
        let auto_times =
            !initial_doc.present(Key::<Times>::DEFAULT.id()) && !step_names.iter().copied().any(is_times_step);

        let has_gliner = step_names.contains(&"turbo:gliner");
        let has_tagger_entities = step_names.iter().any(|s| HeadStep::parse(s) == Some(HeadStep::Entities));
        let has_tagger_spans = step_names.iter().any(|s| HeadStep::parse(s) == Some(HeadStep::Spans));
        let has_geo = step_names.iter().copied().any(is_geo_step);
        let has_countries = region::has_countries(step_names);
        let consensus = has_gliner || has_tagger_entities || has_tagger_spans || has_geo || has_countries;

        Ok(Some(Self {
            auto_money,
            auto_quantities,
            auto_temporal,
            auto_times,
            has_gliner,
            has_tagger_entities,
            has_tagger_spans,
            has_geo,
            has_countries,
            consensus,
        }))
    }

    /// Output `Entities` instance for `turbo:gliner` (or its `EntityEnsemble`).
    pub(super) fn gliner_instance(plan: Option<&Self>) -> &'static str {
        if plan.is_some_and(|p| p.consensus) { GLINER_ENTITIES_INSTANCE } else { Key::<Entities>::DEFAULT.name }
    }

    /// Output `Entities` instance for `turbo-geo:names` / `turbo:entities`.
    pub(super) fn geo_instance(plan: Option<&Self>, has_gliner: bool) -> &'static str {
        if has_gliner || plan.is_some_and(|p| p.consensus) { PLACES } else { Key::<Entities>::DEFAULT.name }
    }

    pub(super) fn add_step(&self, mut builder: Builder, cased_norm_view: Option<&'static str>) -> Builder {
        if self.auto_money {
            builder = add_money(builder, cased_norm_view);
        }
        if self.auto_quantities {
            builder = add_quantities(builder, cased_norm_view);
        }
        if self.auto_temporal {
            builder = add_temporal(builder, cased_norm_view);
        }
        if self.auto_times {
            builder = add_times(builder, cased_norm_view);
        }
        if !self.consensus {
            return builder.step(StandaloneRuleEntitiesStep);
        }

        builder = builder
            .step(RuleEntityProjector::money(Key::DEFAULT, Key::named(RULE_MONEY_INSTANCE)))
            .step(RuleEntityProjector::quantities(Key::DEFAULT, Key::named(RULE_PERCENT_INSTANCE)))
            .step(RuleEntityProjector::temporals(Key::DEFAULT, Key::named(RULE_TEMPORAL_INSTANCE)))
            .step(ClockTimeEntityProjector);

        let mut inputs = vec![
            Key::named(RULE_MONEY_INSTANCE),
            Key::named(RULE_PERCENT_INSTANCE),
            Key::named(RULE_TEMPORAL_INSTANCE),
            Key::named(RULE_TIMES_INSTANCE),
        ];
        for (present, name) in [
            (self.has_gliner, GLINER_ENTITIES_INSTANCE),
            (self.has_tagger_entities, TAGGER_ENTITIES_INSTANCE),
            (self.has_tagger_spans, SPANS_INSTANCE),
            (self.has_geo && !self.has_countries, PLACES),
            (self.has_countries, region::COUNTRIES),
        ] {
            if present {
                inputs.push(Key::named(name));
            }
        }
        // The merged layer takes the names that are read as places. Those
        // the place-name step doubts stay in its own instance, and so do the
        // nationality words of the country step, which are no places.
        let merger = ConsensusEntityMerger::new(inputs, Key::DEFAULT, EntityMergePolicy::PriorityFallback)
            .with_least_score(&Key::named(PLACES), PLACE_SCORE)
            .with_least_score(&Key::named(region::COUNTRIES), PLACE_SCORE)
            .without_type(&Key::named(region::COUNTRIES), NATIONALITY_TYPE);
        builder.step(merger)
    }
}
