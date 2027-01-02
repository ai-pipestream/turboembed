//! The query steps (#3523). `turbo:question` writes the request's query
//! as the `turbo:question` layer; `turbo:rerank` orders the level 0
//! chunks by a served `TASK_RERANK` model's score against it; and
//! `turbo:extractive-qa` answers it over the source view with a served
//! `TASK_EXTRACTIVE_QA` model. The model steps take a session of their
//! model in the call's priority lane and run the code the standalone
//! calls run (`score_rerank_batches`, `tasks::answer_qa`), so a step
//! scores as `RerankAndHighlight` scores and answers as `ModelInfer`
//! answers.

use std::sync::Arc;

use turbo::{TURBO_TASK_EXTRACTIVE_QA, TURBO_TASK_RERANK, turbo_rerank_options};
use turbo_analysis::analyzer::Builder;
use turbo_analysis::{Annotator, Error, Ix, Key, ModelRef, Refs, View};
use turbo_analysis_embed::rerank::best_first;
use turbo_analysis_embed::{Answers, Question, Reranked};
use turbo_analysis_layers::Chunks;

use super::super::cache::{CallScope, ScopedAnnotator, current_scope};
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_BUSY, TURBO_E_INVALID_ARGUMENT, field};
use crate::deadline::Deadline;
use crate::proto::result::PipelineQuery;
use crate::results::MAX_RERANK_ITEMS;
use crate::state::{Loaded, State};
use crate::stream::Shared;

pub(crate) const QUESTION_STEP: &str = "turbo:question";
pub(crate) const RERANK_STEP: &str = "turbo:rerank";
pub(crate) const QA_STEP: &str = "turbo:extractive-qa";

/// `AnalyzePipelineRequest.query`, the field a refusal of it names.
const QUERY_FIELD: u32 = 20;

fn bad(msg: impl Into<String>) -> Failure {
    Failure::new(TURBO_E_INVALID_ARGUMENT, QUERY_FIELD, msg)
}

/// A served model a query step runs on, and where its runs are counted.
#[derive(Clone)]
struct Target {
    loaded: Arc<Loaded>,
    runs: Arc<Shared>,
    model: ModelRef,
}

/// What the query steps of a call run with.
pub(super) struct QueryPlan {
    text: String,
    rerank: Option<Target>,
    qa: Option<Target>,
    scope: CallScope,
}

/// Checks the request's `query` against the steps and resolves the
/// models the steps run on, a refusal naming the call by `profile`. None
/// when no step reads a query.
pub(super) fn resolve(
    state: Option<&State>,
    steps: &[&str],
    query: Option<&PipelineQuery>,
    scope: CallScope,
    profile: &str,
) -> Result<Option<QueryPlan>, Failure> {
    let has = |id: &str| steps.contains(&id);
    let (rerank, qa) = (has(RERANK_STEP), has(QA_STEP));
    if !(rerank || qa || has(QUESTION_STEP)) {
        return match query {
            Some(_) => {
                Err(bad("query is set but the steps include no turbo:question, turbo:rerank or turbo:extractive-qa"))
            }
            None => Ok(None),
        };
    }
    let query = query.cloned().unwrap_or_default();
    let first = [(rerank, RERANK_STEP), (qa, QA_STEP), (true, QUESTION_STEP)].into_iter().find(|s| s.0);
    if query.text.is_empty() {
        return Err(bad(format!("{} requires query.text", first.map_or(QUESTION_STEP, |s| s.1))));
    }
    for (asked, wanted, name, step) in
        [(&query.rerank_model, rerank, "rerank_model", RERANK_STEP), (&query.qa_model, qa, "qa_model", QA_STEP)]
    {
        if !asked.trim().is_empty() && !wanted {
            return Err(bad(format!("query.{name} is set but the steps do not include {step}")));
        }
    }
    let open = |wanted: bool, name: &str, step: ModelStep| match wanted {
        false => Ok(None),
        true => target(state, name.trim(), step, profile).map(Some),
    };
    Ok(Some(QueryPlan {
        rerank: open(rerank, &query.rerank_model, (RERANK_STEP, "rerank_model", RERANK))?,
        qa: open(qa, &query.qa_model, (QA_STEP, "qa_model", QA))?,
        text: query.text,
        scope,
    }))
}

/// A query task: the bundle name a requirement gives it, and the task.
type Requirement = (&'static str, u32);

/// A model step, the field of `query` that names its model, and its task.
type ModelStep = (&'static str, &'static str, Requirement);
const RERANK: Requirement = ("TASK_RERANK", TURBO_TASK_RERANK);
const QA: Requirement = ("TASK_EXTRACTIVE_QA", TURBO_TASK_EXTRACTIVE_QA);

/// The query tasks a profile's `required_bundles` may list.
pub(super) const REQUIREMENTS: [Requirement; 2] = [RERANK, QA];

/// Checks the query tasks a call of `profile` requires: a task is met by
/// the model its step runs on, and with no such step by any served model
/// of it.
pub(super) fn check_required(
    state: Option<&State>,
    required: &[&str],
    plan: Option<&QueryPlan>,
    profile: &str,
) -> Result<(), Failure> {
    let stepped = [plan.is_some_and(|p| p.rerank.is_some()), plan.is_some_and(|p| p.qa.is_some())];
    for ((bundle, task), stepped) in REQUIREMENTS.into_iter().zip(stepped) {
        if stepped || !required.contains(&bundle) || serves(state, task) {
            continue;
        }
        return Err(not_loaded(profile, bundle));
    }
    Ok(())
}

/// The refusal of a call of `profile` that requires `bundle` when no
/// served model provides it.
fn not_loaded(profile: &str, bundle: &str) -> Failure {
    let who = super::who(profile);
    Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("{who} requires bundle '{bundle}', which is not loaded"))
}

/// Whether a model of `task` is served.
fn serves(state: Option<&State>, task: u32) -> bool {
    state.is_some_and(|s| s.listing().iter().any(|m| m.loaded.get().is_some_and(|l| l.task == task)))
}

/// The served model `name` the step runs on, refused when it is empty or
/// is not of the step's task.
fn target(state: Option<&State>, name: &str, step: ModelStep, profile: &str) -> Result<Target, Failure> {
    let (step, field_name, (bundle, task)) = step;
    if name.is_empty() {
        return Err(bad(format!("{step} requires query.{field_name} to name a served {bundle} model")));
    }
    let state = state.ok_or_else(|| crate::state::not_found(name))?;
    let (_, loaded) = state.ready(name, "")?;
    if loaded.task != task {
        let who = super::who(profile);
        let msg = format!("{who} requires bundle '{bundle}', which model '{name}' does not provide");
        return Err(Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, msg));
    }
    let mi = &loaded.model_info;
    let model = ModelRef { id: field(&mi.model_id), revision: field(&mi.revision), sha256: field(&mi.manifest_sha256) };
    Ok(Target { loaded, runs: Arc::clone(&state.stream), model })
}

/// Adds `turbo:question` ahead of the steps that read it when the request
/// does not list it.
pub(super) fn with_question(steps: &mut Vec<&str>, plan: Option<&QueryPlan>) {
    if plan.is_some() && !steps.contains(&QUESTION_STEP) {
        steps.insert(0, QUESTION_STEP);
    }
}

/// Adds the query step `name` names; false when it names none.
///
/// `turbo:rerank` reads the source view. A normalizer projects chunk
/// spans back to `ViewId::SOURCE`, so the passage is that view's slice
/// and the span still converts to the child view. Binding the read to
/// the child view refuses those spans.
pub(super) fn add_step(builder: Builder, name: &str, plan: Option<&QueryPlan>) -> (Builder, bool) {
    let Some(plan) = plan.filter(|_| matches!(name, QUESTION_STEP | RERANK_STEP | QA_STEP)) else {
        return (builder, false);
    };
    let scope = || plan.scope.clone();
    let builder = match (name, &plan.rerank, &plan.qa) {
        (QUESTION_STEP, _, _) => builder.add(QuestionStep { text: plan.text.clone() }),
        (RERANK_STEP, Some(t), _) => builder.add(ScopedAnnotator::new(RerankStep { target: t.clone() }, scope())),
        (QA_STEP, _, Some(t)) => builder.add(ScopedAnnotator::new(QaStep { target: t.clone() }, scope())),
        _ => unreachable!("the plan resolves a model for every model step it lists"),
    };
    (builder, true)
}

fn failure(annotator: &'static str, detail: impl Into<String>) -> Error {
    Error::Annotator { annotator, detail: detail.into() }
}

/// Writes the request's query as the `turbo:question` layer.
struct QuestionStep {
    text: String,
}

impl Annotator for QuestionStep {
    const ID: &'static str = QUESTION_STEP;
    const VERSION: &'static str = "1";
    type Reads = ();
    type Writes = (Question,);

    fn config_hash(&self) -> u64 {
        turbo_analysis::Fnv1a::new().str(&self.text).finish()
    }

    fn annotate(&self, _: Refs<'_, Self>) -> Result<Self::Writes, Error> {
        Ok((Question(self.text.clone()),))
    }
}

/// A session of `target`'s model in the call's priority lane. An ask the
/// lane refuses because no more may wait is refused for now, apart from
/// the step's own failures.
fn take(target: &Target, id: &'static str) -> Result<crate::priority::Held, Error> {
    let (priority, cancel) = current_scope();
    target.loaded.acquire_blocking(priority, cancel.as_deref()).map_err(|f| match f.code {
        TURBO_E_BUSY => Error::Busy { annotator: id },
        _ => failure(id, f.message),
    })
}

/// Orders the level 0 chunks by the rerank model's raw score against the
/// question, highest first, ties in text order.
struct RerankStep {
    target: Target,
}

impl Annotator for RerankStep {
    const ID: &'static str = RERANK_STEP;
    const VERSION: &'static str = "1";
    type Reads = (View, Chunks, Question);
    type Writes = (Reranked<Chunks>,);

    fn model(&self) -> Option<ModelRef> {
        Some(self.target.model.clone())
    }

    fn annotate(&self, (view, chunks, question): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        if chunks.spans.view() != view.id() {
            return Err(failure(RERANK_STEP, "the chunks are not over the view the step reads"));
        }
        let items: Vec<Ix<Chunks>> =
            (0..chunks.level.len() as u32).map(Ix::new).filter(|&i| chunks.level[i.get()] == 0).collect();
        if items.len() as u64 > MAX_RERANK_ITEMS {
            return Err(failure(RERANK_STEP, format!("{} chunks exceed max_rerank_items", items.len())));
        }
        let passages = items
            .iter()
            .map(|&i| {
                let s = chunks.spans.get(i);
                view.text().get(s.start as usize..s.end as usize)
            })
            .collect::<Option<Vec<&str>>>()
            .ok_or_else(|| failure(RERANK_STEP, "a chunk span is outside the view or splits UTF-8"))?;
        let mut scores = if passages.is_empty() {
            Vec::new()
        } else {
            let loaded = &self.target.loaded;
            let _docs = loaded.metrics.track_docs(passages.len(), Some(loaded.device_label));
            let held = take(&self.target, RERANK_STEP)?;
            let opts =
                turbo_rerank_options { struct_size: size_of::<turbo_rerank_options>() as u32, ..Default::default() };
            let runs = &self.target.runs.runs;
            crate::tasks::score_rerank_batches(
                runs,
                loaded,
                held.slot(),
                &question.0,
                &passages,
                &opts,
                &Deadline::none(),
            )
            .map_err(|f| failure(RERANK_STEP, f.message))?
            .logits
        };
        let order = best_first(&mut scores);
        let out = Reranked {
            source: Key::DEFAULT,
            items: order.iter().map(|&i| items[i]).collect(),
            scores: order.iter().map(|&i| scores[i]).collect(),
            model: self.target.model.clone(),
            query_tokens: None,
        };
        turbo_analysis::Layer::check(&out).map_err(|e| failure(RERANK_STEP, e))?;
        Ok((out,))
    }
}

/// Answers the question over the source view with the QA model's
/// default decoding, as a `ModelInfer` with no parameters does.
struct QaStep {
    target: Target,
}

impl Annotator for QaStep {
    const ID: &'static str = QA_STEP;
    const VERSION: &'static str = "1";
    type Reads = (View, Question);
    type Writes = (Answers,);

    fn model(&self) -> Option<ModelRef> {
        Some(self.target.model.clone())
    }

    fn annotate(&self, (view, question): Refs<'_, Self>) -> Result<Self::Writes, Error> {
        let loaded = &self.target.loaded;
        let opts = crate::tasks::qa_options(&Default::default()).map_err(|f| failure(QA_STEP, f.message))?;
        let _docs = loaded.metrics.track_docs(1, Some(loaded.device_label));
        let held = take(&self.target, QA_STEP)?;
        let (answer, _) = crate::tasks::answer_qa(loaded, held, &question.0, view.text(), opts, &Deadline::none())
            .map_err(|f| failure(QA_STEP, f.message))?;
        Ok((Answers::from_decoded(view.id(), answer).map_err(|e| failure(QA_STEP, e))?,))
    }
}
