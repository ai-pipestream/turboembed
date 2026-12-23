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
use turbo_analysis_embed::{Answers, Question, Reranked};
use turbo_analysis_layers::Chunks;

use super::super::cache::{CallScope, ScopedAnnotator, current_scope};
use crate::api::{Failure, TURBO_E_BUNDLE_NOT_FOUND, TURBO_E_BUSY, TURBO_E_INVALID_ARGUMENT, field};
use crate::deadline::Deadline;
use crate::proto::result::PipelineQuery;
use crate::results::{MAX_RERANK_ITEMS, one_zero};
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
/// models the steps run on. None when no step reads a query.
pub(super) fn resolve(
    state: Option<&State>,
    steps: &[&str],
    query: Option<&PipelineQuery>,
    scope: CallScope,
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
    let open = |wanted: bool, name: &str, task: u32, bundle: &str| match wanted {
        false => Ok(None),
        true => target(state, name.trim(), task, bundle).map(Some),
    };
    Ok(Some(QueryPlan {
        rerank: open(rerank, &query.rerank_model, TURBO_TASK_RERANK, "TASK_RERANK")?,
        qa: open(qa, &query.qa_model, TURBO_TASK_EXTRACTIVE_QA, "TASK_EXTRACTIVE_QA")?,
        text: query.text,
        scope,
    }))
}

/// The query tasks a profile's `required_bundles` may list, each with the
/// task it names.
pub(super) const REQUIREMENTS: [(&str, u32); 2] =
    [("TASK_RERANK", TURBO_TASK_RERANK), ("TASK_EXTRACTIVE_QA", TURBO_TASK_EXTRACTIVE_QA)];

/// Checks the query tasks `profile` requires: a task is met by the model
/// its step runs on, and with no such step by any served model of it.
pub(super) fn check_required(
    state: Option<&State>,
    required: &[&str],
    plan: Option<&QueryPlan>,
    profile: &str,
) -> Result<(), Failure> {
    let stepped = [plan.is_some_and(|p| p.rerank.is_some()), plan.is_some_and(|p| p.qa.is_some())];
    for ((bundle, task), stepped) in REQUIREMENTS.into_iter().zip(stepped) {
        if stepped || !required.contains(&bundle) || first_served(state, task).is_some() {
            continue;
        }
        let who = match profile {
            "" => "pipeline".to_string(),
            name => format!("profile '{name}'"),
        };
        let msg = format!("{who} requires bundle '{bundle}', which is not loaded");
        return Err(Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, msg));
    }
    Ok(())
}

/// The first served model of `task`.
fn first_served(state: Option<&State>, task: u32) -> Option<Arc<Loaded>> {
    state?.listing().into_iter().filter_map(|m| m.loaded.get().cloned()).find(|l| l.task == task)
}

/// The served model of `task` named `name`, or the first served one when
/// `name` is empty.
fn target(state: Option<&State>, name: &str, task: u32, bundle: &str) -> Result<Target, Failure> {
    let missing = || {
        Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, format!("pipeline requires bundle '{bundle}', which is not loaded"))
    };
    let state = state.ok_or_else(missing)?;
    let loaded = if name.is_empty() {
        first_served(Some(state), task).ok_or_else(missing)?
    } else {
        let (_, loaded) = state.ready(name, "")?;
        if loaded.task != task {
            let msg = format!("pipeline requires bundle '{bundle}', which model '{name}' does not provide");
            return Err(Failure::new(TURBO_E_BUNDLE_NOT_FOUND, 0, msg));
        }
        loaded
    };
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

/// The positions of `scores`, highest first, ties in text order.
/// `total_cmp` is a total order, so a NaN from the model cannot break the
/// sort (`partial_cmp` treating NaN as equal to everything is not an
/// order, and the standard sort may panic on it); `Layer::check` then
/// refuses the non-finite score. Each score is read through
/// [`one_zero`] in place first, so a chunk scored `-0.0` ties one scored
/// `0.0`, as `RerankAndHighlight` orders and reports them.
fn best_first(scores: &mut [f32]) -> Vec<usize> {
    for s in scores.iter_mut() {
        *s = one_zero(*s);
    }
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order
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

#[cfg(test)]
mod tests {
    use super::best_first;

    #[test]
    fn best_first_orders_by_score_with_ties_in_text_order() {
        assert_eq!(best_first(&mut [0.5, 2.0, 0.5, -1.0, 2.0]), [1, 4, 0, 2, 3]);
        assert!(best_first(&mut []).is_empty());
    }

    #[test]
    fn scores_of_zero_are_a_tie_whatever_their_sign() {
        // total_cmp alone puts 0.0 ahead of -0.0, giving [1, 3, 0, 2].
        let mut scores = [-0.0, 0.0, -0.0, 0.0];
        assert_eq!(best_first(&mut scores), [0, 1, 2, 3]);
        assert!(scores.iter().all(|s| s.to_bits() == 0), "each zero reads 0.0: {scores:?}");
        assert_eq!(best_first(&mut [-0.0, 1.0, 0.0, -1.0]), [1, 0, 2, 3]);
    }

    #[test]
    fn a_nan_score_does_not_break_the_sort() {
        // Every seventh score NaN among a few hundred: a comparator that
        // calls NaN equal to everything is not a total order, and the
        // standard sort panics on most such inputs of this size.
        let mut scores: Vec<f32> =
            (0..300u32).map(|i| if i % 7 == 0 { f32::NAN } else { (i * 37 % 101) as f32 }).collect();
        let order = best_first(&mut scores);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..scores.len()).collect::<Vec<_>>(), "every chunk exactly once");
        let finite: Vec<f32> = order.iter().map(|&i| scores[i]).filter(|s| s.is_finite()).collect();
        assert!(finite.windows(2).all(|w| w[0] >= w[1]), "finite scores highest first");
    }
}
