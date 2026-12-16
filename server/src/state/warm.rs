//! Warming a load a config reload is about to swap in: one
//! forward pass of one short row on every session, so what a session sets
//! up on its first run (kernels, graphs, workspaces) happens before any
//! request reaches it, and a model that loads but cannot run is refused
//! while the old load still serves. A bundle's sessions each run one
//! row; a GLiNER, GLiNER2 or GLiREL package runs one input as a call
//! does, its encoder once on each encoder session and its heads over the
//! last run's states. The passes are not counted in the model's series.

use std::collections::HashMap;

use turbo::{TURBO_TASK_EMBED, TURBO_TASK_EXTRACTIVE_QA, TURBO_TASK_RERANK, turbo_text_pair};

use super::{LoadError, Loaded, Served, Slot};
use crate::api::{self, Failure};
use crate::infer::view;

/// The text every warming pass reads.
const WARM: &[u8] = b"warm";

#[cfg(test)]
thread_local! {
    /// The passes `warm` ran on this thread, for the reload tests: one
    /// a bundle's session, one a package.
    pub(crate) static PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One pass on each of `m`'s sessions, whichever kind of model it
/// serves, the first failure named as a load failure of `m`.
pub(crate) fn warm(m: &Served) -> Result<(), LoadError> {
    if let Some(loaded) = m.loaded.get() {
        return warm_loaded(&m.name, loaded);
    }
    #[cfg(feature = "full")]
    warm_package(m)?;
    Ok(())
}

/// A GLiNER, GLiNER2 or GLiREL package's own pass (`Model::warm`,
/// `Gliner2Relations::warm`, `GlirelRelations::warm`), its failure
/// keeping the package's status.
#[cfg(feature = "full")]
fn warm_package(m: &Served) -> Result<(), LoadError> {
    use super::relation_package::RelationPackage;
    let (call, run) = match (m.gliner.get(), m.relations.get()) {
        (Some(model), _) => ("gliner_warm", model.warm()),
        (None, Some(model @ RelationPackage::Gliner2(_))) => ("gliner2_warm", model.warm()),
        (None, Some(model @ RelationPackage::Glirel(_))) => ("glirel_warm", model.warm()),
        (None, None) => return Ok(()),
    };
    run.map_err(|e| LoadError {
        model: m.name.clone(),
        call,
        failure: Failure::new(e.code, e.field, e.message),
        fields: &[],
    })?;
    #[cfg(test)]
    PASSES.with(|p| p.set(p.get() + 1));
    Ok(())
}

/// One pass on each of `loaded`'s sessions, the first failure named as a
/// load failure of `model`.
fn warm_loaded(model: &str, loaded: &Loaded) -> Result<(), LoadError> {
    for slot in &loaded.slots {
        warm_slot(loaded, slot).map_err(|(call, failure)| LoadError {
            model: model.to_owned(),
            call,
            failure,
            fields: &[],
        })?;
        #[cfg(test)]
        PASSES.with(|p| p.set(p.get() + 1));
    }
    Ok(())
}

type Step<T> = Result<T, (&'static str, Failure)>;

fn at<T>(call: &'static str, r: api::Result<T>) -> Step<T> {
    r.map_err(|f| (call, f))
}

fn warm_slot(loaded: &Loaded, slot: &Slot) -> Step<()> {
    let session = &slot.session;
    match loaded.task {
        TURBO_TASK_EMBED => {
            let opts = at("turbo_embed_write_text", crate::infer::options(&HashMap::new()))?;
            at("turbo_embed_write_text", session.write_text(&[view(WARM)], &opts))?;
            at("turbo_session_run", session.run().map(drop))
        }
        TURBO_TASK_RERANK => {
            let opts = at("turbo_rerank_write_pairs", crate::tasks::rerank_options(&HashMap::new()))?;
            let pair = turbo_text_pair { query: view(WARM), passage: view(WARM) };
            at("turbo_rerank_write_pairs", session.write_pairs(&[pair], &opts))?;
            at("turbo_session_run", session.run().map(drop))
        }
        TURBO_TASK_EXTRACTIVE_QA => {
            let Some(qa) = &loaded.qa else { return Ok(()) };
            let core = |e: turbo::status::Error| Failure::new(e.code, e.field, e.message);
            let mut cfg = qa.config.clone();
            cfg.max_seq = slot.info.max_seq;
            let text = std::str::from_utf8(WARM).expect("ASCII");
            let windows = turbo::qa::windows(&qa.tokenizer, qa.family, &cfg, text, text).map_err(core);
            let windows = at("turbo_qa_windows", windows)?;
            let first = &windows[..windows.len().min(1)];
            let fill = qa.tokenizer.fill_id();
            // SAFETY: the session is this load's own, which no request can
            // reach before the swap, so nothing else writes it meanwhile.
            let run =
                unsafe { turbo::qa::run_window_batch_observed(session.as_ptr(), fill, &qa.head, first, |_, _| {}) };
            at("turbo_session_run", run.map(drop).map_err(core))
        }
        _ => Ok(()),
    }
}
