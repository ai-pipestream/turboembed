//! A sealed batch on its session: one write, one run, and every call's
//! own answer. When the shared pass fails, each call runs alone on the
//! same session, so one call's refused rows cost the others a retry and
//! never their answer.

use std::sync::Arc;

use turbo::{TURBO_TASK_EMBED, TURBO_TASK_RERANK};

use super::{Answer, Member};
use crate::api::{Failure, Result, TURBO_E_INTERNAL, TURBO_E_INVALID_STATE, TURBO_E_UNSUPPORTED_TASK};
use crate::proto::{ModelInferRequest, ModelInferResponse};
use crate::state::{Held, Loaded, Served, Slot};

/// Runs `members` as one batch on `held` and tells each its answer. The
/// session goes back to its pool before the answers are sent: they own
/// their bytes.
pub(super) fn batch(served: &Served, loaded: &Arc<Loaded>, held: Held, members: Vec<Member>) {
    let rows: usize = members.iter().map(|m| m.rows).sum();
    let docs = loaded.metrics.track_docs(rows.max(1), Some(loaded.device_label));
    let answers: Vec<Answer> = match pass(served, loaded, held.slot(), &members) {
        Ok(all) => all.into_iter().map(Ok).collect(),
        Err(f) if members.len() == 1 => vec![Err(f)],
        Err(_) => members.iter().map(|m| alone(served, loaded, held.slot(), m)).collect(),
    };
    drop((docs, held));
    for (m, answer) in members.into_iter().zip(answers) {
        let _ = m.reply.send(answer);
    }
}

/// One call of a failed batch, run by itself.
fn alone(served: &Served, loaded: &Loaded, slot: &Slot, m: &Member) -> Answer {
    if !m.alive() {
        loaded.metrics.record_cancelled_before_exec();
        return Err(Failure::new(TURBO_E_INVALID_STATE, 0, "gRPC deadline exceeded"));
    }
    let mut one = pass(served, loaded, slot, std::slice::from_ref(m))?;
    one.pop().ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "a batch of one call answered none"))
}

fn pass(served: &Served, loaded: &Loaded, slot: &Slot, members: &[Member]) -> Result<Vec<ModelInferResponse>> {
    let parents: Vec<Option<crate::otel::SpanParent>> = members.iter().map(|m| m.span.clone()).collect();
    let answers = match loaded.task {
        TURBO_TASK_EMBED => crate::kserve::embed_members(served, loaded, slot, members, &parents)?,
        TURBO_TASK_RERANK => {
            let reqs: Vec<&ModelInferRequest> = members.iter().map(|m| &m.req).collect();
            crate::tasks::rerank_members(served, loaded, slot, &reqs, &parents)?
        }
        other => return Err(Failure::new(TURBO_E_UNSUPPORTED_TASK, 0, format!("task {other} is not batched"))),
    };
    if answers.len() != members.len() {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("{} answers for a batch of {} calls", answers.len(), members.len()),
        ));
    }
    Ok(answers)
}
