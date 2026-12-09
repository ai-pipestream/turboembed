//! One forward pass over the text rows of several ModelInfer calls
//! (docs/grpc.md, Request batching): the calls' rows are written back to
//! back, run once, and each call answers with its own rows, its own row
//! counts and the parameters it would have had alone.

use turbo::turbo_text;

use super::{respond, row_tokens};
use crate::api::{Failure, Result, TURBO_E_INTERNAL};
use crate::infer::{self, Rows};
use crate::proto::{ModelInferRequest, ModelInferResponse};
use crate::state::{Loaded, Served, Slot};

/// The embedding answers of `reqs`, in order, from one write and one run
/// on `slot`. Every request gives text rows and the same options: the
/// batcher joins no others.
pub(crate) fn embed_members(
    served: &Served,
    loaded: &Loaded,
    slot: &Slot,
    reqs: &[&ModelInferRequest],
) -> Result<Vec<ModelInferResponse>> {
    let mut texts: Vec<turbo_text> = Vec::new();
    let mut spans = Vec::with_capacity(reqs.len());
    let mut opts = None;
    for req in reqs {
        let plan = infer::plan(req)?;
        let Rows::Texts(rows, _) = plan.rows else {
            return Err(Failure::new(TURBO_E_INTERNAL, 0, "a batched request gives token rows"));
        };
        spans.push(texts.len()..texts.len() + rows.len());
        texts.extend(rows);
        opts.get_or_insert(plan.opts);
    }
    let opts = opts.ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "a batch of no requests"))?;
    slot.session.write_text(&texts, &opts)?;
    // Read before the run, which holds the session's result.
    let tokens = slot.session.row_tokens(texts.len())?;
    if tokens.len() != texts.len() {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("{} row token counts for {} texts", tokens.len(), texts.len()),
        ));
    }
    let result = slot.run(texts.len())?;
    let (info, data) = respond::read_all(&result)?;
    drop(result);
    reqs.iter()
        .zip(spans)
        .map(|(req, span)| {
            let counts = row_tokens::row_counts(&tokens[span.clone()], span.len())?;
            let (info, data) = respond::rows_of(&info, &data, span)?;
            respond::embed(served, loaded, req.id.clone(), &info, respond::Rows::Text(counts), data)
        })
        .collect()
}
