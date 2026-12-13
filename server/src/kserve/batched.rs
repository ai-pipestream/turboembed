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
    parents: &[Option<crate::otel::SpanParent>],
) -> Result<Vec<ModelInferResponse>> {
    let mut texts: Vec<turbo_text> = Vec::new();
    let mut spans = Vec::with_capacity(reqs.len());
    let mut opts = None;
    for req in reqs {
        let plan = infer::plan(req)?;
        let Rows::Texts(rows, _) = plan.rows else {
            return Err(Failure::new(TURBO_E_INTERNAL, 0, "a batched request gives token rows"));
        };
        if plan.coded.is_some() {
            return Err(Failure::new(TURBO_E_INTERNAL, 0, "a batched request names a code output"));
        }
        spans.push(texts.len()..texts.len() + rows.len());
        texts.extend(rows);
        opts.get_or_insert(plan.opts);
    }
    let opts = opts.ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "a batch of no requests"))?;
    let tok = crate::otel::SpanParent::open_all(parents, "tokenization");
    slot.session.write_text(&texts, &opts)?;
    // Read before the run, which holds the session's result.
    let tokens = slot.session.row_tokens(texts.len())?;
    drop(tok);
    if tokens.len() != texts.len() {
        return Err(Failure::new(
            TURBO_E_INTERNAL,
            0,
            format!("{} row token counts for {} texts", tokens.len(), texts.len()),
        ));
    }
    let mut exec = crate::otel::SpanParent::open_all(parents, "device_execution");
    for span in &mut exec {
        span.attr_str("device.backend", loaded.device_label.backend);
        span.attr_str("device.name", loaded.device_label.device.to_string());
        span.attr_int("batch.size", texts.len() as i64);
    }
    let result = slot.run(texts.len())?;
    drop(exec);
    let (info, data) = respond::read_all(&result)?;
    drop(result);
    let enc = crate::otel::SpanParent::open_all(parents, "result_encoding");
    let answers: Result<Vec<_>> = reqs
        .iter()
        .zip(spans)
        .map(|(req, span)| {
            let counts = row_tokens::row_counts(&tokens[span.clone()], span.len())?;
            let (info, data) = respond::rows_of(&info, &data, span)?;
            respond::embed(served, loaded, req.id.clone(), &info, respond::Rows::Text(counts), data)
        })
        .collect();
    drop(enc);
    answers
}
