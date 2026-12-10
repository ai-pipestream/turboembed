//! One forward pass over the pairs of several rerank ModelInfer calls
//! (docs/grpc.md, Request batching): the calls' pairs are written back to
//! back, scored once, and each call answers with its own scores and its
//! own query token counts.

use turbo::turbo_text_pair;

use super::rerank::{check_query_tokens, rerank_request, scores_response};
use crate::api::{Failure, Result, TURBO_E_INTERNAL};
use crate::kserve::respond;
use crate::proto::{ModelInferRequest, ModelInferResponse};
use crate::state::{Loaded, Served, Slot};

/// The rerank answers of `reqs`, in order, from one write and one run on
/// `slot`. Every request gives the same options: the batcher joins no
/// others.
pub(crate) fn rerank_members(
    served: &Served,
    loaded: &Loaded,
    slot: &Slot,
    reqs: &[&ModelInferRequest],
) -> Result<Vec<ModelInferResponse>> {
    let mut pairs: Vec<turbo_text_pair> = Vec::new();
    let mut spans = Vec::with_capacity(reqs.len());
    let mut opts = None;
    for req in reqs {
        let (rows, o) = rerank_request(req)?;
        spans.push(pairs.len()..pairs.len() + rows.len());
        pairs.extend(rows);
        opts.get_or_insert(o);
    }
    let opts = opts.ok_or_else(|| Failure::new(TURBO_E_INTERNAL, 0, "a batch of no requests"))?;
    slot.session.write_pairs(&pairs, &opts)?;
    let query = check_query_tokens(&slot.session.row_tokens(pairs.len())?, pairs.len())?;
    let result = slot.run(pairs.len())?;
    let (info, data) = respond::read_all(&result)?;
    drop(result);
    reqs.iter()
        .zip(spans)
        .map(|(req, span)| {
            let (info, data) = respond::rows_of(&info, &data, span.clone())?;
            scores_response(served, loaded, req.id.clone(), &info, &query[span], data)
        })
        .collect()
}
